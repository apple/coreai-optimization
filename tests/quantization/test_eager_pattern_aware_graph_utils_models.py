# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from functools import wraps

import pytest
import torch
import torch.nn as nn
import torchao

import coreai_opt.quantization._graph.quantizer as graph_quantizer_module
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase
from tests.quantization.eager_pattern_aware_utils import (
    activation_fq_names,
    coreai_opt_warnings,
    prepare_and_calibrate_both_modes,
    random_inputs,
)

# torch.library registrations are process-global, so the ops live in a namespace of this file.
_NS = "coreai_opt_test_pa_utils"

torch.library.define(
    f"{_NS}::label",
    "(Tensor x, *, str name, int index, float scale, bool flag, str? tag) -> Tensor",
)
torch.library.define(f"{_NS}::masked", "(Tensor x, *, Tensor mask, str name) -> Tensor")
torch.library.define(f"{_NS}::identity", "(Tensor x) -> Tensor")


@torch.library.impl(f"{_NS}::label", "CompositeExplicitAutograd")
def _label(x, *, name, index, scale, flag, tag):
    return x * scale if flag else x.clone()


@torch.library.register_fake(f"{_NS}::label")
def _label_fake(x, *, name, index, scale, flag, tag):
    return torch.empty_like(x)


@torch.library.impl(f"{_NS}::masked", "CompositeExplicitAutograd")
def _masked(x, *, mask, name):
    return x * mask


@torch.library.register_fake(f"{_NS}::masked")
def _masked_fake(x, *, mask, name):
    return torch.empty_like(x)


@torch.library.impl(f"{_NS}::identity", "CompositeExplicitAutograd")
def _identity(x):
    return x.clone()


@torch.library.register_fake(f"{_NS}::identity")
def _identity_fake(x):
    return torch.empty_like(x)


_ops = getattr(torch.ops, _NS)
# Stands for a tensor-valued kwarg, which export records as a graph node.
_NODE = object()


def _casting_decorator(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


class WrapsDecoratedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(10, 10, bias=False)
        self.linear2 = nn.Linear(10, 10, bias=False)

    @_casting_decorator
    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


class MetadataKwargsCustomOp(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)

    def forward(self, x):
        y = _ops.label(self.l1(x), name="query", index=0, scale=0.5, flag=True, tag=None)
        return self.l2(torch.relu(y))


class TensorKwargsCustomOp(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)
        self.register_buffer("const_mask", (torch.arange(8) % 2).float())

    def forward(self, x):
        y = self.l1(x)
        y = _ops.masked(y, mask=(y > 0).float(), name="dynamic")
        y = _ops.masked(y, mask=self.const_mask, name="constant")
        return self.l2(y)


class AtenKwargs(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return self.conv2(torch.relu(self.conv(x)).clone(memory_format=torch.channels_last))


class NoKwargsCustomOp(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)

    def forward(self, x):
        return self.l2(_ops.identity(self.l1(x)))


def test_wraps_decorated_forward_with_excluded_module(caplog):
    torch.manual_seed(0)
    batches = [random_inputs((2, 10)) for _ in range(4)]
    results = prepare_and_calibrate_both_modes(
        WrapsDecoratedForward().eval(), batches, module_name_configs={"linear2": None}
    )
    assert not coreai_opt_warnings(caplog)

    eager, eager_out = results["eager"]
    graph, graph_out = results["graph"]
    assert activation_fq_names(eager) == {
        "linear1.linear_quantize_input",
        "relu_quantize_output_0",
    }
    assert not any(
        name.startswith("linear2.")
        for name, module in eager.named_modules()
        if isinstance(module, FakeQuantizeImplBase)
    )
    assert len(activation_fq_names(graph)) == 2

    # Neither linear2's weight nor its output goes through a fake quantizer in graph mode.
    (weight,) = [
        n for n in graph.graph.nodes if n.op == "get_attr" and n.target == "linear2.weight"
    ]
    (linear2,) = weight.users
    assert linear2.target == torch.ops.aten.linear.default
    assert all(user.op != "call_module" for user in [*weight.users, *linear2.users])

    torch.testing.assert_close(eager_out, graph_out, rtol=0, atol=1e-6)


_LINEAR_PAIR_PLACEMENT = {
    "l1.linear_quantize_input",
    "l1.linear_quantize_output_0",
    "l2.linear_quantize_input",
    "l2.linear_quantize_output_0",
}
_LABEL_KWARGS = {"name": "query", "index": 0, "scale": 0.5, "flag": True, "tag": None}


# Graph mode strips the metadata kwargs of non-aten ops around prepare_qat_pt2e for torchao <
# 0.16.0, which rejects annotated nodes with kwargs, and restores them afterwards. Only custom ops
# whose kwargs are all metadata are stripped; tensor kwargs and aten op kwargs are kept.
@pytest.mark.parametrize("legacy_torchao", [False, True])
@pytest.mark.parametrize(
    "model_cls, shape, op, expected_kwargs, expected_stripped, expected_placement",
    [
        pytest.param(
            MetadataKwargsCustomOp,
            (2, 8),
            _ops.label.default,
            [_LABEL_KWARGS],
            [_LABEL_KWARGS],
            _LINEAR_PAIR_PLACEMENT,
            id="custom_op_metadata_kwargs",
        ),
        pytest.param(
            TensorKwargsCustomOp,
            (2, 8),
            _ops.masked.default,
            [{"mask": _NODE, "name": "dynamic"}, {"mask": _NODE, "name": "constant"}],
            [],
            _LINEAR_PAIR_PLACEMENT,
            id="custom_op_tensor_kwargs",
        ),
        pytest.param(
            AtenKwargs,
            (1, 3, 10, 10),
            torch.ops.aten.clone.default,
            [{"memory_format": torch.channels_last}],
            [],
            {
                "conv.conv2d_quantize_input",
                "relu_quantize_output_0",
                "conv2.conv2d_quantize_input",
                "conv2.conv2d_quantize_output_0",
            },
            id="aten_op_kwargs",
        ),
        pytest.param(
            NoKwargsCustomOp,
            (2, 8),
            _ops.identity.default,
            [{}],
            [],
            _LINEAR_PAIR_PLACEMENT,
            id="custom_op_no_kwargs",
        ),
    ],
)
def test_op_kwargs_survive_prepare_in_both_modes(
    model_cls,
    shape,
    op,
    expected_kwargs,
    expected_stripped,
    expected_placement,
    legacy_torchao,
    monkeypatch,
    caplog,
):
    stripped = []
    if legacy_torchao:
        version_ge = graph_quantizer_module._version_ge
        strip = graph_quantizer_module._strip_non_aten_metadata_kwargs

        def record_strip(graph):
            saved = strip(graph)
            stripped.extend(saved.values())
            return saved

        monkeypatch.setattr(
            graph_quantizer_module,
            "_version_ge",
            lambda module, version: module is not torchao and version_ge(module, version),
        )
        monkeypatch.setattr(graph_quantizer_module, "_strip_non_aten_metadata_kwargs", record_strip)

    torch.manual_seed(0)
    batches = [random_inputs(shape) for _ in range(4)]
    results = prepare_and_calibrate_both_modes(model_cls().eval(), batches)
    assert not coreai_opt_warnings(caplog)
    # Eager mode plans its placement from a graph-mode prepare, so each mode strips once.
    assert stripped == (expected_stripped * 2 if legacy_torchao else [])

    eager, eager_out = results["eager"]
    graph, graph_out = results["graph"]
    assert activation_fq_names(eager) == expected_placement
    assert len(activation_fq_names(graph)) == len(expected_placement)
    kwargs = [
        {k: _NODE if isinstance(v, torch.fx.Node) else v for k, v in node.kwargs.items()}
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target == op
    ]
    assert kwargs == expected_kwargs

    torch.testing.assert_close(eager_out, graph_out, rtol=0, atol=1e-6)
