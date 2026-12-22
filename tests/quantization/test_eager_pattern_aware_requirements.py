# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ValidationError
from torch.nn.utils.fusion import fuse_conv_bn_eval

from coreai_opt import ExportBackend
from coreai_opt.quantization import Quantizer
from coreai_opt.quantization.config import (
    KVCacheQuantConfig,
    ModuleQuantizerConfig,
    OpQuantizerConfig,
)
from coreai_opt.quantization.spec import (
    PerTensorGranularity,
    QuantizationSpec,
    default_activation_quantization_spec,
)
from tests.models.eager_pattern_aware import (
    LinearFanOutMul,
    LinearGELU,
    NarrowConvBNReLUConv,
    ScaledAliasedLinear,
    ScaledReusedReLU,
    TwoLinear,
)
from tests.quantization.eager_pattern_aware_utils import (
    activation_fqs,
    assert_matches_graph_mode,
    distinct_activation_fqs,
    prepare,
    random_inputs,
)

# torch.library registrations are process-global and cannot be removed, so this namespace is
# reserved for this file.


@torch.library.custom_op("coreai_opt_test_pa_req::scale_add", mutates_args=())
def _scale_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + 2 * y


@_scale_add.register_fake
def _(x, y):
    return torch.empty_like(x)


@torch.library.custom_op("coreai_opt_test_pa_req::key_cache_update", mutates_args=["x"])
def _key_cache_update(
    x: torch.Tensor,
    update: torch.Tensor,
    begin: torch.Tensor,
    end: torch.Tensor,
    layer_idx: int,
    seq_len: int,
) -> torch.Tensor:
    return x.narrow(0, layer_idx, 1).squeeze(0).narrow(2, 0, seq_len).clone()


@_key_cache_update.register_fake
def _(x, update, begin, end, layer_idx, seq_len):
    return torch.empty((1, x.shape[2], seq_len, x.shape[4]), dtype=x.dtype)


@torch.library.custom_op("coreai_opt_test_pa_req::value_cache_update", mutates_args=["x"])
def _value_cache_update(
    x: torch.Tensor,
    update: torch.Tensor,
    begin: torch.Tensor,
    end: torch.Tensor,
    layer_idx: int,
    seq_len: int,
) -> torch.Tensor:
    return x.narrow(0, layer_idx, 1).squeeze(0).narrow(2, 0, seq_len).clone()


@_value_cache_update.register_fake
def _(x, update, begin, end, layer_idx, seq_len):
    return torch.empty((1, x.shape[2], seq_len, x.shape[4]), dtype=x.dtype)


class LinearReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.relu = nn.ReLU()
        self.out = nn.Linear(8, 4)

    def forward(self, x):
        return self.out(self.relu(self.linear(x)))


class AddReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)

    def forward(self, x, y):
        return F.relu(self.a(x) + self.b(y))


class ReLUPoolFlattenLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(4 * 3 * 3, 4)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.relu(self.conv(x))), 1))


class LinearReLUReshapeLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(self.relu(self.linear(x)).reshape(-1, 8))


class CatBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc(torch.cat([self.a(x), self.b(x) * 4], dim=1))


class CatReLUBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc(torch.cat([F.relu(self.a(x)), F.relu(self.b(x))], dim=1))


class LinearTwice(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(8, 8)

    def forward(self, x):
        return self.l(self.l(x) * 4)


class ConvReLUConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(4, 4, 3)

    def forward(self, x):
        return self.conv2(self.relu(self.conv(x)))


class ScaleAdd(nn.Module):
    def forward(self, x, y):
        return torch.ops.coreai_opt_test_pa_req.scale_add(x, y)


class CustomOpModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)
        self.scale_add = ScaleAdd()
        self.out = nn.Linear(8, 4)

    def forward(self, x, y):
        return self.out(self.scale_add(self.a(x), self.b(y)))


class KVCacheAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = nn.Linear(8, 16)
        self.v_proj = nn.Linear(8, 16)

    def forward(self, k_cache, v_cache, q, k_new, v_new):
        begin = torch.zeros(5, dtype=torch.int32)
        end = torch.zeros(5, dtype=torch.int32)
        k_update = self.k_proj(k_new).unsqueeze(0)
        v_update = self.v_proj(v_new).unsqueeze(0)
        k = torch.ops.coreai_opt_test_pa_req.key_cache_update(k_cache, k_update, begin, end, 0, 4)
        v = torch.ops.coreai_opt_test_pa_req.value_cache_update(v_cache, v_update, begin, end, 0, 4)
        return F.scaled_dot_product_attention(q, k, v)


def _calibrate(quantizer: Quantizer, prepared: nn.Module, batches: list[tuple]) -> None:
    with quantizer.calibration_mode():
        for batch in batches:
            prepared(*batch)


def _record_fq_calls(
    model: nn.Module, inputs: tuple
) -> list[tuple[nn.Module, torch.Tensor, torch.Tensor]]:
    calls = []
    handles = [
        fq.register_forward_hook(lambda m, args, out: calls.append((m, args[0], out)))
        for fq in distinct_activation_fqs(model)
    ]
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return calls


def _fold_conv_bn(model: nn.Module) -> nn.Module:
    # Graph mode folds Conv-BN during prepare and eager mode does not, so numerics are compared
    # on a pre-folded model.
    if hasattr(model, "bn"):
        model.conv = fuse_conv_bn_eval(model.conv, model.bn)
        model.bn = nn.Identity()
    return model


# Every model's expected set excludes the outputs inside its fused group (e.g. conv and bn
# outputs before relu, linear output before gelu, add output before relu).
@pytest.mark.parametrize(
    "model_cls, shapes, expected",
    [
        pytest.param(
            NarrowConvBNReLUConv,
            [(1, 3, 8, 8)],
            {
                "conv.conv2d_quantize_input",
                "relu.relu_quantize_output_0",
                "conv2.conv2d_quantize_output_0",
            },
            id="conv_bn_relu_conv",
        ),
        pytest.param(
            LinearReLU,
            [(2, 8)],
            {
                "linear.linear_quantize_input",
                "relu.relu_quantize_output_0",
                "out.linear_quantize_output_0",
            },
            id="linear_relu",
        ),
        pytest.param(
            LinearGELU,
            [(2, 8)],
            {
                "linear.linear_quantize_input",
                "gelu.gelu_quantize_output_0",
                "out.linear_quantize_output_0",
            },
            id="linear_gelu",
        ),
        pytest.param(
            AddReLU,
            [(2, 8), (2, 8)],
            {
                "a.linear_quantize_input",
                "a.linear_quantize_output_0",
                "b.linear_quantize_input",
                "b.linear_quantize_output_0",
                "relu_quantize_output_0",
            },
            id="add_relu",
        ),
    ],
)
def test_quantizers_only_at_fused_group_boundaries(model_cls, shapes, expected):
    torch.manual_seed(0)
    model = model_cls().eval()
    batches = [random_inputs(*shapes) for _ in range(4)]
    _, prepared = prepare(copy.deepcopy(model), batches[0])
    assert set(activation_fqs(prepared)) == expected
    assert_matches_graph_mode(_fold_conv_bn(model), batches)


@pytest.mark.parametrize(
    "model_cls",
    [pytest.param(TwoLinear, id="two_linear"), pytest.param(LinearFanOutMul, id="fan_out")],
)
def test_back_to_back_quantizers_are_deduplicated(model_cls):
    torch.manual_seed(0)
    model = model_cls().eval()
    batches = [random_inputs((2, 8)) for _ in range(4)]
    quantizer, prepared = prepare(copy.deepcopy(model), batches[0])
    _calibrate(quantizer, prepared, batches)

    # The recorded tensors stay alive, so (data_ptr, version) identifies each tensor.
    def key(tensor):
        return tensor.data_ptr(), tensor._version, tensor.shape

    calls = _record_fq_calls(prepared, batches[1])
    quantized = [key(tensor) for _, tensor, _ in calls]
    fq_outputs = {key(out) for _, _, out in calls}
    assert len(quantized) == len(set(quantized)), "a tensor is fake-quantized more than once"
    assert not fq_outputs & set(quantized), "a fake-quantized tensor is fake-quantized again"

    _, graph_prepared = prepare(copy.deepcopy(model), batches[0], "graph")
    assert len(distinct_activation_fqs(prepared)) == len(distinct_activation_fqs(graph_prepared))


@pytest.mark.parametrize(
    "model_cls, shapes, shared",
    [
        pytest.param(
            ReLUPoolFlattenLinear,
            [(1, 3, 8, 8)],
            [
                (
                    "relu.relu_quantize_output_0",
                    "pool.max_pool2d_quantize_output_0",
                    "flatten_quantize_output_0",
                )
            ],
            id="relu_pool_flatten_linear",
        ),
        pytest.param(
            CatBranches,
            [(2, 8)],
            [
                ("a.linear_quantize_input", "b.linear_quantize_input"),
                ("a.linear_quantize_output_0", "mul_quantize_output_0", "cat_quantize_output_0"),
            ],
            id="cat_branches",
        ),
        pytest.param(
            LinearReLUReshapeLinear,
            [(2, 8)],
            [("relu.relu_quantize_output_0", "reshape_quantize_output_0")],
            id="relu_reshape_linear",
            marks=pytest.mark.xfail(
                strict=True,
                raises=KeyError,
                reason="Graph mode has no shared-qparams pattern for reshape (only flatten, "
                "max/avg pool and concat), so the reshape output is requantized by the next "
                "linear's input quantizer instead of sharing the relu output's quantizer. Eager "
                "pattern-aware placement mirrors graph mode.",
            ),
        ),
        pytest.param(
            CatReLUBranches,
            [(2, 8)],
            [("relu_quantize_output_0", "relu_1_quantize_output_0", "cat_quantize_output_0")],
            id="cat_relu_branches",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AttributeError,
                reason="Graph-mode annotation crashes when a cat shares qparams across two ReLU "
                "outputs: adjust_output_qspec_for_qscheme_and_propagate reads "
                "observer_or_fake_quant_ctr from a SharedQuantizationSpec. Eager pattern-aware "
                "placement plans through the same graph pass.",
            ),
        ),
    ],
)
def test_value_preserving_and_multi_input_ops_share_qparams(model_cls, shapes, shared):
    torch.manual_seed(0)
    model = model_cls().eval()
    batches = [random_inputs(*shapes) for _ in range(4)]
    quantizer, prepared = prepare(copy.deepcopy(model), batches[0])
    _calibrate(quantizer, prepared, batches)

    fqs = activation_fqs(prepared)
    for group in shared:
        assert len({id(fqs[name]) for name in group}) == 1
        qparams = [fqs[name].calculate_qparams() for name in group]
        for scale, zero_point, _ in qparams[1:]:
            assert torch.equal(scale, qparams[0][0])
            assert torch.equal(zero_point, qparams[0][1])
    assert_matches_graph_mode(model, batches)


@pytest.mark.parametrize(
    "model_cls, reused",
    [
        pytest.param(
            ScaledReusedReLU,
            ("relu.relu_quantize_output_0", "relu.relu_quantize_output_0_call1"),
            id="reused_relu",
        ),
        pytest.param(
            LinearTwice,
            ("l.linear_quantize_output_0", "l.linear_quantize_output_0_call1"),
            id="linear_twice",
        ),
        pytest.param(
            ScaledAliasedLinear,
            ("l.linear_quantize_output_0", "l.linear_quantize_output_0_call1"),
            id="aliased_linear",
        ),
    ],
)
def test_reused_module_gets_quantizer_per_call(model_cls, reused):
    torch.manual_seed(0)
    model = model_cls().eval()
    batches = [random_inputs((2, 8)) for _ in range(4)]
    quantizer, prepared = prepare(copy.deepcopy(model), batches[0])
    _calibrate(quantizer, prepared, batches)

    fqs = activation_fqs(prepared)
    first, second = (fqs[name] for name in reused)
    assert first is not second
    calls = [fq for fq, _, _ in _record_fq_calls(prepared, batches[1])]
    assert sorted(map(id, calls)) == sorted(map(id, distinct_activation_fqs(prepared)))
    # The second call sees a range scaled by the intermediate multiplication.
    assert not torch.equal(first.calculate_qparams()[0], second.calculate_qparams()[0])
    assert_matches_graph_mode(model, batches)


_COMPILE_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="Dynamo raises an AssertionError while tracing the eager activation handler's forward "
    "pre-hook (registered_optimizers_tracker.initialize_module in torch_function/modes.py).",
)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize(
    "execution_mode, submodule",
    [
        pytest.param("graph", None, id="graph-top_level"),
        pytest.param("eager", None, id="eager-top_level", marks=_COMPILE_XFAIL),
        pytest.param("eager", "conv", id="eager-submodule", marks=_COMPILE_XFAIL),
    ],
)
def test_torch_compile_of_prepared_model(execution_mode, submodule, backend):
    torch.manual_seed(0)
    torch._dynamo.reset()
    batches = [random_inputs((1, 3, 8, 8)) for _ in range(2)]
    quantizer, prepared = prepare(ConvReLUConv().eval(), batches[0], execution_mode)
    _calibrate(quantizer, prepared, batches)
    with torch.no_grad():
        expected = prepared(*batches[1])
        if submodule is None:
            compiled = torch.compile(prepared, backend=backend)
        else:
            prepared.get_submodule(submodule).compile(backend=backend)
            compiled = prepared
        torch.testing.assert_close(compiled(*batches[1]), expected, rtol=0, atol=1e-6)


def _kv_cache_inputs() -> tuple[torch.Tensor, ...]:
    return (
        torch.zeros(2, 1, 2, 8, 16),  # k_cache: (layers, batch, heads, max_seq, head_dim)
        torch.zeros(2, 1, 2, 8, 16),  # v_cache
        torch.randn(1, 2, 4, 16),  # q
        torch.randn(1, 2, 4, 8),  # k_new
        torch.randn(1, 2, 4, 8),  # v_new
    )


@pytest.mark.parametrize(
    "execution_mode",
    [
        "graph",
        pytest.param(
            "eager",
            marks=pytest.mark.xfail(
                strict=True,
                raises=ValidationError,
                reason="kv_cache_quant_configs is only supported with ExecutionMode.GRAPH.",
            ),
        ),
    ],
)
def test_kv_cache_quantization_via_cache_update_ops(execution_mode):
    torch.manual_seed(0)
    model = KVCacheAttention().eval()
    inputs = _kv_cache_inputs()
    specs = {
        "key_cache_update": (torch.int8, "symmetric"),
        "value_cache_update": (torch.uint8, "asymmetric"),
    }
    kv_cache_quant_configs = {
        op: KVCacheQuantConfig(
            op_quantizer_config=OpQuantizerConfig(
                op_input_spec={
                    1: QuantizationSpec(
                        dtype=dtype,
                        qscheme=qscheme,
                        granularity=PerTensorGranularity(),
                        fake_quantize_cls="default",
                        qparam_calculator_cls="moving_average",
                        range_calculator_cls="minmax",
                    )
                },
                op_output_spec=None,
                op_state_spec=None,
            )
        )
        for op, (dtype, qscheme) in specs.items()
    }
    quantizer, prepared = prepare(
        copy.deepcopy(model),
        inputs,
        execution_mode,
        global_config=None,
        kv_cache_quant_configs=kv_cache_quant_configs,
    )
    _calibrate(quantizer, prepared, [inputs])

    # Only the update input of each cache op is fake-quantized.
    calls = _record_fq_calls(prepared, inputs)
    with torch.no_grad():
        updates = [model.k_proj(inputs[3]).unsqueeze(0), model.v_proj(inputs[4]).unsqueeze(0)]
    assert len(calls) == 2
    for (fq, tensor, _), update, (dtype, _) in zip(calls, updates, specs.values(), strict=True):
        torch.testing.assert_close(tensor, update)
        assert fq.dtype == dtype

    finalized = quantizer.finalize(backend=ExportBackend.CoreAI)
    if not isinstance(finalized, torch.fx.GraphModule):
        finalized = torch.export.export(finalized, inputs).module()
    for op in specs:
        (cache_op,) = (
            node
            for node in finalized.graph.nodes
            if node.op == "call_function" and op in str(node.target)
        )
        # The dequantize moves from the cache op input to its output.
        assert cache_op.all_input_nodes[1].target is torch.ops.coreai.quantize
        (user,) = cache_op.users
        assert user.target is torch.ops.coreai.dequantize


@pytest.mark.parametrize(
    "config_kwargs",
    [
        pytest.param({}, id="default_config"),
        pytest.param(
            {
                "global_config": None,
                "module_type_configs": {
                    ScaleAdd: ModuleQuantizerConfig(
                        op_input_spec=None,
                        op_output_spec=None,
                        op_state_spec=None,
                        module_input_spec={
                            0: default_activation_quantization_spec(),
                            1: default_activation_quantization_spec(),
                        },
                        module_output_spec={0: default_activation_quantization_spec()},
                    )
                },
            },
            id="module_level_specs",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Eager mode ignores module-level specs around custom ops: "
                "_is_interceptable_func returns False for torch.ops custom ops.",
            ),
        ),
    ],
)
def test_custom_op(config_kwargs):
    torch.manual_seed(0)
    model = CustomOpModel().eval()
    batches = [random_inputs((2, 8), (2, 8)) for _ in range(4)]
    _, prepared = prepare(copy.deepcopy(model), batches[0], **config_kwargs)
    _, graph_prepared = prepare(copy.deepcopy(model), batches[0], "graph", **config_kwargs)
    assert len(distinct_activation_fqs(prepared)) == len(distinct_activation_fqs(graph_prepared))
    assert_matches_graph_mode(model, batches, **config_kwargs)
