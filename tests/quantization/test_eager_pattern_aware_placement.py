# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from coreai_opt import ExportBackend
from coreai_opt.quantization import QuantizationSpec, Quantizer
from coreai_opt.quantization.config import (
    ModuleQuantizerConfig,
    OpQuantizerConfig,
    QuantizerConfig,
)
from coreai_opt.quantization.spec import (
    PerChannelGranularity,
    default_activation_quantization_spec,
)
from tests.models.eager_pattern_aware import (
    AliasedLinear,
    ConvBNReLUConv,
    ConvHardswishConv,
    ConvInplaceReLUConv,
    FunctionalReLUs,
    InplaceAddReLU,
    LinearFanOut,
    LinearGELU,
    MatMulReLU,
    PoolCatHead,
    ResidualBlock,
    ReusedReLU,
    TwoBasicBlocks,
    TwoLinear,
)
from tests.quantization.eager_pattern_aware_utils import (
    activation_fq_names,
    assert_matches_graph_mode,
    coreai_opt_warnings,
    prepare,
    random_inputs,
)

_INT4 = QuantizationSpec(dtype=torch.int4)


class ConvPoolConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x):
        return self.conv2(F.max_pool2d(F.relu(self.conv1(x)), 2))


class VectorNormScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 4)

    def forward(self, x):
        y = self.l1(x)
        return self.l2(y / torch.linalg.vector_norm(y, dim=-1, keepdim=True))


class ConstantOperands(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.register_buffer("offset", torch.randn(8))

    def forward(self, x):
        y = torch.relu((self.linear(x) + self.offset) * 0.5 + 1.0)
        return torch.cat([y, torch.ones_like(y)], dim=1)


class DataDependent(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)

    def forward(self, x):
        return self.a(x) if x.sum() > 0 else self.b(x)


class InplaceStatement(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.l2 = nn.Linear(8, 8)

    def forward(self, x, y):
        out = self.l1(x)
        out.add_(y)  # The returned value is discarded; l2 reads the mutated `out`.
        return self.l2(out)


class InnerModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x):
        return self.linear(x) + x


class ConvReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


class ScalarAdd(nn.Module):
    """Calls ``add`` without optimizable tensors before a real ``add`` in the same module."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x):
        scale = torch.add(torch.tensor(1.0), torch.tensor(2.0))
        y = self.linear(x)
        return torch.add(y, y) * scale


# Every placement mirrors an activation fake-quantize edge of graph mode. Where eager differs,
# the comment names the reason: graph mode shares one quantizer across several sites, a reused
# module cannot host a quantizer for one of its calls, or the model output comes from such a call.
@pytest.mark.parametrize(
    "model_cls, shapes, expected, shared",
    [
        pytest.param(
            ConvBNReLUConv,
            [(1, 3, 12, 12)],
            {
                "conv.conv2d_quantize_input",
                "relu.relu_quantize_output_0",
                "conv2.conv2d_quantize_output_0",
            },
            (),
            id="conv_bn_relu_conv",
        ),
        pytest.param(
            TwoLinear,
            [(2, 8)],
            {
                "l1.linear_quantize_input",
                "l1.linear_quantize_output_0",
                "l2.linear_quantize_output_0",
            },
            (),
            id="two_linear",
        ),
        pytest.param(
            LinearFanOut,
            [(2, 8)],
            {
                "l1.linear_quantize_input",
                "l1.linear_quantize_output_0",
                "l2.linear_quantize_output_0",
                "l3.linear_quantize_output_0",
                "add_quantize_output_0",
            },
            (),
            id="linear_fan_out",
        ),
        pytest.param(
            ResidualBlock,
            [(1, 4, 8, 8)],
            {
                "conv.conv2d_quantize_input",
                "conv.conv2d_quantize_output_0",
                "conv2.conv2d_quantize_input",
                "bn2.batch_norm_quantize_output_0",
                "relu2.relu_quantize_output_0",
            },
            (),
            id="residual_block",
        ),
        pytest.param(
            FunctionalReLUs,
            [(1, 3, 10, 10)],
            {"conv.conv2d_quantize_input", "relu_quantize_output_0", "relu_1_quantize_output_0"},
            (),
            id="functional_relus",
        ),
        pytest.param(
            ConvInplaceReLUConv,
            [(1, 3, 10, 10)],
            {
                "conv.conv2d_quantize_input",
                "relu.relu_quantize_output_0",
                "conv2.conv2d_quantize_output_0",
            },
            (),
            id="conv_inplace_relu_conv",
        ),
        pytest.param(
            LinearGELU,
            [(2, 8)],
            {
                "linear.linear_quantize_input",
                "gelu.gelu_quantize_output_0",
                "out.linear_quantize_output_0",
            },
            (),
            id="linear_gelu",
        ),
        pytest.param(
            MatMulReLU,
            [(4, 8), (8, 4)],
            {"matmul_quantize_input", "matmul_quantize_other", "relu_quantize_output_0"},
            (),
            id="matmul_relu",
        ),
        pytest.param(
            InplaceAddReLU,
            [(2, 8), (2, 8)],
            {
                "linear.linear_quantize_input",
                "linear.linear_quantize_output_0",
                "add__quantize_other",
                "relu_quantize_output_0",
            },
            (),
            id="inplace_add_relu",
        ),
        pytest.param(
            ConvHardswishConv,
            [(1, 3, 10, 10)],
            {
                "conv.conv2d_quantize_input",
                "act.hardswish_quantize_output_0",
                "conv2.conv2d_quantize_output_0",
            },
            (),
            id="conv_hardswish_conv",
        ),
        pytest.param(
            TwoBasicBlocks,
            [(1, 4, 8, 8)],
            {
                "block1.conv1.conv2d_quantize_input",
                "block1.add__quantize_other",
                "block1.relu.relu_quantize_output_0",
                "block1.bn2.batch_norm_quantize_output_0",
                # The second call of the reused relu has its own quantizer.
                "block1.relu.relu_quantize_output_0_call1",
                "block2.relu.relu_quantize_output_0",
                "block2.bn2.batch_norm_quantize_output_0",
                "block2.relu.relu_quantize_output_0_call1",
            },
            # Graph mode quantizes the model input once for conv1 and add_.
            [("block1.conv1.conv2d_quantize_input", "block1.add__quantize_other")],
            id="two_basic_blocks",
        ),
        pytest.param(
            PoolCatHead,
            [(1, 3, 8, 8)],
            {
                "conv.conv2d_quantize_input",
                "relu_quantize_output_0",
                "max_pool2d_quantize_output_0",
                "avg_pool2d_quantize_output_0",
                "cat_quantize_output_0",
                "flatten_quantize_output_0",
                "fc.linear_quantize_output_0",
            },
            # Graph mode shares one quantizer across the value-preserving ops.
            [
                (
                    "relu_quantize_output_0",
                    "max_pool2d_quantize_output_0",
                    "avg_pool2d_quantize_output_0",
                    "cat_quantize_output_0",
                    "flatten_quantize_output_0",
                )
            ],
            id="pool_cat_head",
        ),
        pytest.param(
            lambda: nn.TransformerEncoderLayer(32, 4, 64, batch_first=True),
            [(2, 8, 32)],
            {
                # Eager mode intercepts the calls inside multi-head attention, as export
                # decomposes it.
                "self_attn.transpose_quantize_input",
                "self_attn.transpose_quantize_output_0",
                "self_attn.linear_quantize_output_0",
                "self_attn.linear_1_quantize_input",
                "self_attn.linear_1_quantize_output_0",
                "self_attn.view_7_quantize_output_0",
                "self_attn.transpose_5_quantize_output_0",
                "dropout1.dropout_quantize_output_0",
                "add_quantize_input",
                "add_quantize_output_0",
                "linear1.linear_quantize_input",
                "relu_quantize_output_0",
                "dropout.dropout_quantize_output_0",
                "linear2.linear_quantize_output_0",
                "dropout2.dropout_quantize_output_0",
                "add_1_quantize_input",
                "add_1_quantize_output_0",
            },
            [
                (
                    "self_attn.transpose_quantize_input",
                    "self_attn.transpose_quantize_output_0",
                    "add_quantize_input",
                ),
                (
                    "self_attn.view_7_quantize_output_0",
                    "self_attn.transpose_5_quantize_output_0",
                    "dropout1.dropout_quantize_output_0",
                ),
                ("linear1.linear_quantize_input", "add_1_quantize_input"),
                ("relu_quantize_output_0", "dropout.dropout_quantize_output_0"),
                ("linear2.linear_quantize_output_0", "dropout2.dropout_quantize_output_0"),
            ],
            id="transformer_encoder_layer",
        ),
    ],
)
def test_pattern_aware_placement_on_models(model_cls, shapes, expected, shared, caplog):
    torch.manual_seed(0)
    model = model_cls().eval()
    inputs = random_inputs(*shapes)

    quantizer, prepared = prepare(copy.deepcopy(model), inputs)
    assert activation_fq_names(prepared) == expected
    assert not coreai_opt_warnings(caplog)
    for group in shared:
        assert len({id(prepared.get_submodule(name)) for name in group}) == 1

    prepared(*inputs)
    with quantizer.calibration_mode():
        prepared(*inputs)
    state_dict = copy.deepcopy(prepared.state_dict())
    requantizer, reprepared = prepare(copy.deepcopy(model), inputs)
    reprepared.load_state_dict(state_dict)
    assert torch.equal(prepared(*inputs)[0], reprepared(*inputs)[0])
    # Shared quantizers are replaced under all of their names.
    finalized = requantizer.finalize(backend=ExportBackend.CoreML)
    assert not activation_fq_names(finalized)
    torch_quantizer, torch_prepared = prepare(copy.deepcopy(model), inputs)
    torch_prepared.load_state_dict(state_dict)
    with torch.no_grad():
        expected_output = torch_quantizer.finalize(backend=ExportBackend.Torch)(*inputs)
    finalized = quantizer.finalize(backend=ExportBackend.CoreAI)
    assert not activation_fq_names(finalized)
    for group in shared:
        assert len({id(finalized.get_submodule(name)) for name in group}) == 1
    with torch.no_grad():
        torch.testing.assert_close(finalized(*inputs), expected_output)


@pytest.mark.parametrize(
    "model_cls, shapes",
    [
        (TwoLinear, [(2, 8)]),
        (LinearFanOut, [(2, 8)]),
        (FunctionalReLUs, [(1, 3, 10, 10)]),
        (ConvInplaceReLUConv, [(1, 3, 10, 10)]),
        (LinearGELU, [(2, 8)]),
        (MatMulReLU, [(4, 8), (8, 4)]),
        (InplaceAddReLU, [(2, 8), (2, 8)]),
        (ConvHardswishConv, [(1, 3, 10, 10)]),
        (PoolCatHead, [(1, 3, 8, 8)]),
        (ConvPoolConv, [(1, 3, 8, 8)]),
        (ReusedReLU, [(1, 3, 10, 10)]),
        (AliasedLinear, [(2, 8)]),
        (VectorNormScale, [(2, 8)]),
        (ConstantOperands, [(2, 8)]),
        pytest.param(
            lambda: nn.TransformerEncoderLayer(32, 4, 64, batch_first=True),
            [(2, 8, 32)],
            id="TransformerEncoderLayer",
        ),
    ],
)
@pytest.mark.slow
@pytest.mark.parametrize("activation_axis", [None, 1, -1])
def test_pattern_aware_placement_matches_graph_mode_numerics(
    model_cls, shapes, activation_axis, caplog
):
    # Without BatchNorm, which graph mode folds into the convolution, eager mode applies the same
    # quantizers as graph mode at the same places, including shared and per-call quantizers and
    # those inside decomposed composite calls. Per-channel quantizers shared across ops that
    # alter their axis (e.g. flatten, or pooling along a spatial axis) are made per-tensor in
    # both modes.
    torch.manual_seed(0)
    model = model_cls().eval()
    batches = [random_inputs(*shapes) for _ in range(4)]
    global_config = QuantizerConfig().global_config
    if activation_axis is not None:
        spec = default_activation_quantization_spec().model_copy(
            update={"granularity": PerChannelGranularity(axis=activation_axis)}
        )
        global_config = global_config.model_copy(
            update={"op_input_spec": {"*": spec}, "op_output_spec": {"*": spec}}
        )
    assert_matches_graph_mode(model, batches, global_config=global_config)
    assert not [r for r in caplog.records if "falls back to per-op" in r.getMessage()]


@pytest.mark.parametrize(
    "model_cls, shapes, reason",
    [
        (DataDependent, [(2, 8)], "torch.export failed"),
        (InplaceStatement, [(2, 8), (2, 8)], "does not read the result"),
    ],
)
def test_fallback_keeps_per_op_placement(model_cls, shapes, reason, caplog):
    torch.manual_seed(0)
    model = model_cls().eval()
    inputs = random_inputs(*shapes)
    _, per_op = prepare(copy.deepcopy(model), inputs, pattern_aware=False)

    caplog.clear()
    _, prepared = prepare(copy.deepcopy(model), inputs)

    warnings = coreai_opt_warnings(caplog)
    assert len(warnings) == 1
    assert reason in warnings[0].message
    assert activation_fq_names(prepared) == activation_fq_names(per_op)


def test_configs_match_eager_op_names_and_types():
    torch.manual_seed(0)
    inputs = random_inputs((1, 3, 8, 8))
    # The anchor's config governs the pattern output, as in graph mode, under its eager op name.
    op_name_config = ModuleQuantizerConfig(
        op_name_config={r"conv\.conv2d": OpQuantizerConfig(op_output_spec={0: None})}
    )
    _, prepared = prepare(ConvReLU().eval(), inputs, global_config=op_name_config)
    assert activation_fq_names(prepared) == {"conv.conv2d_quantize_input"}

    op_type_config = ModuleQuantizerConfig(
        op_type_config={"conv2d": OpQuantizerConfig(op_output_spec={0: _INT4})}
    )
    _, prepared = prepare(ConvReLU().eval(), inputs, global_config=op_type_config)
    assert activation_fq_names(prepared) == {
        "conv.conv2d_quantize_input",
        "relu.relu_quantize_output_0",
    }
    assert prepared.relu.relu_quantize_output_0.dtype == torch.int4


def test_module_level_specs_keep_eager_semantics():
    torch.manual_seed(0)
    model = InnerModule().eval()
    inputs = random_inputs((2, 4))
    # Module input 0 feeds both linear and add; both modes quantize every use of it.
    outputs = []
    for execution_mode in ("eager", "graph"):
        config = QuantizerConfig(
            global_config=None,
            module_type_configs={
                InnerModule: ModuleQuantizerConfig(
                    op_input_spec=None,
                    op_output_spec=None,
                    op_state_spec=None,
                    module_input_spec={0: default_activation_quantization_spec()},
                )
            },
            execution_mode=execution_mode,
        )
        quantizer = Quantizer(copy.deepcopy(model), config)
        prepared = quantizer.prepare(inputs, _pattern_aware=True)
        if execution_mode == "eager":
            assert activation_fq_names(prepared) == {
                "linear.linear_quantize_input",
                "add_quantize_other",
            }
        with quantizer.calibration_mode():
            prepared(*inputs)
        outputs.append(prepared(*inputs))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=1e-6)

    # A module-level output spec wins over the planned quantizer of the same tensor.
    inputs = random_inputs((1, 3, 8, 8))
    _, prepared = prepare(
        ConvReLU().eval(),
        inputs,
        module_name_configs={"relu": ModuleQuantizerConfig(module_output_spec={0: _INT4})},
    )
    assert activation_fq_names(prepared) == {
        "conv.conv2d_quantize_input",
        "relu.relu_quantize_output_0",
    }
    assert prepared.relu.relu_quantize_output_0.dtype == torch.int4


@pytest.mark.parametrize("pattern_aware", [False, True])
def test_unoptimizable_call_keeps_op_names_aligned(pattern_aware):
    inputs = random_inputs((2, 8))
    quantizer, prepared = prepare(ScalarAdd().eval(), inputs, pattern_aware=pattern_aware)
    prepared(*inputs)
    with quantizer.calibration_mode():
        prepared(*inputs)
    # The call counter includes the scalar add, so the real add is the module's second add.
    assert any(name.startswith("add_1_quantize") for name in activation_fq_names(prepared))


def test_pattern_aware_placement_is_opt_in():
    inputs = random_inputs((2, 8))
    _, per_op = prepare(TwoLinear().eval(), inputs, pattern_aware=False)
    default = Quantizer(TwoLinear().eval(), QuantizerConfig(execution_mode="eager")).prepare(inputs)
    _, pattern_aware = prepare(TwoLinear().eval(), inputs)
    assert activation_fq_names(default) == activation_fq_names(per_op)
    assert len(activation_fq_names(per_op)) == 4
    assert len(activation_fq_names(pattern_aware)) == 3
    # Graph mode always places activation quantizers pattern-aware and accepts the option.
    Quantizer(TwoLinear().eval(), QuantizerConfig(execution_mode="graph")).prepare(
        inputs, _pattern_aware=True
    )
