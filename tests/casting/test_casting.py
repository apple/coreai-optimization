# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""End-to-end tests for the casting module's public API.

Tests cast_fp32_to_fp16, cast_int32_to_int16, and cast_to_16_bit_precision
on exported programs, verifying output fidelity, dtype distribution changes,
and weight size reduction.
"""

import operator
from collections import Counter

import pytest
import torch
import torch.nn as nn

from coreai_opt import ExportBackend
from coreai_opt.casting import (
    ANE_UNSAFE_FP16_OPS,
    cast_fp32_to_fp16,
    cast_int32_to_int16,
    cast_to_16_bit_precision,
)
from coreai_opt.quantization import (
    Quantizer,
    QuantizerConfig,
)
from tests.models.simple import GatedMLPModel, SimpleModel

try:
    from torchvision.models import ResNet18_Weights, resnet18

    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False


# =============================================================================
# Test models
# =============================================================================
class _IntDataModel(nn.Module):
    """Model with int data ops (add tensor+tensor) and unsafe embedding indices.

    Input: randint(0, 100, (1, 5)).
    """

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 16)
        self.linear = nn.Linear(16, 10)
        self.register_buffer("ones", torch.ones(1, dtype=torch.int64))

    def forward(self, indices):
        x = self.linear(self.embedding(indices))
        top_idx = torch.argmax(x, dim=-1)
        return x, top_idx + self.ones


class _ConstantFoldableIntModel(nn.Module):
    """Model with a constant-foldable integer subgraph (arange + arithmetic).

    Simulates the EfficientSAM pattern: integer creation ops feed into
    arithmetic with no user input dependency. These should NOT be cast to
    int16 because the downstream compiler should constant-fold them.
    """

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 10)
        self.register_buffer("offset", torch.tensor([1, 2, 3, 4, 5]))

    def forward(self, x):
        out = self.linear(x)
        indices = torch.arange(5) + self.offset
        return out, indices


class _PassthroughIntModel(nn.Module):
    """Model with an integer input that passes through untouched to the output.

    Simulates the emformer pattern: an si32 scalar passes through the graph
    without being used by any arithmetic op.
    """

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 8)

    def forward(self, x, length):
        return self.linear(x), length


# =============================================================================
# Helpers
# =============================================================================
def _export(model: nn.Module, example_input: tuple | torch.Tensor) -> torch.export.ExportedProgram:
    """Export a model to an ExportedProgram with decompositions applied."""
    if isinstance(example_input, torch.Tensor):
        example_input = (example_input,)
    return torch.export.export(model, example_input, strict=False).run_decompositions()


def _quantize_and_export(
    model: nn.Module, example_input: torch.Tensor
) -> torch.export.ExportedProgram:
    """Apply int8 quantization, finalize for CoreAI, then export."""
    config = QuantizerConfig(execution_mode="eager")
    quantizer = Quantizer(model, config)
    quantizer.prepare((example_input,))
    finalized = quantizer.finalize(backend=ExportBackend.CoreAI)
    return _export(finalized, example_input)


def _snr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    """Compute signal-to-noise ratio in dB."""
    ref_f = ref.float().flatten()
    noise = (ref_f - test.float().flatten()).norm()
    if noise == 0:
        return float("inf")
    return (20 * torch.log10(ref_f.norm() / noise)).item()


def _count_op_dtypes(ep: torch.export.ExportedProgram) -> Counter:
    """Count output dtypes across all call_function nodes."""
    counts: Counter = Counter()
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        val = node.meta.get("val")
        if hasattr(val, "dtype"):
            counts[val.dtype] += 1
        elif isinstance(val, (tuple, list)):
            for v in val:
                if hasattr(v, "dtype"):
                    counts[v.dtype] += 1
    return counts


def _total_param_bytes(ep: torch.export.ExportedProgram) -> int:
    """Sum nbytes of all tensors in state_dict."""
    return sum(t.nbytes for t in ep.state_dict.values() if isinstance(t, torch.Tensor))


def _run_ep(ep: torch.export.ExportedProgram, example_input: torch.Tensor) -> torch.Tensor:
    """Run an exported program and return the first tensor output."""
    if isinstance(example_input, torch.Tensor):
        example_input = (example_input,)
    out = ep.module()(*example_input)
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _fp16_ratio(counts: Counter) -> float:
    """Return the fraction of float ops that are fp16 (vs fp32+fp16 total)."""
    fp32 = counts.get(torch.float32, 0)
    fp16 = counts.get(torch.float16, 0)
    total = fp32 + fp16
    return fp16 / total if total > 0 else 0.0


# =============================================================================
# Fixtures
# =============================================================================
_FP_TOY_MODELS = [
    pytest.param(
        lambda: (SimpleModel().eval(), torch.randn(1, 1, 28, 28)),
        id="simple_conv_linear",
    ),
    pytest.param(
        lambda: (GatedMLPModel().eval(), torch.randn(1, 4, 32)),
        id="gated_mlp",
    ),
]

_FP_FULL_MODELS = [
    pytest.param(
        lambda: (resnet18(weights=ResNet18_Weights.DEFAULT).eval(), torch.randn(1, 3, 224, 224)),
        id="resnet18",
        marks=pytest.mark.skipif(not _HAS_TORCHVISION, reason="torchvision not installed"),
    ),
]


@pytest.fixture(params=_FP_TOY_MODELS)
def fp_toy_model_and_input(request):
    """Yield (model, example_input) for lightweight FP32 models."""
    return request.param()


@pytest.fixture(params=_FP_FULL_MODELS)
def fp_full_model_and_input(request):
    """Yield (model, example_input) for full-size pretrained FP32 models."""
    return request.param()


# =============================================================================
# FP32 -> FP16 tests
# =============================================================================
class TestCastFp32ToFp16:
    """Test cast_fp32_to_fp16 on lightweight models."""

    def test_cast(self, fp_toy_model_and_input):
        """Verify SNR, dtype shift, and weight reduction in a single cast run."""
        model, example_input = fp_toy_model_and_input
        ep = _export(model, example_input)
        ref_out = _run_ep(ep, example_input)
        before_bytes = _total_param_bytes(ep)
        assert _fp16_ratio(_count_op_dtypes(ep)) == 0.0, "Should start with no FP16 ops"

        cast_fp32_to_fp16(ep)
        cast_out = _run_ep(ep, example_input.half())

        # Output fidelity
        snr = _snr_db(ref_out, cast_out)
        assert snr > 30, f"SNR too low: {snr:.1f} dB"

        # Nearly all float ops converted to fp16
        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.95, f"Expected >= 95% FP16 ops, got {ratio:.0%}"

        # Weight size roughly halved
        reduction = 1 - _total_param_bytes(ep) / before_bytes
        assert reduction >= 0.45, f"Weight reduction only {reduction:.0%}, expected >= 45%"


# =============================================================================
# INT32 -> INT16 tests
# =============================================================================
class TestCastInt32ToInt16:
    """Test cast_int32_to_int16."""

    @pytest.mark.parametrize("branching", [False, True])
    @pytest.mark.parametrize(
        "input_dtype,intermediate_dtype,values",
        [
            (torch.float16, torch.bfloat16, [1.0009765625, 65504.0, 0.333251953125]),
            (torch.bfloat16, torch.float16, [1e5, 1e-38]),
            (torch.float8_e4m3fn, torch.float8_e5m2, [1.125, 0.015625]),
            (torch.float8_e5m2, torch.float8_e4m3fn, [512.0, 0.0000152587890625]),
        ],
    )
    def test_preserves_lossy_float_casts(
        self,
        input_dtype: torch.dtype,
        intermediate_dtype: torch.dtype,
        values: list[float],
        branching: bool,
    ) -> None:
        """Integer casting must preserve rounding, overflow, and underflow in float casts."""

        class Model(nn.Module):
            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
                intermediate = x.to(intermediate_dtype)
                result = intermediate.to(torch.float32)
                return (result, intermediate) if branching else (result,)

        model = Model().eval()
        example_input = torch.tensor(values, dtype=input_dtype)
        expected = model(example_input)
        ep = torch.export.export(model, (example_input,))

        cast_int32_to_int16(ep)

        actual = ep.module()(example_input)
        # Compare the FP32 output, since assert_close does not support all FP8 kernels.
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0, equal_nan=True)

    def test_int_data_model(self):
        """Int64 data ops narrowed to int16, but embedding indices stay wide."""
        model = _IntDataModel().eval()
        example_input = torch.randint(0, 100, (1, 5))
        ep = _export(model, example_input)
        before = _count_op_dtypes(ep)

        cast_int32_to_int16(ep)
        after = _count_op_dtypes(ep)

        # Int16 ops should appear
        assert after.get(torch.int16, 0) > before.get(torch.int16, 0), "Int16 count should increase"

        # Embedding's index input must not be narrowed
        for node in ep.graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.embedding.default:
                index_node = node.args[1]
                val = index_node.meta.get("val")
                assert val.dtype != torch.int16, (
                    f"Embedding index should not be int16, got {val.dtype}"
                )
                break

    def test_constant_foldable_not_cast(self):
        """Integer ops in constant-foldable subgraphs should not be cast to int16."""
        model = _ConstantFoldableIntModel().eval()
        example_input = torch.randn(1, 5)
        ep = _export(model, example_input)

        cast_int32_to_int16(ep)

        # No node in the graph should have int16 dtype — the only integer ops
        # are in the constant-foldable path which should be left alone
        for node in ep.graph.nodes:
            if node.op != "call_function":
                continue
            val = node.meta.get("val")
            if hasattr(val, "dtype"):
                assert val.dtype != torch.int16, (
                    f"Node {node.name} ({node.target}) should not be int16 "
                    f"in a constant-foldable-only integer graph"
                )

    def test_passthrough_int_input_not_narrowed(self):
        """Integer inputs that pass through untouched should not be narrowed to int16."""
        model = _PassthroughIntModel().eval()
        example_inputs = (torch.randn(1, 4), torch.tensor([42]))
        ep = _export(model, example_inputs)

        # Find the integer user input placeholder before casting
        length_placeholder = None
        for node in ep.graph.nodes:
            if node.op == "placeholder":
                val = node.meta.get("val")
                if hasattr(val, "dtype") and val.dtype in {torch.int32, torch.int64}:
                    length_placeholder = node
                    break
        assert length_placeholder is not None, "Should find an integer placeholder"
        original_dtype = length_placeholder.meta["val"].dtype

        cast_int32_to_int16(ep)

        assert length_placeholder.meta["val"].dtype == original_dtype, (
            f"Passthrough int input should stay {original_dtype}, "
            f"got {length_placeholder.meta['val'].dtype}"
        )


# =============================================================================
# Combined cast tests
# =============================================================================
class TestCastTo16BitPrecision:
    """Test cast_to_16_bit_precision (FP + INT combined)."""

    def test_cast(self, fp_toy_model_and_input):
        """Verify SNR and dtype shift in a single combined cast run."""
        model, example_input = fp_toy_model_and_input
        ep = _export(model, example_input)
        ref_out = _run_ep(ep, example_input)
        assert _fp16_ratio(_count_op_dtypes(ep)) == 0.0

        cast_to_16_bit_precision(ep)
        cast_out = _run_ep(ep, example_input.half())

        # Output fidelity
        snr = _snr_db(ref_out, cast_out)
        assert snr > 30, f"SNR too low: {snr:.1f} dB"

        # Nearly all float ops converted to fp16
        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.95, f"Expected >= 95% FP16 ops, got {ratio:.0%}"


# =============================================================================
# Quantized model + casting tests
# =============================================================================
@pytest.fixture(params=_FP_TOY_MODELS)
def quantized_ep_and_input(request):
    """Yield (exported_program, example_input) for quantized FP32 models."""
    model, example_input = request.param()
    ep = _quantize_and_export(model, example_input)
    return ep, example_input


@pytest.mark.requires_coreai
class TestCastAfterQuantization:
    """Test that casting works correctly on quantized (weight-only int8) models."""

    def test_fp16_cast(self):
        """FP16 cast converts remaining fp32 params to fp16, leaves int8 quantized buffers intact.

        Uses a partially-quantized SimpleModel (conv quantized, linear skipped) to verify
        both behaviors explicitly: unquantized fp32 weights move to fp16, int8 quantized_data
        buffers are untouched.
        """
        model = SimpleModel().eval()
        example_input = torch.randn(1, 1, 28, 28)

        # Quantize only conv; leave linear fp32 so we have a clear unquantized weight to track
        config = QuantizerConfig(
            execution_mode="eager",
            module_type_configs={nn.Linear: None},
        )
        quantizer = Quantizer(model, config)
        quantizer.prepare((example_input,))
        ep = _export(quantizer.finalize(backend=ExportBackend.CoreAI), example_input)
        ref_out = _run_ep(ep, example_input)

        int8_params = {n for n, t in ep.state_dict.items() if t.dtype == torch.int8}
        fp32_params = {
            n for n, t in ep.state_dict.items() if t.dtype == torch.float32 and t.numel() > 0
        }
        assert "conv.parametrizations.weight.0.quantized_data" in int8_params, (
            "Expected int8 params from conv quantization"
        )
        assert "linear.weight" in fp32_params, "Expected fp32 params from unquantized linear"

        cast_fp32_to_fp16(ep)
        cast_out = _run_ep(ep, example_input.half())

        snr = _snr_db(ref_out, cast_out)
        assert snr > 30, f"Quantized model FP16 SNR too low: {snr:.1f} dB"

        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.9, f"Expected >= 90% FP16 ops, got {ratio:.0%}"

        for name in fp32_params:
            assert ep.state_dict[name].dtype == torch.float16, f"{name}: expected fp16 after cast"
        for name in int8_params:
            assert ep.state_dict[name].dtype == torch.int8, f"{name}: expected int8 to be unchanged"

    def test_combined_cast(self, quantized_ep_and_input):
        """Quantized model: verify SNR and dtype shift after combined 16-bit cast."""
        ep, example_input = quantized_ep_and_input
        ref_out = _run_ep(ep, example_input)
        assert _fp16_ratio(_count_op_dtypes(ep)) == 0.0

        cast_to_16_bit_precision(ep)
        cast_out = _run_ep(ep, example_input.half())

        snr = _snr_db(ref_out, cast_out)
        assert snr > 30, f"Quantized model combined cast SNR too low: {snr:.1f} dB"

        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.95, f"Expected >= 95% FP16 ops, got {ratio:.0%}"


# =============================================================================
# Full model tests (pretrained, slower)
# =============================================================================
@pytest.mark.slow
class TestCastFullModels:
    """End-to-end cast tests on full pretrained models."""

    def test_cast_to_16_bit(self, fp_full_model_and_input):
        """Verify SNR, dtype shift, and weight reduction on a full model."""
        model, example_input = fp_full_model_and_input
        ep = _export(model, example_input)
        ref_out = _run_ep(ep, example_input)
        before_bytes = _total_param_bytes(ep)

        cast_to_16_bit_precision(ep)
        cast_out = _run_ep(ep, example_input.half())

        snr = _snr_db(ref_out, cast_out)
        assert snr > 30, f"SNR too low: {snr:.1f} dB"

        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.95, f"Expected >= 95% FP16 ops, got {ratio:.0%}"

        reduction = 1 - _total_param_bytes(ep) / before_bytes
        assert reduction >= 0.45, f"Weight reduction only {reduction:.0%}"


# =============================================================================
# Selective Op Skipping tests
# =============================================================================
class _ActivationOverflowModel(nn.Module):
    """Model that triggers FP16 activation overflow in intermediate ops.

    At x = 15.0:
    exp(15.0) ~ 3.27e6 > 65504 (overflows to inf in FP16).
    log1p(exp(15.0)) ~ 15.0 (fits comfortably in FP16).
    """

    def forward(self, x):
        return torch.log1p(torch.exp(x))


class _TwoExpModel(nn.Module):
    """Model with two separate exp operations."""

    def forward(self, x):
        a = torch.exp(x)
        b = torch.exp(a * 0.001)
        return b


class _CreationModel(nn.Module):
    """Model with tensor creation op."""

    def forward(self, x):
        c = torch.ones_like(x)
        return x + c


class TestSelectiveOpSkipping:
    """Tests for selective op skipping in FP16 casting."""

    def test_ignored_op_prevents_activation_overflow(self):
        """Ignoring exp and log1p keeps intermediate ops in FP32, preventing inf."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[15.0]])

        # Baseline: standard casting overflows to inf
        ep_std = _export(model, x)
        cast_fp32_to_fp16(ep_std)
        out_std = _run_ep(ep_std, x.half())
        assert torch.isinf(out_std).any(), "Expected inf without ignored_ops"

        # With ignored_ops: stays finite and matches reference
        ep_skipped = _export(model, x)
        cast_fp32_to_fp16(ep_skipped, ignored_ops={torch.ops.aten.exp, torch.ops.aten.log1p})
        out_skipped = _run_ep(ep_skipped, x.half())
        assert not torch.isinf(out_skipped).any(), "Expected finite output with ignored_ops"
        assert torch.allclose(out_skipped.float(), x, atol=1e-3)

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param({torch.ops.aten.exp.default}, id="op_overload_set"),
            pytest.param([torch.ops.aten.exp.default], id="op_overload_list"),
            pytest.param({torch.ops.aten.exp}, id="op_overload_packet_set"),
            pytest.param([torch.ops.aten.exp], id="op_overload_packet_list"),
            pytest.param(torch.ops.aten.exp, id="single_op_packet"),
            pytest.param(torch.ops.aten.exp.default, id="single_op_overload"),
            pytest.param(
                lambda node: node.target == torch.ops.aten.exp.default, id="predicate_target"
            ),
            pytest.param(lambda node: node.name.startswith("exp"), id="predicate_name"),
        ],
    )
    def test_ignored_op_matching_types(self, spec):
        """All supported op identifier formats correctly preserve op in FP32."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[1.0]])
        ep = _export(model, x)

        cast_fp32_to_fp16(ep, ignored_ops=spec)

        # exp node must have float32 output dtype
        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        assert exp_node.meta["val"].dtype == torch.float32

    def test_target_specific_node_name(self):
        """Targeting a specific node name via predicate preserves only that instance in FP32."""
        model = _TwoExpModel().eval()
        x = torch.tensor([[1.0]])
        ep = _export(model, x)

        exp_nodes = [
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        ]
        assert len(exp_nodes) == 2
        second_node_name = exp_nodes[1].name

        # Ignore only the second exp node via predicate function
        cast_fp32_to_fp16(ep, ignored_ops=lambda node: node.name == second_node_name)

        assert exp_nodes[0].meta["val"].dtype == torch.float16
        assert exp_nodes[1].meta["val"].dtype == torch.float32

    def test_consecutive_ignored_ops_eliminate_redundant_casts(self):
        """Consecutive ignored ops do not have redundant intermediate casts between them."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[1.0]])
        ep = _export(model, x)

        cast_fp32_to_fp16(ep, ignored_ops={torch.ops.aten.exp, torch.ops.aten.log1p})

        # There should be NO cast between exp and log1p
        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        log1p_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.log1p.default
        )

        # log1p's direct argument should be exp_node directly, not an intermediate cast
        assert log1p_node.args[0] is exp_node

    def test_ignored_creation_op(self):
        """Ignored creation op remains FP32."""
        model = _CreationModel().eval()
        x = torch.randn(2, 2)
        ep = _export(model, x)

        cast_fp32_to_fp16(ep, ignored_ops={torch.ops.aten.full_like})

        full_node = next(
            n for n in ep.graph.nodes if n.op == "call_function" and "full_like" in str(n.target)
        )
        assert full_node.meta["val"].dtype == torch.float32

    def test_cast_to_16_bit_precision_forwards_ignored_ops(self):
        """cast_to_16_bit_precision forwards ignored_ops to FP16 casting."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[15.0]])
        ep = _export(model, x)

        cast_to_16_bit_precision(ep, ignored_ops={torch.ops.aten.exp, torch.ops.aten.log1p})
        out = _run_ep(ep, x.half())
        assert not torch.isinf(out).any()
        assert torch.allclose(out.float(), x, atol=1e-3)


# =============================================================================
# Dynamic Activation Range Calibration tests
# =============================================================================
class TestDynamicActivationCalibration:
    """End-to-end tests for dynamic activation range calibration in FP16 casting."""

    def test_dynamic_calibration_prevents_activation_overflow(self):
        """Supplying calibration data automatically prevents FP16 overflow."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[15.0]])
        ref = model(x)

        ep = _export(model, x)
        cast_fp32_to_fp16(ep, calibration_data=[x])
        out = _run_ep(ep, x.half())

        assert not torch.isinf(out).any(), "Expected finite output with calibration_data"
        assert torch.allclose(out.float(), ref, atol=1e-3)

        # Inspect graph: overflowing ops remain in FP32 with boundary casts
        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        log1p_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.log1p.default
        )
        assert exp_node.meta["val"].dtype == torch.float32
        assert log1p_node.meta["val"].dtype == torch.float32

        # Check cast to FP32 before exp
        cast_to_fp32 = exp_node.args[0]
        assert cast_to_fp32.target == torch.ops.aten._to_copy.default
        assert cast_to_fp32.kwargs.get("dtype") == torch.float32

        # Check cast back to FP16 after log1p before graph output
        output_node = next(n for n in ep.graph.nodes if n.op == "output")
        cast_to_fp16 = output_node.args[0][0]
        assert cast_to_fp16.target == torch.ops.aten._to_copy.default
        assert cast_to_fp16.kwargs.get("dtype") == torch.float16

    def test_dynamic_calibration_dataloader(self):
        """PyTorch DataLoader yielding sample tuples works seamlessly."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[15.0]])
        ref = model(x)

        dataset = [(x,), (x,)]
        loader = torch.utils.data.DataLoader(dataset, batch_size=1)

        ep = _export(model, x)
        cast_fp32_to_fp16(ep, calibration_data=loader)
        out = _run_ep(ep, x.half())

        assert not torch.isinf(out).any()
        assert torch.allclose(out.float(), ref, atol=1e-3)

        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        assert exp_node.meta["val"].dtype == torch.float32

    def test_dynamic_calibration_no_overflow_model(self):
        """Model without overflow retains >= 95% FP16 ops and expected weight reduction."""
        model = SimpleModel().eval()
        x = torch.randn(1, 1, 28, 28)
        ep = _export(model, x)
        before_bytes = _total_param_bytes(ep)

        cast_fp32_to_fp16(ep, calibration_data=[x])
        out = _run_ep(ep, x.half())
        ref = _run_ep(_export(model, x), x)

        snr = _snr_db(ref, out)
        assert snr > 30, f"SNR too low: {snr:.1f} dB"

        ratio = _fp16_ratio(_count_op_dtypes(ep))
        assert ratio >= 0.95, f"Expected >= 95% FP16 ops, got {ratio:.0%}"

        reduction = 1 - _total_param_bytes(ep) / before_bytes
        assert reduction >= 0.45, f"Weight reduction only {reduction:.0%}"

    def test_dynamic_calibration_with_ignored_ops(self):
        """Passing both calibration_data and ignored_ops respects both exclusions."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[1.0]])  # x=1 does not overflow exp
        ep = _export(model, x)

        # Explicitly ignore exp via ignored_ops even though calibration doesn't overflow
        cast_fp32_to_fp16(ep, ignored_ops={torch.ops.aten.exp}, calibration_data=[x])

        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        assert exp_node.meta["val"].dtype == torch.float32
        assert exp_node.args[0].target == torch.ops.aten._to_copy.default
        assert exp_node.args[0].kwargs.get("dtype") == torch.float32

    def test_cast_to_16_bit_precision_forwards_calibration_data(self):
        """cast_to_16_bit_precision forwards calibration_data to FP16 casting."""
        model = _ActivationOverflowModel().eval()
        x = torch.tensor([[15.0]])
        ref = model(x)

        ep = _export(model, x)
        cast_to_16_bit_precision(ep, calibration_data=[x])
        out = _run_ep(ep, x.half())

        assert not torch.isinf(out).any()
        assert torch.allclose(out.float(), ref, atol=1e-3)

        exp_node = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        )
        assert exp_node.meta["val"].dtype == torch.float32

    def test_attention_logit_overflow_preserved_in_fp32(self):
        """Attention dot-product logits exceeding 65504 are preserved in FP32."""

        class _AttentionBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = nn.Linear(32, 32)
                self.k = nn.Linear(32, 32)
                self.v = nn.Linear(32, 32)

            def forward(self, x):
                q = self.q(x)
                k = self.k(x)
                v = self.v(x)
                scores = torch.matmul(q, k.transpose(-2, -1))
                attn = torch.softmax(scores, dim=-1)
                return torch.matmul(attn, v)

        torch.manual_seed(42)
        model = _AttentionBlock().eval()
        with torch.no_grad():
            model.q.weight.mul_(150.0)
            model.k.weight.mul_(150.0)

        x = torch.randn(2, 4, 32)
        ref = model(x)
        assert not torch.isinf(ref).any()

        ep = _export(model, x)
        cast_fp32_to_fp16(ep, calibration_data=[x])
        out = _run_ep(ep, x.half())

        assert not torch.isinf(out).any()
        assert torch.allclose(out.float(), ref, atol=1e-2, rtol=1e-2)

        # The overflowing matmul and softmax should remain in FP32
        softmax_node = next(
            n for n in ep.graph.nodes if n.op == "call_function" and "_softmax" in str(n.target)
        )
        assert softmax_node.meta["val"].dtype == torch.float32

        # Check cast-back to FP16 exists after softmax
        softmax_cast = next(
            n
            for n in ep.graph.nodes
            if n.op == "call_function"
            and n.target == torch.ops.aten._to_copy.default
            and n.args[0] is softmax_node
        )
        assert softmax_cast.kwargs.get("dtype") == torch.float16

    def test_dynamic_calibration_union_of_overflowing_nodes_across_samples(self):
        """Union of overflowing nodes across distinct calibration samples stays in FP32."""

        class _TwoBranchModel(nn.Module):
            def forward(self, x):
                # Branch A
                branch_a = torch.log1p(torch.exp(x[:, 0]))
                # Branch B
                branch_b = torch.log1p(torch.exp(x[:, 1]))
                return branch_a + branch_b

        model = _TwoBranchModel().eval()
        # Sample A overflows branch A (exp(15) > 65504), but not branch B (exp(1) ~ 2.7)
        sample_a = torch.tensor([[15.0, 1.0]])
        # Sample B overflows branch B (exp(15) > 65504), but not branch A (exp(1) ~ 2.7)
        sample_b = torch.tensor([[1.0, 15.0]])

        # Baseline: calibrating with only sample A keeps branch A in FP32 and casts branch B to FP16
        ep_single = _export(model, sample_a)
        cast_fp32_to_fp16(ep_single, calibration_data=[sample_a])
        exp_single = [
            n
            for n in ep_single.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        ]
        assert [n.meta["val"].dtype for n in exp_single] == [torch.float32, torch.float16]

        # Calibrating with both samples preserves the union (both branches) in FP32
        ep = _export(model, sample_a)
        cast_fp32_to_fp16(ep, calibration_data=[sample_a, sample_b])

        # Verify both exp nodes remain in FP32
        exp_nodes = [
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.exp.default
        ]
        assert len(exp_nodes) == 2
        for node in exp_nodes:
            assert node.meta["val"].dtype == torch.float32
            # Boundary cast to FP32 before exp
            assert node.args[0].target == torch.ops.aten._to_copy.default
            assert node.args[0].kwargs.get("dtype") == torch.float32

        # Verify both log1p nodes remain in FP32
        log1p_nodes = [
            n
            for n in ep.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.log1p.default
        ]
        assert len(log1p_nodes) == 2
        for node in log1p_nodes:
            assert node.meta["val"].dtype == torch.float32

        # Verify numerical correctness for both samples
        for sample in [sample_a, sample_b]:
            ref = model(sample)
            out = _run_ep(ep, sample.half())
            assert not torch.isinf(out).any()
            assert torch.allclose(out.float(), ref, atol=1e-3)


# =============================================================================
# ANE TopK Guard and Multi-Output Container Tests
# =============================================================================
class TestANETopKGuard:
    """Tests for guarding torch.topk on ANE and downcasting multi-output containers."""

    class _TopKModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 5)

        def forward(self, x):
            val, idx = torch.topk(x, k=3, dim=-1)
            return self.linear(val), idx

    class _SplitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(5, 5)

        def forward(self, x):
            a, b = torch.split(x, 5, dim=-1)
            return self.linear(a) + b

    class _ExpModel(nn.Module):
        def forward(self, x):
            return torch.exp(x) + 1

    class _OverflowSplitModel(nn.Module):
        def forward(self, x):
            exp_out = torch.exp(x)
            a, b = torch.split(exp_out, 1, dim=-1)
            return torch.log1p(a) + torch.log1p(b)

    @pytest.fixture(autouse=True)
    def _restore_ane_unsafe_ops(self):
        """ANE_UNSAFE_FP16_OPS is module-level mutable state; restore it after each test."""
        saved = set(ANE_UNSAFE_FP16_OPS)
        yield
        ANE_UNSAFE_FP16_OPS.clear()
        ANE_UNSAFE_FP16_OPS.update(saved)

    def _node_dtype(self, ep, target):
        node = next(n for n in ep.graph.nodes if n.target == target)
        val = node.meta["val"]
        return (val[0] if isinstance(val, (tuple, list)) else val).dtype

    def test_ane_unsafe_fp16_ops_constant(self):
        """ANE_UNSAFE_FP16_OPS is a mutable set including aten.topk (matches topk.default)."""
        assert isinstance(ANE_UNSAFE_FP16_OPS, set)
        assert torch.ops.aten.topk in ANE_UNSAFE_FP16_OPS

    def test_topk_guarded_by_default(self):
        """By default, topk runs in FP32 with boundary casts and int64 indices."""
        model = self._TopKModel().eval()
        ep = _export(model, torch.randn(2, 10))
        cast_fp32_to_fp16(ep)

        topk = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.topk.default)
        assert topk.meta["val"][0].dtype == torch.float32
        assert topk.args[0].target == torch.ops.aten._to_copy.default
        assert topk.args[0].kwargs.get("dtype") == torch.float32

        # Values getitem is cast to FP16 before linear; indices getitem stays int64
        val_getitem = next(
            n for n in ep.graph.nodes if n.target == operator.getitem and n.args == (topk, 0)
        )
        cast_back = next(
            n
            for n in ep.graph.nodes
            if n.target == torch.ops.aten._to_copy.default and n.args == (val_getitem,)
        )
        assert cast_back.kwargs.get("dtype") == torch.float16

        idx_getitem = next(
            n for n in ep.graph.nodes if n.target == operator.getitem and n.args == (topk, 1)
        )
        assert idx_getitem.meta["val"].dtype == torch.int64

        linear_op = next(
            n
            for n in ep.graph.nodes
            if n.target in {torch.ops.aten.addmm.default, torch.ops.aten.linear.default}
        )
        assert linear_op.meta["val"].dtype == torch.float16

    @pytest.mark.parametrize(
        "ignored_ops",
        [None, {torch.ops.aten.exp}, lambda node: node.target == torch.ops.aten.exp.default],
        ids=["none", "op_set", "predicate"],
    )
    def test_topk_guard_independent_of_ignored_ops(self, ignored_ops):
        """The ANE guard stays on whatever the user passes as ignored_ops."""
        ep = _export(self._TopKModel().eval(), torch.randn(2, 10))
        cast_fp32_to_fp16(ep, ignored_ops=ignored_ops)
        assert self._node_dtype(ep, torch.ops.aten.topk.default) == torch.float32

    def test_topk_removed_from_ane_unsafe_ops(self):
        """Removing topk from ANE_UNSAFE_FP16_OPS in place disables the guard."""
        ANE_UNSAFE_FP16_OPS.discard(torch.ops.aten.topk)
        ep = _export(self._TopKModel().eval(), torch.randn(2, 10))
        cast_fp32_to_fp16(ep)

        topk = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.topk.default)
        assert topk.meta["val"][0].dtype == torch.float16
        assert topk.args[0].meta["val"].dtype == torch.float16

    def test_op_added_to_ane_unsafe_ops(self):
        """Adding an op to ANE_UNSAFE_FP16_OPS in place keeps it in FP32."""
        ANE_UNSAFE_FP16_OPS.add(torch.ops.aten.exp)
        ep = _export(self._ExpModel().eval(), torch.randn(2, 3))
        cast_fp32_to_fp16(ep)
        assert self._node_dtype(ep, torch.ops.aten.exp.default) == torch.float32

    def test_cast_to_16_bit_precision_applies_guard(self):
        """cast_to_16_bit_precision keeps topk in FP32 by default and with ignored_ops."""
        x = torch.randn(2, 10)
        for kwargs in ({}, {"ignored_ops": {torch.ops.aten.exp}}):
            ep = _export(self._TopKModel().eval(), x)
            cast_to_16_bit_precision(ep, **kwargs)
            assert self._node_dtype(ep, torch.ops.aten.topk.default) == torch.float32

    def test_multi_output_ignored_op_downcast(self):
        """Multi-output ops in ignored_ops downcast getitem outputs for downstream consumers."""
        model = self._SplitModel().eval()
        ep = _export(model, torch.randn(2, 10))
        cast_fp32_to_fp16(ep, ignored_ops={torch.ops.aten.split_with_sizes.default})

        split = next(
            n for n in ep.graph.nodes if n.target == torch.ops.aten.split_with_sizes.default
        )
        assert split.meta["val"][0].dtype == torch.float32

        linear_op = next(
            n
            for n in ep.graph.nodes
            if n.target in {torch.ops.aten.addmm.default, torch.ops.aten.linear.default}
        )
        assert linear_op.meta["val"].dtype == torch.float16

    def test_multi_output_overflow_calibration_getitem_consistent(self):
        """getitem outputs follow the normal cast-back path and cancel against FP32 consumers.

        ``getitem`` always gets an FP32->FP16 cast-back like any other op's output. When the
        consumers are overflowing ops that run in FP32, the FP16->FP32 boundary cast cancels the
        round trip, so the overflowing values never pass through FP16.
        """
        model = self._OverflowSplitModel().eval()
        x = torch.tensor([[15.0, 15.0]])
        ep = _export(model, x)
        cast_fp32_to_fp16(ep, calibration_data=[x])

        for target in (torch.ops.aten.exp.default, torch.ops.aten.log1p.default):
            nodes = [n for n in ep.graph.nodes if n.target == target]
            assert nodes
            assert all(n.meta["val"].dtype == torch.float32 for n in nodes)

        ref = model(x)
        out = _run_ep(ep, x.half())
        assert not torch.isinf(out).any()
        assert torch.allclose(out.float(), ref, atol=1e-3)

    def test_overflowing_getitem_matches_single_output_op(self):
        """An overflowing multi-output op's getitem is cast back like a plain op's output."""

        class _PlainExp(nn.Module):
            def forward(self, x):
                return torch.exp(x)

        class _SplitExp(nn.Module):
            def forward(self, x):
                a, _ = torch.split(torch.exp(x), 1, dim=-1)
                return a

        x = torch.tensor([[15.0, 15.0]])
        out_dtypes = []
        for model in (_PlainExp(), _SplitExp()):
            ep = _export(model.eval(), x)
            cast_fp32_to_fp16(ep, calibration_data=[x])
            out_dtypes.append(ep.module()(x.half()).dtype)

        assert out_dtypes[0] == out_dtypes[1] == torch.float16
