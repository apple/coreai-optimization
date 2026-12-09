# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
Tests for GraphQuantizer and related classes.
"""

import logging
from copy import deepcopy
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError
from torch.export.dynamic_shapes import Dim
from torch.ops import coreai
from torchao.quantization.pt2e.quantizer import (
    QuantizationSpec as TorchAOQuantizationSpec,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

from coreai_opt import ExportBackend
from coreai_opt._utils.metadata_utils import (
    STATE_DICT_METADATA_BUFFER_PREFIX as _COREML_BUFFER_PREFIX,
)
from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization import (
    ModuleQuantizerConfig,
    QuantizationSpec,
    Quantizer,
    QuantizerConfig,
)
from coreai_opt.quantization._graph._annotation_pattern_registry import (
    BaseAnnotationPattern,
    _AnnotationPatternRegistry,
)
from coreai_opt.quantization._graph._annotation_utils import _is_fx_node_floating_point
from coreai_opt.quantization._graph._prepare_for_export import (
    MIL_ACT_QUANT_MODULE_PREFIX as _MIL_ACT_QUANT_MODULE_PREFIX,
)
from coreai_opt.quantization._graph.quantizer import _AnnotationHandler
from coreai_opt.quantization.spec import (
    PerBlockGranularity,
    PerChannelGranularity,
    PerTensorGranularity,
    QuantizationScheme,
    default_activation_quantization_spec,
    default_weight_quantization_spec,
)
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase
from coreai_opt.quantization.spec.qparams_calculator import (
    MovingAverageQParamsCalculator,
    StaticQParamsCalculator,
)
from tests.fixtures.quantization import make_graph_mode_module_boundary_config, make_quant_config
from tests.models.simple import SimpleModel
from tests.test_utils.general import get_fake_quant_nodes


@pytest.fixture
def basic_config():
    """Fixture providing basic quantization config."""
    return QuantizerConfig(
        global_config=ModuleQuantizerConfig(
            op_state_spec={
                "weight": default_weight_quantization_spec(),
            },
            op_input_spec={
                "*": default_activation_quantization_spec(),
            },
            op_output_spec=None,
        )
    )


@pytest.fixture
def weight_input_act_output_act_config():
    """Fixture providing Weight + Activation Quantization config"""
    return QuantizerConfig()


@pytest.fixture
def weight_only_config():
    """Fixture providing weight-only quantization config."""
    return QuantizerConfig(
        global_config=ModuleQuantizerConfig(
            op_state_spec={
                "weight": default_weight_quantization_spec(),
            },
            op_input_spec=None,
            op_output_spec=None,
        )
    )


class TestGraphModeQuantizer:
    """Test cases for GraphQuantizer class."""

    def test_init_with_config(self, simple_conv_linear_model, basic_config):
        """Test GraphQuantizer initialization with config."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        assert quantizer._model is simple_conv_linear_model
        assert quantizer._config == basic_config

    def test_init_without_config(self, simple_conv_linear_model):
        """Test GraphQuantizer initialization without config."""
        quantizer = Quantizer(simple_conv_linear_model)

        assert quantizer._model is simple_conv_linear_model
        assert quantizer._config == QuantizerConfig()

    def test_prepare_basic(self, simple_conv_linear_model, basic_config, simple_model_input):
        """Test basic prepare functionality."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # Check that model is not prepared initially
        assert not quantizer._is_model_prepared(quantizer._model)

        prepared_model = quantizer.prepare((simple_model_input,))

        # Verify expected qparams calculators: 1 static (weight) + 1 moving
        # average (activation) per quantizable op (Conv2d, Linear).
        num_static = num_moving_avg = 0
        for module in prepared_model.modules():
            if isinstance(module, StaticQParamsCalculator):
                num_static += 1
            elif isinstance(module, MovingAverageQParamsCalculator):
                num_moving_avg += 1
        assert num_static == 2
        assert num_moving_avg == 2

        # Check that the model is now a GraphModule
        assert isinstance(prepared_model, torch.fx.GraphModule)

        # Check that the quantizer's internal model was updated
        assert quantizer._model is prepared_model

        # Check that the model is now marked as prepared
        assert quantizer._is_model_prepared(prepared_model)

        # Test that the prepared model can be called
        output = prepared_model(simple_model_input)
        assert output.shape == (1, 10)

    def test_prepare_failure_reaches_the_caller_unchanged(
        self, simple_conv_linear_model, basic_config, simple_model_input, monkeypatch
    ):
        """An exception that takes more than a message to construct keeps its type."""

        def _failing_prepare(*_args, **_kwargs):
            QuantizationSpec(
                dtype=torch.int8, qscheme="asymmetric", scale_dtype=torch.float8_e8m0fnu
            )

        monkeypatch.setattr(
            "coreai_opt.quantization._graph.quantizer.prepare_qat_pt2e", _failing_prepare
        )
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        with pytest.raises(ValidationError, match="requires symmetric") as exc_info:
            quantizer.prepare((simple_model_input,))
        assert exc_info.value.__notes__ == ["prepare_qat_pt2e call failed"]

    def test_prepare_with_dynamic_shapes(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test prepare functionality with dynamic batch size."""

        # Create inputs with different batch sizes to test dynamic shapes
        larger_batch_input = torch.rand(10, 1, 28, 28)

        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # Check that model is not prepared initially
        assert not quantizer._is_model_prepared(quantizer._model)

        # Define dynamic shapes
        prepared_model = quantizer.prepare(
            example_inputs=(larger_batch_input,),
            dynamic_shapes={"x": (Dim.AUTO, Dim.STATIC, Dim.STATIC, Dim.STATIC)},
        )

        # Check that the model is now a GraphModule
        assert isinstance(prepared_model, torch.fx.GraphModule)

        # Check that the quantizer's internal model was updated
        assert quantizer._model is prepared_model

        # Check that the model is now marked as prepared
        assert quantizer._is_model_prepared(prepared_model)

        # Test that the prepared model can be called with larger batch size
        output_large = prepared_model(larger_batch_input)
        assert output_large.shape == (10, 10)

        # Test that the prepared model can be called with original batch size
        output = prepared_model(simple_model_input)
        assert output.shape == (1, 10)

    def test_export_error_message_contains_hints(self, basic_config):
        """Test that export failure error messages contain debugging hints."""

        class DataDependentModel(nn.Module):
            def forward(self, x):
                if x.sum() > 0:
                    return x * 2
                return x * 3

        model = DataDependentModel()
        quantizer = Quantizer(model, basic_config)
        with pytest.raises(RuntimeError, match="Debugging hints"):
            quantizer.prepare(example_inputs=(torch.randn(2, 2),))

    @pytest.mark.requires_coreai
    def test_finalize_with_none_model_arg(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test finalize with None model (uses internal model)."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        quantizer.prepare((simple_model_input,))

        finalized_model = quantizer.finalize()

        assert isinstance(finalized_model, torch.fx.GraphModule)

    def test_prepared_model_supports_torch_inference(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Verify torch-based evaluation uses the prepared model directly."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        assert isinstance(prepared_model, torch.fx.GraphModule)

        # Prepared model retains fake quantize layers for torch-based evaluation
        prepared_fake_quant_nodes = get_fake_quant_nodes(prepared_model)
        assert len(prepared_fake_quant_nodes) > 0

        # Prepared model supports torch-based inference directly
        output = prepared_model(simple_model_input)
        assert output.shape == (1, 10)

    def test_finalize_torch_backend(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Torch finalize folds weight fake quantization and keeps activation fake quantization."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))
        expected_output = prepared_model(simple_model_input)

        finalized_model = quantizer.finalize(prepared_model, ExportBackend.Torch)

        assert isinstance(finalized_model, torch.fx.GraphModule)
        assert not quantizer._is_model_prepared(finalized_model)
        fake_quant_mods = [
            m for m in finalized_model.modules() if isinstance(m, FakeQuantizeImplBase)
        ]
        assert fake_quant_mods, "activation fake quantization must be kept"
        assert all(m.quantization_target != CompressionTargetTensor.WEIGHT for m in fake_quant_mods)
        torch.testing.assert_close(finalized_model(simple_model_input), expected_output)

    def test_finalize_torch_backend_keeps_weight_read_directly(self, basic_config, caplog):
        """A weight the graph also reads directly keeps its fake quantization unfolded."""

        class LinearPlusWeightSum(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x) + self.linear.weight.sum()

        example_input = torch.randn(2, 8)
        quantizer = Quantizer(LinearPlusWeightSum(), basic_config)
        prepared_model = quantizer.prepare((example_input,))
        expected_output = prepared_model(example_input)

        with caplog.at_level(logging.WARNING):
            finalized_model = quantizer.finalize(prepared_model, ExportBackend.Torch)

        assert any(
            isinstance(m, FakeQuantizeImplBase)
            and m.quantization_target == CompressionTargetTensor.WEIGHT
            for m in finalized_model.modules()
        )
        assert "keeping its fake quantization" in caplog.text
        torch.testing.assert_close(finalized_model(example_input), expected_output)

    def test_finalize_after_deepcopy(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Finalizing a deepcopy of a prepared GraphModule must succeed."""

        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))
        copied_prepared_model = deepcopy(prepared_model)

        assert quantizer._is_model_prepared(copied_prepared_model)

        finalized_model = quantizer.finalize(copied_prepared_model, ExportBackend.Torch)

        assert isinstance(finalized_model, torch.fx.GraphModule)
        output = finalized_model(simple_model_input)
        assert output.shape == (1, 10)

    def test_finalize_after_state_dict_roundtrip(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Save the prepared state_dict, reload into a fresh prepared model, then finalize.

        Calibration uses an input with a different scale than the eval input so
        the calibrated activation qparams encode information that must survive
        the state_dict round-trip — without ``load_state_dict``, the freshly
        prepared model produces a meaningfully different output.
        """
        calibration_input = simple_model_input * 5.0

        quantizer_a = Quantizer(simple_conv_linear_model, basic_config)
        prepared_a = quantizer_a.prepare((simple_model_input,))
        with quantizer_a.calibration_mode():
            prepared_a(calibration_input)
        expected_output = prepared_a(simple_model_input)
        saved_state_dict = prepared_a.state_dict()

        quantizer_b = Quantizer(SimpleModel(), basic_config)
        prepared_b = quantizer_b.prepare((simple_model_input,))
        prepared_b.load_state_dict(saved_state_dict)

        finalized_b = quantizer_b.finalize(prepared_b, ExportBackend.Torch)
        actual_output = finalized_b(simple_model_input)

        assert torch.allclose(expected_output, actual_output)

    def test_finalize_mil_backend(
        self,
        simple_conv_linear_model: torch.nn.Module,
        basic_config: QuantizerConfig,
        simple_model_input: torch.Tensor,
    ) -> None:
        """Test CoreML backend export with weight and activation quantization."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        fake_quant_nodes = get_fake_quant_nodes(prepared_model)

        finalized_model = quantizer.finalize(backend=ExportBackend.CoreML)
        assert not quantizer._is_model_prepared(finalized_model)

        # Count activation quantization modules (Sequential containing
        # quantize + dequantize)
        # Only count parent modules, not their children (quantize/dequantize submodules)
        activation_quant_modules = [
            name
            for name, module in finalized_model.named_modules()
            if name.startswith(_MIL_ACT_QUANT_MODULE_PREFIX) and "." not in name
        ]

        # Count weight quantization metadata buffers
        weight_metadata_buffers = [
            name
            for name, _ in finalized_model.named_buffers()
            if _COREML_BUFFER_PREFIX in name and "weight" in name
        ]

        # CoreML export transforms fake quants into different representations:
        # - Weight fake quants -> CoreML metadata buffers (4 properties each:
        #   compression_type, n_bits, scale, zero_point)
        # - Activation fake quants -> Sequential modules with quantize/dequantize
        # Total fake quants = (weight buffers // 4) + activation modules
        assert len(fake_quant_nodes) == (
            len(weight_metadata_buffers) // 4 + len(activation_quant_modules)
        )

    @pytest.mark.requires_coreai
    def test_finalize_mlir_backend(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test that CoreAI backend inserts coreai ops"""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        fake_quant_nodes = get_fake_quant_nodes(prepared_model)
        assert len(fake_quant_nodes) == 4

        finalized_model = quantizer.finalize(backend=ExportBackend.CoreAI)
        assert not quantizer._is_model_prepared(finalized_model)

        blockwise_shift_scale_nodes = finalized_model.graph.find_nodes(
            op="call_function", target=coreai.constexpr_blockwise_shift_scale
        )
        quantize_nodes = finalized_model.graph.find_nodes(
            op="call_function", target=coreai.quantize
        )
        dequantize_nodes = finalized_model.graph.find_nodes(
            op="call_function", target=coreai.dequantize
        )

        assert len(fake_quant_nodes) == len(blockwise_shift_scale_nodes) + len(quantize_nodes)
        assert len(quantize_nodes) == len(dequantize_nodes)

    def test_observer_fake_quant_status(
        self,
        simple_conv_linear_model,
        basic_config,
        simple_model_input,
    ):
        """Test observer and fake quant status"""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Verify that observers are disabled and fake quant is enabled after prepare
        for _name, module in prepared_model.named_modules():
            if isinstance(module, FakeQuantizeImplBase):
                assert module.observer_enabled.item() == 0
                assert module.fake_quant_enabled.item() == 1

        # Test entering calibration mode
        with quantizer.calibration_mode():
            # Verify that observers are enabled. Weight FQ stays on so
            # activation observers see the effect of quantized weights;
            # activation FQ is disabled so observers collect raw stats.
            for _name, module in prepared_model.named_modules():
                if isinstance(module, FakeQuantizeImplBase):
                    assert module.observer_enabled.item() == 1
                    expected_fq = (
                        1 if module.quantization_target == CompressionTargetTensor.WEIGHT else 0
                    )
                    assert module.fake_quant_enabled.item() == expected_fq

        # # Verify that observers are disabled and fake quant is enabled on exit
        for _name, module in prepared_model.named_modules():
            if isinstance(module, FakeQuantizeImplBase):
                assert module.observer_enabled.item() == 0
                assert module.fake_quant_enabled.item() == 1

    def test_calibration_mode_exception_handling(
        self,
        simple_conv_linear_model,
        basic_config,
        simple_model_input,
    ):
        """Test calibration_mode properly handles exceptions."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Test that cleanup happens even when exception is raised
        with pytest.raises(ValueError):
            with quantizer.calibration_mode():
                raise ValueError("Test exception")

        # Verify cleanup still occurred
        for _name, module in prepared_model.named_modules():
            if isinstance(module, FakeQuantizeImplBase):
                assert module.observer_enabled.item() == 0
                assert module.fake_quant_enabled.item() == 1

    def test_calibration_mode_with_external_model(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test calibration_mode with external model parameter."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Create another prepared model
        other_model = SimpleModel()
        other_quantizer = Quantizer(other_model, basic_config)
        other_prepared_model = other_quantizer.prepare((simple_model_input,))

        # Before calibration, quantizer's internal model should point to prepared model
        assert quantizer._model is prepared_model

        # Test calibration_mode with external prepared model
        with quantizer.calibration_mode(other_prepared_model):
            # Verify that observers are enabled on the external model. Weight FQ
            # stays on; activation FQ is off.
            for _name, module in other_prepared_model.named_modules():
                if isinstance(module, FakeQuantizeImplBase):
                    assert module.observer_enabled.item() == 1
                    expected_fq = (
                        1 if module.quantization_target == CompressionTargetTensor.WEIGHT else 0
                    )
                    assert module.fake_quant_enabled.item() == expected_fq

            # The quantizer's internal model should be updated to the provided model
            assert quantizer._model is other_prepared_model

        # Verify cleanup occurred on the external model
        for _name, module in other_prepared_model.named_modules():
            if isinstance(module, FakeQuantizeImplBase):
                assert module.observer_enabled.item() == 0
                assert module.fake_quant_enabled.item() == 1

    def test_end_to_end_workflow(self, simple_conv_linear_model, basic_config, simple_model_input):
        """Test complete quantization workflow."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)
        simple_model_input_1 = simple_model_input
        simple_model_input_2 = torch.rand(1, 1, 28, 28)
        simple_model_input_3 = torch.rand(1, 1, 28, 28)

        # Step 1: Prepare
        prepared_model = quantizer.prepare((simple_model_input_1,))
        assert isinstance(prepared_model, torch.fx.GraphModule)
        # prepared model output should not match base model, since fake quant is enabled
        assert not torch.equal(
            prepared_model(simple_model_input_1),
            simple_conv_linear_model(simple_model_input_1),
        )

        # Step 2: Calibration (simulate)
        with quantizer.calibration_mode():
            prepared_out = prepared_model(simple_model_input_2)
            original_out = simple_conv_linear_model(simple_model_input_2)
            # prepared model output should NOT match base model: weight fake
            # quant stays on during calibration so activation observers see the
            # effect of quantized weights. Only activation FQ is disabled.
            assert not torch.equal(prepared_out, original_out)

        pre_finalize_out = prepared_model(simple_model_input_3)

        try:
            _p = deepcopy(prepared_model)
        except Exception as e:
            assert f"Deepcopy failed for prepared model with error: {e}"

        # Step 3: Finalize
        finalized_model = quantizer.finalize(backend=ExportBackend.Torch)
        assert isinstance(finalized_model, torch.fx.GraphModule)
        # prepare model output before finalize should match output after finalize
        final_output = finalized_model(simple_model_input_3)
        torch.testing.assert_close(final_output, pre_finalize_out)

        # Test output shape
        assert final_output.shape == (1, 10)

    def test_prepare_export_with_no_grad_flag(self, basic_config):
        """Test prepare with export_with_no_grad flag."""

        class CustomModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 10)
                self.linear2 = torch.nn.Linear(10, 20)

            def forward(self, x):
                if torch.is_grad_enabled():
                    return self.linear1(x)
                else:
                    return self.linear2(x)

        model = CustomModule()
        example_input = torch.rand(1, 10)
        # Test with export_with_no_grad=True (default)
        quantizer = Quantizer(model, basic_config)
        prepared_model_true = quantizer.prepare(example_inputs=(example_input,))

        # Test prepared model output shape
        output_true = prepared_model_true(example_input)
        assert output_true.shape == (1, 20)

        # Test with export_with_no_grad=False
        quantizer2 = Quantizer(model, basic_config)
        prepared_model_false = quantizer2.prepare(
            example_inputs=(example_input,), export_with_no_grad=False
        )

        # Test prepared model output shape
        output_false = prepared_model_false(example_input)
        assert output_false.shape == (1, 10)

    def test_prepare_with_symint_mul_partition_collision(self):
        """Verify prepare() handles a SourcePartition with multiple call_function nodes.

        torch.export's ``insert_deferred_runtime_asserts`` synthesizes one SymInt
        ``mul`` per shape-runtime assertion, all sharing one ``torch_fn`` tag, so
        they collapse into a single ``SourcePartition``. The annotator splits it
        into one partition per node, and the downstream ``_is_fx_node_floating_point``
        filter no-ops on the SymInt inputs.
        """

        H, W, B, embed_dim = 4, 4, 1, 8
        num_iters = 2  # >=2 to force the synthesized muls to collide.

        class SymIntMulModel(nn.Module):
            def __init__(self, num_iters: int, embed_dim: int) -> None:
                super().__init__()
                self.num_iters = num_iters
                self.linear = nn.Linear(embed_dim, embed_dim)

            def forward(self, x: torch.Tensor, spatial_shapes: torch.Tensor) -> torch.Tensor:
                for i in range(self.num_iters):
                    h = spatial_shapes[i, 0].item()
                    w = spatial_shapes[i, 1].item()
                    # The h * w == x.size(1) runtime assertion is synthesized as a
                    # SymInt mul node by ``insert_deferred_runtime_asserts``; one per
                    # iteration, all sharing one ``torch_fn`` tag — the partition
                    # collision this test guards against. The view itself uses static
                    # H, W instead of the SymInts to avoid the data-dependent reshape
                    # guards that fail to discharge on torch 2.8.
                    torch._check(h >= 0)
                    torch._check(w >= 0)
                    torch._check(h * w == x.size(1))
                    x_view = x.view(x.size(0), H, W, x.size(-1))
                    x_view = x_view.flatten(1, 2)
                    x = self.linear(x_view)
                return x

        model = SymIntMulModel(num_iters=num_iters, embed_dim=embed_dim).eval()
        example_inputs = (
            torch.randn(B, H * W, embed_dim),
            torch.tensor([[H, W]] * num_iters, dtype=torch.long),
        )

        act_only_config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec={"*": default_activation_quantization_spec()},
                op_output_spec={"*": default_activation_quantization_spec()},
            )
        )

        quantizer = Quantizer(model, act_only_config)
        prepared_model = quantizer.prepare(example_inputs=example_inputs)
        assert isinstance(prepared_model, torch.fx.GraphModule)

        # The collision precondition: torch.export synthesized multiple SymInt muls.
        sym_mul_nodes = [
            n
            for n in prepared_model.graph.nodes
            if n.op == "call_function"
            and "mul" in n.name
            and isinstance(n.meta.get("val"), torch.SymInt)
        ]
        assert len(sym_mul_nodes) >= 2, (
            f"expected multiple SymInt mul nodes, got {[n.name for n in sym_mul_nodes]}"
        )

        # Per iteration the fp chain is `view -> flatten -> linear`, with one observer
        # on each of the 3 edges (view->flatten, flatten->linear, linear->next). If
        # observers were placed on SymInt ops too, the count would be higher.
        fake_quant_nodes = get_fake_quant_nodes(prepared_model)
        assert len(fake_quant_nodes) == 3 * num_iters


class TestAnnotationHandler:
    """Test cases for AnnotationHandler class."""

    @pytest.fixture
    def temp_pattern(self):
        """Temporarily register an annotation pattern for testing."""
        pattern_name = "_test_pattern"
        assert pattern_name not in _AnnotationPatternRegistry.REGISTRY

        @_AnnotationPatternRegistry.register(pattern_name)
        class TestAnnotator(BaseAnnotationPattern):
            generate_patterns_call_count = 0
            match_single_pattern_call_count = 0
            num_patterns = 0

            @classmethod
            def generate_patterns(cls):
                cls.generate_patterns_call_count += 1
                return [MagicMock() for _ in range(cls.num_patterns)]

            @classmethod
            def match_single_pattern(cls, _model, _pattern):
                cls.match_single_pattern_call_count += 1
                return {}

            @classmethod
            def get_annotator_func(cls):
                pass

        yield TestAnnotator

        del _AnnotationPatternRegistry.REGISTRY[pattern_name]

    def test_init(self, basic_config):
        """Test AnnotationHandler initialization."""
        module_configs = {"conv": ModuleQuantizerConfig()}
        handler = _AnnotationHandler(module_configs, {}, {})
        assert handler._module_configs is module_configs

    def test_annotate_all_patterns_generate_patterns_called_once(self, basic_config, temp_pattern):
        """Test that generate_patterns is called only once per annotation class"""

        NUM_PATTERNS = 3
        temp_pattern.num_patterns = NUM_PATTERNS

        handler = _AnnotationHandler({}, {}, {})

        # Create a simple GraphModule for testing
        model = torch.fx.symbolic_trace(SimpleModel())

        # Call _annotate_all_patterns
        handler._match_all_annotators(model)

        # Verify generate_patterns is called only once per annotation class
        # due to the caching mechanism in get_patterns()
        assert temp_pattern.generate_patterns_call_count == 1, (
            f"Expected generate_patterns to be called once for TestAnnotator, "
            f"but was called {temp_pattern.generate_patterns_call_count} times"
        )
        # Verify annotate_single_pattern is called only once per pattern
        assert temp_pattern.match_single_pattern_call_count == NUM_PATTERNS, (
            f"Expected annotate_single_pattern to be called {NUM_PATTERNS} times, but "
            f"was called {temp_pattern.match_single_pattern_call_count} times"
        )


class TestInPlaceActivationPatternCoverage:
    """An in-place activation must not fragment its conv-bn-relu pattern group.

    ResNet50 is the motivating shape: ReLU is in-place throughout, and
    ``prepare_qat_pt2e`` reparameterizes conv-bn rather than folding it, so a
    fragmented group puts observers on ``conv2d -> div`` and ``batch_norm ->
    relu_``. On a W8A8 benchmark that was 66 extra activation fake-quants, 0.22 pp
    top-1 and ~13% eval time.
    """

    @staticmethod
    def _w8a8_config() -> QuantizerConfig:
        """Per-tensor int8 activations, per-channel int8 weights."""
        act = QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerTensorGranularity(),
        )
        weight = QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerChannelGranularity(axis=0),
        )
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_input_spec={"*": act},
                op_output_spec={"*": act},
                op_state_spec={"weight": weight},
            )
        ).set_execution_mode("graph")

    class _ConvBnRelu(nn.Module):
        """The minimal unit: conv -> bn -> relu, in-place or not."""

        def __init__(self, inplace: bool) -> None:
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 1, bias=False)
            self.bn = nn.BatchNorm2d(4)
            self.relu = nn.ReLU(inplace=inplace)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.bn(self.conv(x)))

    class _Bottleneck(nn.Module):
        """ResNet50 bottleneck: two conv-bn-relu_, then conv-bn, add, relu_."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 4, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(4)
            self.conv2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(4)
            self.conv3 = nn.Conv2d(4, 4, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(4)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            return self.relu(out + x)

    _INPUT = (torch.randn(2, 4, 8, 8),)

    def _prepare(self, model: nn.Module):
        return Quantizer(model.eval(), self._w8a8_config()).prepare(example_inputs=self._INPUT)

    @staticmethod
    def _fake_quant_consumers(prepared) -> dict[str, int]:
        """Count fake-quant modules by the op that consumes each one."""
        fq_targets = {
            name
            for name, module in prepared.named_modules()
            if isinstance(module, FakeQuantizeImplBase)
        }
        counts: dict[str, int] = {}
        for node in prepared.graph.nodes:
            if node.op != "call_module" or node.target not in fq_targets:
                continue
            for user in node.users:
                key = str(user.target) if user.op == "call_function" else user.op
                counts[key] = counts.get(key, 0) + 1
        return counts

    def test_inplace_relu_quantizes_same_as_out_of_place(self) -> None:
        """The two models are numerically identical, so they must quantize alike."""
        inplace = self._fake_quant_consumers(self._prepare(self._ConvBnRelu(True)))
        out_of_place = self._fake_quant_consumers(self._prepare(self._ConvBnRelu(False)))

        # Keyed by consumer op, which differs only in the relu variant itself.
        assert inplace.pop("aten.relu_.default", 0) == 0
        assert out_of_place.pop("aten.relu.default", 0) == 0
        assert inplace == out_of_place

    @pytest.mark.parametrize("inplace", [True, False])
    def test_no_observer_on_pattern_internal_edges(self, inplace: bool) -> None:
        """``conv2d -> div`` and ``bn -> relu`` are internal to the pattern.

        ``div`` is a reparameterization artifact, not a quantizable pattern, so an
        observer feeding it means the group fragmented.
        """
        consumers = self._fake_quant_consumers(self._prepare(self._ConvBnRelu(inplace)))
        assert "aten.div.Tensor" not in consumers
        assert "aten.relu_.default" not in consumers
        assert "aten.relu.default" not in consumers

    def test_bottleneck_observers_only_at_block_boundaries(self) -> None:
        """A bottleneck quantizes its conv weights and the residual add, nothing else."""
        consumers = self._fake_quant_consumers(self._prepare(self._Bottleneck()))

        assert consumers.get("aten.conv2d.default") == 6  # 3 activations + 3 weights
        assert consumers.get("aten.add.Tensor") == 2  # both residual-add inputs
        assert "aten.div.Tensor" not in consumers
        assert "aten.relu_.default" not in consumers


class TestCatOfSigmoidReconciliation:
    """End-to-end reconciliation on a YOLOX-shape cat-of-sigmoid model.

    Exercises the full annotation pipeline (pattern match → reconcile →
    resolve) on the pattern that motivated the reconciler: a ``cat`` group
    whose branches disagree on qscheme (one plain conv branch wants
    symmetric; two sigmoid branches want affine via op-intrinsic override).
    The reconciler must lattice-join to affine, pick a topo-first anchor,
    and give every other slot a SharedQuantizationSpec pointing at it.
    """

    class _CatOfSigmoid(nn.Module):
        """``cat([reg_conv(x), sigmoid(obj_conv(x)), sigmoid(cls_conv(x))])``."""

        def __init__(self) -> None:
            super().__init__()
            self.reg = nn.Conv2d(3, 4, kernel_size=1)
            self.obj = nn.Conv2d(3, 1, kernel_size=1)
            self.cls = nn.Conv2d(3, 8, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            r = self.reg(x)
            o = torch.sigmoid(self.obj(x))
            c = torch.sigmoid(self.cls(x))
            return torch.cat([r, o, c], dim=1)

    @staticmethod
    def _by_target(model: torch.fx.GraphModule, needle: str) -> list[torch.fx.Node]:
        return [n for n in model.graph.nodes if n.op == "call_function" and needle in str(n.target)]

    @staticmethod
    def _annotation(node: torch.fx.Node):
        return node.meta.get(Q_ANNOTATION_KEY)

    def test_cat_of_sigmoid_shared_observer_topology(self, weight_input_act_output_act_config):
        """Every branch in the cat group should end up pointing at one anchor.

        Load-bearing invariants:

        - ``conv2d`` (the ``reg`` branch — topologically first covered node
          in the cat group) carries the concrete ``QuantizationSpec``.
        - Its qscheme is ``ASYMMETRIC``, not symmetric — the two sigmoid
          branches propose asymmetric at ``OP_INTRINSIC_PRIORITY``, which
          outranks the conv branch's user-config symmetric.

          Asserted on the **qparams calculator**, not on
          ``QuantizationSpec.qscheme``. ``_convert_to_pt2e_spec``
          deliberately leaves the torchao-level ``qscheme`` unset, because
          only the qscheme inside the observer's calculator is read
          downstream. Checking the calculator is what proves the reconciled
          value actually reaches runtime — the gap that motivated making the
          reconciled fields, rather than a pre-built observer partial, the
          source of truth.
        - ``sigmoid``, ``sigmoid_1``, and ``cat`` all have
          ``output_qspec = SharedQuantizationSpec(edge_or_node=conv2d)``.
        - The cat's three input slots also share on ``conv2d``.
        - ``conv2d_1`` / ``conv2d_2`` (the two convs feeding the sigmoids
          inside the pattern group) have no ``output_qspec`` — the
          internal-edge slot is intentionally left unannotated so torchao
          doesn't insert a second observer between them and their sigmoid.
        """
        model = self._CatOfSigmoid().eval()
        example_inputs = (torch.randn(1, 3, 8, 8),)

        prepared = Quantizer(model, weight_input_act_output_act_config).prepare(example_inputs)

        convs = self._by_target(prepared, "conv2d")
        sigmoids = self._by_target(prepared, "sigmoid")
        cats = self._by_target(prepared, "cat")

        assert [n.name for n in convs] == ["conv2d", "conv2d_1", "conv2d_2"]
        assert [n.name for n in sigmoids] == ["sigmoid", "sigmoid_1"]
        assert [n.name for n in cats] == ["cat"]

        anchor, internal_conv_1, internal_conv_2 = convs
        sigmoid_a, sigmoid_b = sigmoids
        (cat_node,) = cats

        # Anchor carries a concrete spec, lattice-joined to affine.
        anchor_ann = self._annotation(anchor)
        assert anchor_ann is not None and anchor_ann._annotated
        assert isinstance(anchor_ann.output_qspec, TorchAOQuantizationSpec)
        assert anchor_ann.output_qspec.dtype == torch.int8
        # The reconciled qscheme has to land where it is actually read: inside
        # the observer's qparams calculator.
        anchor_calculator = anchor_ann.output_qspec.observer_or_fake_quant_ctr.callable_args[
            "qparams_calculator"
        ]()
        assert anchor_calculator.qscheme == QuantizationScheme.ASYMMETRIC, (
            f"reconciled qscheme did not reach the calculator: got {anchor_calculator.qscheme}"
        )

        # The two convs feeding the sigmoid pattern get no output_qspec:
        # the sigmoid is annotated on the shared side and the intermediate
        # edge is pattern-internal.
        for internal in (internal_conv_1, internal_conv_2):
            internal_ann = self._annotation(internal)
            assert internal_ann is not None
            assert internal_ann.output_qspec is None, (
                f"{internal.name} is a pattern-internal producer feeding "
                f"sigmoid; its output slot must not be annotated."
            )

        # Every other slot in the group shares on the anchor.
        for sharer in (sigmoid_a, sigmoid_b, cat_node):
            sharer_ann = self._annotation(sharer)
            assert sharer_ann is not None and sharer_ann._annotated
            assert isinstance(sharer_ann.output_qspec, SharedQuantizationSpec)
            assert sharer_ann.output_qspec.edge_or_node is anchor, (
                f"{sharer.name}.output_qspec should share on {anchor.name}, "
                f"got {sharer_ann.output_qspec.edge_or_node}"
            )

        # cat's three inputs share on the anchor too.
        cat_ann = self._annotation(cat_node)
        cat_input_producers = list(cat_ann.input_qspec_map.keys())
        assert cat_input_producers == [anchor, sigmoid_a, sigmoid_b]
        for producer, input_spec in cat_ann.input_qspec_map.items():
            assert isinstance(input_spec, SharedQuantizationSpec), (
                f"cat.input[{producer.name}] should be a SharedQuantizationSpec, "
                f"got {type(input_spec).__name__}"
            )
            assert input_spec.edge_or_node is anchor

        # Sanity: model still runs forward after annotation.
        out = prepared(*example_inputs)
        assert out.shape == (1, 4 + 1 + 8, 8, 8)


class TestAPIOrdering:
    def test_multiple_prepare_calls(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test calling prepare multiple times should raise error."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # First prepare
        prepared_model1 = quantizer.prepare((simple_model_input,))
        assert isinstance(prepared_model1, torch.fx.GraphModule)
        assert quantizer._is_model_prepared(prepared_model1)

        # Second prepare should raise RuntimeError
        with pytest.raises(RuntimeError, match="Model has already been prepared"):
            quantizer.prepare((simple_model_input,))

    def test_finalize_before_prepare(self, simple_conv_linear_model, basic_config):
        """Test calling finalize before prepare should raise error."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # Verify model is not prepared
        assert not quantizer._is_model_prepared(quantizer._model)

        # Should raise RuntimeError when trying to finalize unprepared model
        with pytest.raises(RuntimeError, match="Model must be prepared before finalization"):
            quantizer.finalize(None, ExportBackend.Torch)

    def test_calibration_mode_before_prepare(self, simple_conv_linear_model, basic_config):
        """Test calling calibration_mode before prepare should raise error."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # Verify model is not prepared
        assert not quantizer._is_model_prepared(quantizer._model)

        # Should raise RuntimeError when trying to enter calibration mode
        # with unprepared model
        with pytest.raises(
            RuntimeError,
            match="Model must be prepared before entering calibration mode",
        ):
            with quantizer.calibration_mode():
                pass

    @pytest.mark.requires_coreai
    def test_prepared_attribute_persistence(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test that prepared attribute persists on the model."""
        quantizer = Quantizer(simple_conv_linear_model, basic_config)

        # Initially not prepared
        assert not quantizer._is_model_prepared(quantizer._model)

        # Prepare the model
        prepared_model = quantizer.prepare((simple_model_input,))

        # Check prepared attribute is set and accessible
        assert quantizer._is_model_prepared(prepared_model)

        # Check that the attribute persists through operations
        with quantizer.calibration_mode():
            assert quantizer._is_model_prepared(quantizer._model)

        # Still prepared after calibration
        assert quantizer._is_model_prepared(quantizer._model)

        # Check that the attribute is removed after finalize
        finalized_model = quantizer.finalize()
        assert not quantizer._is_model_prepared(finalized_model)


class TestGraphModeQuantizerTrainingMode:
    def _get_fake_quant_modules(self, model):
        fake_quants = []
        for module in model.modules():
            if isinstance(module, FakeQuantizeImplBase):
                fake_quants.append(module)
        return fake_quants

    def test_training_mode_state_validation(
        self, simple_conv_linear_model, simple_model_input, weight_only_config
    ):
        """
        Checks that the observer state and fake quant state is
        as expected before training mode, while in training mode,
        and after exiting training mode
        """
        model = simple_conv_linear_model

        quantizer = Quantizer(model, weight_only_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        fake_quants = self._get_fake_quant_modules(prepared_model)
        assert len(fake_quants) == 2

        for fq in fake_quants:
            assert fq.fake_quant_enabled[0] == 1
            assert fq.observer_enabled[0] == 0

        with quantizer.training_mode():
            for fq in fake_quants:
                assert fq.fake_quant_enabled[0] == 1
                assert fq.observer_enabled[0] == 1

        for fq in fake_quants:
            assert fq.fake_quant_enabled[0] == 1
            assert fq.observer_enabled[0] == 0

    def test_training_mode_error_handling(self, simple_conv_linear_model, simple_model_input):
        """
        Test that the model raises the right exceptions
        """
        model = simple_conv_linear_model
        config = QuantizerConfig()
        quantizer = Quantizer(model, config)

        with pytest.raises(RuntimeError, match="Model must be prepared"):
            with quantizer.training_mode():
                pass

        quantizer.prepare((simple_model_input,))

        with pytest.raises(TypeError, match="must be a torch.fx.GraphModule"):
            with quantizer.training_mode(model="invalid"):
                pass

    def test_qat_scale_updates(
        self, simple_conv_linear_model, simple_model_input, weight_only_config
    ):
        """Test that quantization scales update during QAT training iterations."""
        model = simple_conv_linear_model

        quantizer = Quantizer(model, weight_only_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        fake_quants = self._get_fake_quant_modules(prepared_model)
        assert len(fake_quants) > 0

        initial_scales = []
        for fq in fake_quants:
            scale, _, _ = fq.calculate_qparams()
            initial_scales.append(scale.clone())

        prev_weights = dict(
            [(name, param.data.clone()) for name, param in prepared_model.named_parameters()]
        )

        optimizer = torch.optim.SGD(prepared_model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()

        with quantizer.training_mode():
            for fq in fake_quants:
                assert fq.observer_enabled[0] == 1, "Observers should be enabled in training mode"
                assert fq.fake_quant_enabled[0] == 1, (
                    "Fake quant should be enabled in training mode"
                )

            for iteration in range(10):
                # Use different input/target combinations to force weight updates
                train_input = torch.rand_like(simple_model_input) * (2.0 + iteration)
                target = torch.randn(simple_model_input.size(0), 10) * (2.0 + iteration)

                output = prepared_model(train_input)
                loss = loss_fn(output, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Check that the weights are getting updated
                for prev_weight, param in zip(
                    prev_weights.values(), prepared_model.parameters(), strict=True
                ):
                    assert not torch.equal(prev_weight, param.data), (
                        f"Weights are not getting updated in training iteration {iteration}"
                    )

                prev_weights = dict(
                    [
                        (name, param.data.clone())
                        for name, param in prepared_model.named_parameters()
                    ]
                )

        final_scales = []
        for fq in fake_quants:
            scale, _, _ = fq.calculate_qparams()
            final_scales.append(scale.clone())

        for initial_scale, final_scale in zip(initial_scales, final_scales, strict=True):
            assert not torch.allclose(initial_scale, final_scale, atol=1e-6), (
                "Some of the scales aren't getting updated"
            )

        for fq in fake_quants:
            scale, _, _ = fq.calculate_qparams()
            assert scale.numel() > 0, "Scale should be computed"
            assert torch.all(scale > 0), "Scale should be positive"


class TestIntegerActivations:
    """
    Test cases for quantizing integer activations
    """

    @pytest.mark.parametrize(
        "val, op, target, expected",
        [
            (
                torch.randn(2, 3, dtype=torch.float32),
                "call_function",
                torch.ops.aten.relu.default,
                True,
            ),
            (
                torch.tensor([0, 1, 2], dtype=torch.int64),
                "call_function",
                torch.ops.aten.argmax.default,
                False,
            ),
            (
                torch.tensor([True, False, True], dtype=torch.bool),
                "call_function",
                torch.ops.aten.gt.Scalar,
                False,
            ),
            (None, "call_module", "embedding", False),
        ],
    )
    def test_is_fx_node_floating_point(self, val, op, target, expected):
        """
        Test _is_fx_node_floating_point helper function with various node types.
        """
        node = torch.fx.Node(
            graph=torch.fx.Graph(), name="test_node", op=op, target=target, args=(), kwargs={}
        )
        node.meta = {"val": val}

        assert _is_fx_node_floating_point(node) is expected

    def test_integer_activation_model_quantization(self, weight_input_act_output_act_config):
        class IntegerActivationModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
                self.embedding = torch.nn.Embedding(16, 32)

            def forward(self, x):
                conv_out = self.conv(x)
                indices = torch.argmax(conv_out, dim=1)
                embedded = self.embedding(indices)

                return conv_out, indices, embedded

        model = IntegerActivationModel()
        input_tensor = torch.randn(2, 3, 28, 28)

        quantizer = Quantizer(model, weight_input_act_output_act_config)
        prepared_model = quantizer.prepare((input_tensor,))
        prepared_model(input_tensor)

    def test_dynamic_shapes_model_quantization(self, weight_input_act_output_act_config):
        class DynamicShapeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(1000, 10)
                self.linear = torch.nn.Linear(10, 5)

            def forward(self, input_ids, seq_lens):

                seq_len_input = input_ids.size(1)
                embedding_out = self.embedding(input_ids)
                offset = seq_len_input - seq_lens

                return self.linear(embedding_out), offset

        model = DynamicShapeModel()
        max_context_length = 128
        dynamic_shapes = {
            "input_ids": {1: torch.export.Dim("seq_ids", max=max_context_length - 1)},
            "seq_lens": None,
        }

        example_input_ids = torch.randint(0, 1000, (1, 10))
        model(example_input_ids, 2)

        quantizer = Quantizer(model, weight_input_act_output_act_config)
        prepared_model = quantizer.prepare(
            (
                example_input_ids,
                2,
            ),
            dynamic_shapes=dynamic_shapes,
        )
        _ = prepared_model(example_input_ids, 2)


class TestSingleElementTensors:
    """
    Graph mode skips activations and states that are non-float or have at most one element
    """

    @staticmethod
    def _assert_no_single_element_tensor_observed(prepared_model):
        fq_nodes = get_fake_quant_nodes(prepared_model)
        assert fq_nodes, "Expected the larger tensors to still be observed"
        for fq_node in fq_nodes:
            observed = fq_node.args[0]
            assert observed.meta["val"].numel() > 1, (
                f"{fq_node.name} observes {observed.name} with shape "
                f"{tuple(observed.meta['val'].shape)}"
            )

    @pytest.mark.parametrize(
        "reduce",
        [
            torch.sum,
            torch.mean,  # shares its observer with its input
            torch.amax,
            torch.amin,
            torch.max,
            torch.min,
            torch.prod,
            torch.var,
            torch.std,
            torch.norm,
            pytest.param(lambda y: torch.logsumexp(y, dim=(0, 1)), id="logsumexp"),
            torch.linalg.vector_norm,
            pytest.param(
                lambda y: torch.sum(y, dim=(0, 1), keepdim=True), id="sum_keepdim"
            ),  # shape (1, 1)
        ],
    )
    def test_reduction_output_not_observed(self, reduce, weight_input_act_output_act_config):
        class ReductionModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)

            def forward(self, x):
                y = self.linear(x)
                return y * reduce(y)

        quantizer = Quantizer(ReductionModel(), weight_input_act_output_act_config)
        prepared_model = quantizer.prepare((torch.randn(2, 8),))

        self._assert_no_single_element_tensor_observed(prepared_model)

    def test_single_element_model_input_not_observed(self, weight_input_act_output_act_config):
        class ScaleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)

            def forward(self, x, scale):
                return self.linear(x) * scale

        quantizer = Quantizer(ScaleModel(), weight_input_act_output_act_config)
        prepared_model = quantizer.prepare((torch.randn(2, 8), torch.tensor(2.0)))

        self._assert_no_single_element_tensor_observed(prepared_model)

    @pytest.mark.parametrize(
        "batch_dim", [Dim.AUTO, Dim("batch", min=1, max=64)], ids=["auto", "min_1"]
    )
    def test_dynamic_batch_activation_observed(self, batch_dim, weight_input_act_output_act_config):
        """A (B, 1) activation is observed, since B is not provably at most one."""

        class KeepdimModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)

            def forward(self, x):
                y = self.linear(x)
                return y * y.sum(dim=1, keepdim=True) + y * y.sum()

        quantizer = Quantizer(KeepdimModel(), weight_input_act_output_act_config)
        prepared_model = quantizer.prepare(
            (torch.randn(4, 8),), dynamic_shapes={"x": (batch_dim, Dim.STATIC)}
        )

        observed_shapes = [
            tuple(fq_node.args[0].meta["val"].shape)
            for fq_node in get_fake_quant_nodes(prepared_model)
        ]
        dynamic_keepdim_shapes = [
            shape
            for shape in observed_shapes
            if len(shape) == 2 and isinstance(shape[0], torch.SymInt) and shape[1] == 1
        ]
        assert dynamic_keepdim_shapes, f"Expected (B, 1) sum to be observed: {observed_shapes}"
        assert () not in observed_shapes, f"Expected 0-d sum not to be observed: {observed_shapes}"
        for batch_size in (1, 17):
            prepared_model(torch.randn(batch_size, 8))

    def test_single_element_module_boundary_not_observed(self):
        class Block(nn.Module):
            def forward(self, y, scale):
                return y * scale, y.sum()

        class BlockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)
                self.block = Block()

            def forward(self, x):
                y = self.linear(x)
                return self.block(y, y.mean())

        config = make_graph_mode_module_boundary_config(
            module_boundary_dtype=torch.int8, module_name="block"
        )
        quantizer = Quantizer(BlockModel(), config)
        prepared_model = quantizer.prepare((torch.randn(2, 8),))

        self._assert_no_single_element_tensor_observed(prepared_model)

    @pytest.mark.parametrize(
        "module_input_spec, expect_warning",
        [
            ({"*": default_activation_quantization_spec()}, False),
            (
                {
                    0: default_activation_quantization_spec(),
                    1: default_activation_quantization_spec(),
                },
                True,
            ),
        ],
        ids=["wildcard", "indexed"],
    )
    def test_non_float_module_boundary_not_observed(
        self, module_input_spec, expect_warning, caplog
    ):
        class Block(nn.Module):
            def forward(self, n, y):
                # The shape integer is consumed first, so it is boundary input 0.
                return y * torch.arange(n, device=y.device)[None, :, None]

        class BlockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)
                self.block = Block()

            def forward(self, x):
                y = self.linear(x)
                return self.block(y.shape[1], y)

        # Only the block boundary is quantized, so the float boundary input y (the linear
        # output) can only be observed through module_input_spec.
        config = QuantizerConfig(
            module_name_configs={
                "block": ModuleQuantizerConfig(module_input_spec=module_input_spec)
            }
        )
        quantizer = Quantizer(BlockModel(), config)
        with caplog.at_level(logging.WARNING):
            # Dim.AUTO on dim 1 makes y.shape[1] a SymInt node rather than a constant.
            prepared_model = quantizer.prepare(
                (torch.randn(2, 4, 8),), dynamic_shapes={"x": (Dim.STATIC, Dim.AUTO, Dim.STATIC)}
            )

        fq_nodes = get_fake_quant_nodes(prepared_model)
        for fq_node in fq_nodes:
            assert _is_fx_node_floating_point(fq_node.args[0]), (
                f"{fq_node.name} observes non-float value {fq_node.args[0].name}"
            )
        self._assert_state_observed(prepared_model, "linear")
        assert any("module_input_spec idx 0" in msg for msg in caplog.messages) is expect_warning

    @staticmethod
    def _assert_state_observed(prepared_model, state_name):
        observed_names = {fq_node.args[0].name for fq_node in get_fake_quant_nodes(prepared_model)}
        assert state_name in observed_names, f"Expected {state_name} to be observed"

    @pytest.mark.parametrize(
        "scale", [torch.tensor(2.0), torch.tensor([2.0])], ids=["0d", "shape_1"]
    )
    def test_single_element_state_not_observed(self, scale):
        class ScaleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 1)  # bias has shape (1,)
                self.scale = nn.Parameter(scale.clone())

            def forward(self, x):
                return self.linear(x) * self.scale

        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"*": default_weight_quantization_spec()},
            )
        )
        quantizer = Quantizer(ScaleModel(), config)
        prepared_model = quantizer.prepare((torch.randn(2, 8),))

        self._assert_no_single_element_tensor_observed(prepared_model)
        self._assert_state_observed(prepared_model, "linear_weight")

    @pytest.mark.parametrize(
        "scale", [torch.tensor(2.0), torch.tensor([2.0])], ids=["0d", "shape_1"]
    )
    def test_single_element_module_state_spec_not_observed(self, scale):
        class Scaler(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(scale.clone())

            def forward(self, y):
                return y * self.scale

        class ScalerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)
                self.scaler = Scaler()

            def forward(self, x):
                return self.scaler(self.linear(x))

        config = QuantizerConfig(
            module_name_configs={
                "scaler": ModuleQuantizerConfig(
                    module_state_spec={"scale": default_weight_quantization_spec()},
                )
            }
        )
        quantizer = Quantizer(ScalerModel(), config)
        prepared_model = quantizer.prepare((torch.randn(2, 8),))

        self._assert_no_single_element_tensor_observed(prepared_model)
        self._assert_state_observed(prepared_model, "linear_weight")


@pytest.mark.parametrize("model_dtype", [torch.float32, torch.float16, torch.bfloat16])
class TestGraphModeHalfPrecisionSupport:
    """Test graph-mode quantization workflow with half precision models"""

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(ExportBackend.Torch, id="torch"),
            pytest.param(ExportBackend.CoreAI, id="coreai", marks=pytest.mark.requires_coreai),
            pytest.param(ExportBackend.CoreML, id="coreml"),
        ],
    )
    def test_prepare_calibrate_finalize_with_half_precision(
        self,
        simple_conv_linear_model,
        weight_input_act_output_act_config,
        simple_model_input,
        model_dtype,
        backend,
    ):
        """Test complete graph-mode workflow with half precision models"""
        model = simple_conv_linear_model.to(dtype=model_dtype)
        example_input = simple_model_input.to(dtype=model_dtype)

        quantizer = Quantizer(model, weight_input_act_output_act_config)
        prepared_model = quantizer.prepare((example_input,))

        with quantizer.calibration_mode():
            for _ in range(3):
                calib_input = torch.rand_like(example_input) * 5.0
                _ = prepared_model(calib_input)

        finalized_model = quantizer.finalize(backend=backend)
        if model_dtype == torch.float32 or backend in [
            ExportBackend.Torch,
            ExportBackend.CoreAI,
        ]:
            output = finalized_model(example_input)
            assert output.shape == (1, 10)
            assert torch.all(torch.isfinite(output)), f"Backend {backend}: output contains inf/nan"
        else:
            # CoreML backend uses torch.quantize_per_tensor C++ bindings
            # which only work on Float tensor
            with pytest.raises(RuntimeError, match="Quantize only works on Float Tensor, got .*"):
                _ = finalized_model(example_input)

        # Verify scale dtypes are correct after finalize for CoreAI backend
        if backend == ExportBackend.CoreAI:
            for key, value in finalized_model.state_dict().items():
                if "scale" in key:
                    assert value.dtype == model_dtype, (
                        f"After finalize with {backend}, key {key}: "
                        f"expected dtype {model_dtype}, got {value.dtype}"
                    )


class TestPreservedAttributes:
    """Test cases for preserved_attributes functionality in graph-mode quantization."""

    @pytest.mark.requires_coreai
    def test_preserved_attributes_on_compressed_model(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test that preserved attributes are available on the prepared model."""
        # Add custom attributes to the model
        simple_conv_linear_model.custom_attr = "test_value"
        simple_conv_linear_model.custom_list = [1, 2, 3]
        simple_conv_linear_model.custom_dict = {"key": "value", "num": 42}

        # Create config with preserved_attributes
        config = QuantizerConfig(
            preserved_attributes=["custom_attr", "custom_list", "custom_dict"],
        )

        quantizer = Quantizer(simple_conv_linear_model, config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Verify attributes are preserved on the prepared model
        assert hasattr(prepared_model, "custom_attr")
        assert prepared_model.custom_attr == "test_value"
        assert hasattr(prepared_model, "custom_list")
        assert prepared_model.custom_list == [1, 2, 3]
        assert hasattr(prepared_model, "custom_dict")
        assert prepared_model.custom_dict == {"key": "value", "num": 42}

        # Finalize the model
        finalized_model = quantizer.finalize()

        # Verify attributes are preserved on the finalized model
        assert hasattr(finalized_model, "custom_attr")
        assert finalized_model.custom_attr == "test_value"
        assert hasattr(finalized_model, "custom_list")
        assert finalized_model.custom_list == [1, 2, 3]
        assert hasattr(finalized_model, "custom_dict")
        assert finalized_model.custom_dict == {"key": "value", "num": 42}

    @pytest.mark.requires_coreai
    def test_preserved_attributes_survive_deepcopy(
        self, simple_conv_linear_model, basic_config, simple_model_input
    ):
        """Test that preserved attributes survive deepcopy of prepared model."""
        simple_conv_linear_model.my_config = {"key": "value"}

        config = QuantizerConfig(preserved_attributes=["my_config"])

        quantizer = Quantizer(simple_conv_linear_model, config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Deepcopy the prepared model
        copied_model = deepcopy(prepared_model)

        # Verify attribute survives deepcopy
        assert hasattr(copied_model, "my_config")
        assert copied_model.my_config == {"key": "value"}

        finalized_model = quantizer.finalize()

        # Deepcopy the finalized model
        copied_model = deepcopy(finalized_model)

        # Verify attribute survives deepcopy
        assert hasattr(copied_model, "my_config")
        assert copied_model.my_config == {"key": "value"}

    def test_preserved_attributes_missing_attribute_warning(
        self, simple_conv_linear_model, basic_config, simple_model_input, caplog
    ):
        """Test that a warning is logged for missing attributes."""
        config = QuantizerConfig(
            preserved_attributes=["nonexistent_attr"],
        )

        quantizer = Quantizer(simple_conv_linear_model, config)

        with caplog.at_level("WARNING"):
            prepared_model = quantizer.prepare((simple_model_input,))

        # Verify warning was logged
        assert any(
            "nonexistent_attr" in record.message and "will be skipped" in record.message
            for record in caplog.records
        )

        # Verify the missing attribute is not on the model
        assert not hasattr(prepared_model, "nonexistent_attr")

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(ExportBackend.Torch, id="torch"),
            pytest.param(ExportBackend.CoreAI, id="coreai", marks=pytest.mark.requires_coreai),
            pytest.param(ExportBackend.CoreML, id="coreml"),
        ],
    )
    def test_preserved_attributes_with_different_backends(
        self, simple_conv_linear_model, basic_config, simple_model_input, backend
    ):
        """Test that preserved attributes work with different export backends."""
        # Add custom attributes to the model
        simple_conv_linear_model.backend_specific_attr = f"value_for_{backend.name}"

        # Create config with preserved_attributes
        config = QuantizerConfig(
            preserved_attributes=["backend_specific_attr"],
        )

        quantizer = Quantizer(simple_conv_linear_model, config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Verify attribute is on prepared model
        assert hasattr(prepared_model, "backend_specific_attr")
        assert prepared_model.backend_specific_attr == f"value_for_{backend.name}"

        # Finalize with specific backend
        finalized_model = quantizer.finalize(backend=backend)

        # Verify attribute is preserved on finalized model
        assert hasattr(finalized_model, "backend_specific_attr")
        assert finalized_model.backend_specific_attr == f"value_for_{backend.name}"


class TestGraphModeQuantizerTrainEval:
    """Test that train/eval mode works on prepared and finalized GraphModules."""

    @staticmethod
    def _is_training(model: torch.fx.GraphModule) -> bool:
        """Check exported model training state via _exported_training attr."""
        return getattr(model, "_exported_training", True)

    def test_prepared_model_train_eval(
        self, simple_conv_linear_model, simple_model_input, weight_only_config
    ):
        """Verify .train() and .eval() don't raise on the prepared model."""
        quantizer = Quantizer(simple_conv_linear_model, weight_only_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Should not raise NotImplementedError
        prepared_model.eval()
        assert not self._is_training(prepared_model)

        prepared_model.train()
        assert self._is_training(prepared_model)

        # Idempotent: calling the same mode twice should not error
        prepared_model.eval()
        prepared_model.eval()
        assert not self._is_training(prepared_model)

    @pytest.mark.requires_coreai
    def test_finalized_model_train_eval(
        self, simple_conv_linear_model, simple_model_input, weight_only_config
    ):
        """Verify .train() and .eval() don't raise on the finalized model."""
        quantizer = Quantizer(simple_conv_linear_model, weight_only_config)
        quantizer.prepare((simple_model_input,))
        finalized_model = quantizer.finalize()

        finalized_model.eval()
        assert not self._is_training(finalized_model)

        finalized_model.train()
        assert self._is_training(finalized_model)

    def test_train_eval_compatible_with_context_managers(
        self, simple_conv_linear_model, simple_model_input, weight_only_config
    ):
        """Verify .eval()/.train() and context managers interact correctly."""
        quantizer = Quantizer(simple_conv_linear_model, weight_only_config)
        prepared_model = quantizer.prepare((simple_model_input,))

        # Put model in eval mode via .eval()
        prepared_model.eval()
        assert not self._is_training(prepared_model)

        # training_mode context manager should switch to train and restore
        with quantizer.training_mode():
            assert self._is_training(prepared_model)
        assert not self._is_training(prepared_model)

        # Put model in train mode via .train()
        prepared_model.train()
        assert self._is_training(prepared_model)

        # calibration_mode switches to eval and restores
        with quantizer.calibration_mode():
            assert not self._is_training(prepared_model)
        assert self._is_training(prepared_model)
        assert prepared_model.training


@pytest.mark.requires_coreai
class TestFP4MLIRExportValidation:
    """Test that FP4 export validation rejects unsupported configurations."""

    @pytest.mark.parametrize(
        "model, input_data, weight_granularity, with_fp4_activation, error_match",
        [
            pytest.param(
                nn.Linear(32, 64),
                torch.randn(1, 32),
                PerTensorGranularity(),
                False,
                "FP4 quantization requires PerBlockGranularity",
                id="per_tensor_granularity_rejected",
            ),
            pytest.param(
                nn.Linear(32, 64),
                torch.randn(1, 32),
                PerBlockGranularity(axis=1, block_size=16),
                False,
                r"FP4 export requires per-axis block sizes \(1, 32\) for a 2D weight",
                id="wrong_block_size_rejected",
            ),
            pytest.param(
                nn.Linear(32, 64),
                torch.randn(1, 32),
                PerBlockGranularity(axis=1, block_size=32),
                True,
                "Core AI export does not support FP4 activation quantization",
                id="fp4_activation_rejected",
            ),
            pytest.param(
                nn.Conv2d(32, 64, (3, 3)),
                torch.randn(1, 32, 5, 5),
                PerBlockGranularity(axis=1, block_size=32),
                False,
                r"FP4 export requires per-axis block sizes \(1, 1, 1, 32\) or \(1, 32, 1, 1\)"
                r" for a 4D weight",
                id="conv_layer_kernel_spanning_blocks_rejected",
            ),
        ],
    )
    def test_fp4_invalid_config_rejected(
        self,
        model,
        input_data,
        weight_granularity,
        with_fp4_activation,
        error_match,
    ):

        activation_spec = None
        if with_fp4_activation:
            activation_spec = QuantizationSpec(
                dtype="float4_e2m1fn",
                qscheme=QuantizationScheme.SYMMETRIC,
                granularity=PerBlockGranularity(axis=1, block_size=32),
            )

        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={
                    "weight": QuantizationSpec(
                        dtype="float4_e2m1fn",
                        qscheme=QuantizationScheme.SYMMETRIC,
                        granularity=weight_granularity,
                    ),
                },
                op_input_spec={"*": activation_spec} if activation_spec else None,
                op_output_spec={"*": activation_spec} if activation_spec else None,
            ),
            execution_mode="graph",
        )
        quantizer = Quantizer(model, config)
        quantizer.prepare((input_data,))

        with pytest.raises(RuntimeError, match=error_match):
            quantizer.finalize(backend=ExportBackend.CoreAI)


@pytest.mark.requires_coreai
class TestFP4ConvMLIRExport:
    """FP4 weights on Conv2d layers: blocks of 32 along input channels."""

    @staticmethod
    def _fp4_config(block_size):
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={
                    "weight": QuantizationSpec(
                        dtype="float4_e2m1fn",
                        qscheme=QuantizationScheme.SYMMETRIC,
                        granularity=PerBlockGranularity(axis=None, block_size=block_size),
                        scale_dtype="float8_e8m0fnu",
                    ),
                },
                op_input_spec=None,
                op_output_spec=None,
            ),
            execution_mode="graph",
        )

    @pytest.mark.parametrize(
        "model, input_shape",
        [
            pytest.param(nn.Conv2d(64, 32, 3, padding=1), (1, 64, 8, 8), id="conv2d_3x3"),
            pytest.param(nn.Conv2d(32, 16, 1), (1, 32, 8, 8), id="conv2d_1x1"),
        ],
    )
    def test_conv_fp4_export_matches_fake_quant(self, model, input_shape):
        x = torch.randn(*input_shape)
        quantizer = Quantizer(model.eval(), self._fp4_config((1, 32, 1, 1)))
        prepared = quantizer.prepare((x,))
        with torch.no_grad(), quantizer.calibration_mode():
            expected = prepared(x)
        finalized = quantizer.finalize(backend=ExportBackend.CoreAI)
        with torch.no_grad():
            actual = finalized(x)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "model, input_shape, block_size, expect_permute",
        [
            pytest.param(nn.Linear(64, 32), (1, 64), (1, 32), False, id="linear_no_permute"),
            pytest.param(
                nn.Conv2d(64, 32, 3, padding=1), (1, 64, 8, 8), (1, 32, 1, 1), True, id="conv2d"
            ),
        ],
    )
    def test_fp4_relayout_permutes_in_finalized_graph(
        self, model, input_shape, block_size, expect_permute
    ):
        """Only Conv2d needs a permute restoring [O, I, kH, kW] after dequantization."""
        x = torch.randn(*input_shape)
        quantizer = Quantizer(model.eval(), self._fp4_config(block_size))
        quantizer.prepare((x,))
        finalized = quantizer.finalize(backend=ExportBackend.CoreAI)

        permutes = [
            n
            for n in finalized.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.permute.default
        ]
        if not expect_permute:
            assert permutes == []
            return

        assert len(permutes) == 1
        (permute,) = permutes
        assert list(permute.args[1]) == [0, 3, 1, 2]
        assert permute.args[0].target == coreai.constexpr_blockwise_shift_scale
        assert all("conv" in str(user.target) for user in permute.users)


class TestBlockSizeMismatchSkipGraphMode:
    """Test that non-divisible block sizes produce a warning and skip quantization in graph mode."""

    @pytest.mark.parametrize(
        ("target", "expected_fq_count"),
        [
            # Weights: only Linear(1000, 1024)'s weight is divisible on axis 0.
            ("weight", 1),
            # Activations: the 768-wide input and 1024-wide output survive; the
            # 1000-wide tensor between the two linears does not.
            ("activation", 2),
        ],
    )
    def test_non_divisible_block_size_warns_and_skips(self, caplog, target, expected_fq_count):
        """Graph mode: non-divisible tensors get their FQ disabled and removed,
        divisible ones stay. Applies to weights and activations alike."""
        # 768 % 32 == 0 and 1024 % 32 == 0, but 1000 % 32 != 0
        model = torch.nn.Sequential(
            torch.nn.Linear(768, 1000),
            torch.nn.Linear(1000, 1024),
        )
        example_inputs = (torch.randn(1, 768),)

        if target == "weight":
            # axis 0 is out_features: 1000 is not divisible, 1024 is.
            spec = QuantizationSpec(
                dtype="int8",
                qscheme="symmetric",
                granularity=PerBlockGranularity(axis=0, block_size=32),
            )
            module_config = ModuleQuantizerConfig(
                op_state_spec={"weight": spec},
                op_input_spec=None,
                op_output_spec=None,
            )
        else:
            # The last axis carries the feature dim for every activation here.
            spec = QuantizationSpec(
                dtype="int8",
                qscheme="symmetric",
                granularity=PerBlockGranularity(axis=-1, block_size=32),
            )
            module_config = ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec={"*": spec},
                op_output_spec={"*": spec},
            )

        config = QuantizerConfig(global_config=module_config, execution_mode="graph")

        quantizer = Quantizer(model, config)

        with caplog.at_level(logging.WARNING):
            prepared_model = quantizer.prepare(example_inputs)

        assert prepared_model is not None
        assert any("Skipping quantization" in msg for msg in caplog.messages)

        fq_modules = [m for m in prepared_model.modules() if isinstance(m, FakeQuantizeImplBase)]
        assert all(not m.is_disabled() for m in fq_modules), (
            "Disabled FQ modules should be removed during prepare()"
        )
        assert len(fq_modules) == expected_fq_count, (
            f"Expected {expected_fq_count} enabled FQ module(s) for the divisible "
            f"tensors, got {len(fq_modules)}"
        )

        # The graph must still be runnable after the disabled nodes were removed.
        assert prepared_model(*example_inputs).shape == (1, 1024)

    def test_skip_warning_names_the_offending_weight(self, caplog):
        """The skip warning identifies the weight by FQN and shape."""
        # axis 0 is out_features: 12 % 8 != 0.
        model = torch.nn.Sequential(torch.nn.Linear(8, 12))
        config = make_quant_config(
            weight_dtype="int8",
            act_dtype=None,
            execution_mode="graph",
            granularity=PerBlockGranularity(axis=0, block_size=8),
        )

        with caplog.at_level(logging.WARNING):
            Quantizer(model, config).prepare((torch.randn(1, 8),))

        skip_messages = [msg for msg in caplog.messages if "Skipping quantization" in msg]
        assert len(skip_messages) == 1, f"Expected one skip warning, got {skip_messages}"
        assert skip_messages[0] == (
            "Tensor '0.weight' (target: CompressionTargetTensor.WEIGHT, shape: (12, 8)) "
            "incompatible with block size configuration: Tensor size 12 along axis 0 is not "
            "divisible by block size 8. Skipping quantization."
        )

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(ExportBackend.CoreML, id="coreml"),
            pytest.param(ExportBackend.CoreAI, id="coreai", marks=pytest.mark.requires_coreai),
        ],
    )
    def test_all_nodes_disabled_finalize_raises_for_no_fq_nodes(self, caplog, backend):
        """Finalize should raise ValueError when all FQ nodes were disabled and removed."""
        # Both linears have out_features=1000, not divisible by block_size=32
        model = torch.nn.Sequential(
            torch.nn.Linear(768, 1000),
            torch.nn.Linear(1000, 1000),
        )
        example_inputs = (torch.randn(1, 768),)

        weight_spec = QuantizationSpec(
            dtype="int8",
            qscheme="symmetric",
            granularity=PerBlockGranularity(axis=0, block_size=32),
        )
        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": weight_spec},
                op_input_spec=None,
                op_output_spec=None,
            ),
            execution_mode="graph",
        )

        quantizer = Quantizer(model, config)

        with caplog.at_level(logging.WARNING):
            prepared_model = quantizer.prepare(example_inputs)

        assert prepared_model is not None
        assert any("Skipping quantization" in msg for msg in caplog.messages)

        # All FQ modules should have been removed during prepare
        fq_modules = [m for m in prepared_model.modules() if isinstance(m, FakeQuantizeImplBase)]
        assert len(fq_modules) == 0, f"Expected 0 FQ modules after prepare(), got {len(fq_modules)}"

        # Finalize should raise since there are no FQ nodes to export
        with pytest.raises(ValueError, match="no fake quantization nodes"):
            quantizer.finalize(backend=backend)


class TestFixedQParamsActivations:
    """
    Tests that activations with analytically known output ranges receive correct fixed qparams.
    """

    @staticmethod
    def _assert_fq_properties(
        fq: FakeQuantizeImplBase,
        expected_qscheme: QuantizationScheme,
        expected_float_range: tuple,
        expected_scale: float,
    ) -> None:
        assert fq.qscheme == expected_qscheme
        assert fq.qparams_calculator.qscheme == expected_qscheme
        assert fq.qscheme == fq.qparams_calculator.qscheme
        # float_range is a list once it round-trips through QuantizationSpec;
        # compare values, not container type.
        assert tuple(fq.qparams_calculator.float_range) == tuple(expected_float_range)
        scale, _, _ = fq.calculate_qparams()
        torch.testing.assert_close(scale, torch.full_like(scale, expected_scale))

    @pytest.mark.parametrize(
        "activation_fn, expected_qscheme, expected_float_range, expected_scale",
        [
            pytest.param(
                torch.sigmoid,
                QuantizationScheme.ASYMMETRIC,
                (0.0, 1.0),
                # Asymmetric [0, 1] over 255 int8 steps: scale = 1/255.
                1.0 / 255.0,
                id="sigmoid",
            ),
            pytest.param(
                torch.tanh,
                QuantizationScheme.SYMMETRIC,
                (-1.0, 1.0),
                # Symmetric [-1, 1] over 255 int8 steps: scale = 2/255.
                2.0 / 255.0,
                id="tanh",
            ),
            pytest.param(
                nn.Hardtanh(-3.0, 3.0),
                QuantizationScheme.SYMMETRIC,
                (-3.0, 3.0),
                # Symmetric [-3, 3] over 255 int8 steps: scale = 6/255.
                6.0 / 255.0,
                id="hardtanh_symmetric",
            ),
            pytest.param(
                nn.Hardtanh(0.0, 6.0),
                QuantizationScheme.ASYMMETRIC,
                (0.0, 6.0),
                # Asymmetric [0, 6] over 255 int8 steps: scale = 6/255.
                6.0 / 255.0,
                id="hardtanh_asymmetric",
            ),
        ],
    )
    def test_fixed_activation_qparams_stable_through_prepare_calibration_and_qat(
        self,
        activation_fn,
        expected_qscheme,
        expected_float_range,
        expected_scale,
    ):
        """Fixed-range activation ops should get the correct qscheme and float_range,
        with a scale that remains unchanged through calibration and QAT."""

        class ActivationLinearActivation(nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.linear = nn.Linear(2, 2, bias=False)
                self._fn = fn

            def forward(self, x):
                x = self.linear(x)
                x = self._fn(x)
                return x

        torch.manual_seed(42)
        model = ActivationLinearActivation(activation_fn).eval()
        example_input = torch.randn(1, 2)

        quantizer = Quantizer(model, QuantizerConfig())
        prepared_model = quantizer.prepare((example_input,))

        # Run one forward to initialize the qparams calculators.
        prepared_model(example_input)

        fq = prepared_model.activation_post_process_2

        # After preparation.
        self._assert_fq_properties(fq, expected_qscheme, expected_float_range, expected_scale)

        # After calibration — qparams should be unchanged.
        with quantizer.calibration_mode():
            for _ in range(5):
                prepared_model(torch.randn(1, 2))

        self._assert_fq_properties(fq, expected_qscheme, expected_float_range, expected_scale)

        # After QAT — qparams should still be unchanged.
        optimizer = torch.optim.SGD(prepared_model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        with quantizer.training_mode():
            for _ in range(5):
                x = torch.randn(1, 2)
                optimizer.zero_grad()
                loss = criterion(prepared_model(x), torch.zeros(1, 2))
                loss.backward()
                optimizer.step()

        self._assert_fq_properties(fq, expected_qscheme, expected_float_range, expected_scale)

    @pytest.mark.parametrize(
        "softmax_fn",
        [
            pytest.param(lambda x, dim: torch.softmax(x, dim=dim), id="torch.softmax"),
            pytest.param(lambda x, dim: torch.nn.functional.softmax(x, dim=dim), id="F.softmax"),
            pytest.param(lambda x, dim: nn.Softmax(dim=dim)(x), id="nn.Softmax"),
            pytest.param(lambda x, dim: x.softmax(dim=dim), id="Tensor.softmax"),
        ],
    )
    @pytest.mark.parametrize("dim", [1, -1])
    @pytest.mark.parametrize("producer", ["linear", "matmul"])
    def test_softmax_fixed_qparams_and_fusion(self, producer, dim, softmax_fn):
        """Softmax after ``linear``/``matmul`` is fused and its output gets fixed [0, 1] qparams.

        The producer's output is not quantized, only the softmax output is, for any ``dim``
        and any way of spelling softmax.
        """

        class SoftmaxModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)

            def forward(self, x, y):
                x = self.linear(x) if producer == "linear" else x @ y
                return softmax_fn(x, dim)

        torch.manual_seed(42)
        model = SoftmaxModel().eval()
        example_inputs = (torch.randn(2, 3, 4), torch.randn(2, 4, 4))

        quantizer = Quantizer(model, QuantizerConfig())
        prepared_model = quantizer.prepare(example_inputs)
        prepared_model(*example_inputs)

        nodes = list(prepared_model.graph.nodes)
        softmax_node = next(n for n in nodes if n.target == torch.ops.aten.softmax.int)
        (output_fq_node,) = softmax_node.users
        fq = getattr(prepared_model, output_fq_node.target)

        # Asymmetric [0, 1] over 255 int8 steps: scale = 1/255.
        self._assert_fq_properties(fq, QuantizationScheme.ASYMMETRIC, (0.0, 1.0), 1.0 / 255.0)

        assert "activation_post_process" not in str(softmax_node.args[0].target)

        with quantizer.calibration_mode():
            for _ in range(5):
                prepared_model(torch.randn(2, 3, 4), torch.randn(2, 4, 4))

        self._assert_fq_properties(fq, QuantizationScheme.ASYMMETRIC, (0.0, 1.0), 1.0 / 255.0)

    def test_relu_output_qparams(self):
        """ReLU output fake quant should have ASYMMETRIC qscheme with float_range=(0, None).

        The min is analytically pinned at 0 (zero_point stays at -128 across all phases),
        while the max remains data-driven (float_range[1] is None).
        """

        class LinearRelu(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2, bias=False)

            def forward(self, x):
                return torch.relu(self.linear(x))

        torch.manual_seed(42)
        model = LinearRelu().eval()
        example_input = torch.randn(1, 2)

        quantizer = Quantizer(model, QuantizerConfig())
        prepared_model = quantizer.prepare((example_input,))
        prepared_model(example_input)

        fq = prepared_model.activation_post_process_2

        assert fq.qscheme == QuantizationScheme.ASYMMETRIC
        assert fq.qparams_calculator.qscheme == QuantizationScheme.ASYMMETRIC
        assert fq.qscheme == fq.qparams_calculator.qscheme
        assert tuple(fq.qparams_calculator.float_range) == (0.0, None)

        # Min is pinned to 0 — zero_point should stay at -128 across all phases.
        _, zp, _ = fq.calculate_qparams()
        assert torch.all(zp == -128)

        with quantizer.calibration_mode():
            for _ in range(5):
                prepared_model(torch.randn(1, 2))

        _, zp, _ = fq.calculate_qparams()
        assert torch.all(zp == -128)

        optimizer = torch.optim.SGD(prepared_model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        with quantizer.training_mode():
            for _ in range(5):
                x = torch.randn(1, 2)
                optimizer.zero_grad()
                loss = criterion(prepared_model(x), torch.zeros(1, 2))
                loss.backward()
                optimizer.step()

        _, zp, _ = fq.calculate_qparams()
        assert torch.all(zp == -128)

    def test_relu_qparams_propagated_through_passthrough_ops(self):
        """Relu's ASYMMETRIC qscheme and pinned-min float_range reach the
        following quantizable op's input FQ, across ``view``, ``squeeze`` and
        ``unsqueeze``.

        Two FQ modules carry the relu-derived qparams — relu's own output and
        ``linear2``'s input — not one. That is deliberate, not a missed
        deduplication: these ops change tensor rank, and a single
        ``QParamsCalculator`` cannot span a rank change (it caches
        ``_resolved_axis`` on first use and sizes its running buffers to the
        first tensor it sees; ``QParamsCalculatorBase._resolve_axis`` states the
        invariant directly). So the two ends keep separate, correctly-shaped
        observers and the reconciler copies the *facts* between them via
        ``InheritFields``.

        Those facts are safe to copy precisely because a passthrough changes no
        values: the tensor at ``linear2``'s input is the same tensor relu
        produced, so relu's proven range still holds. Contrast
        ``cat([relu(a), b])``, where one observer covers two *different*
        tensors and relu's pin is correctly relaxed to cover ``b``.
        """

        class LinearReluPassthroughLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(2, 2, bias=False)
                self.linear2 = nn.Linear(2, 2, bias=False)

            def forward(self, x):
                x = torch.relu(self.linear1(x))
                x = x.view(1, 2)
                x = x.squeeze(0)
                x = x.unsqueeze(0)
                return self.linear2(x)

        torch.manual_seed(42)
        model = LinearReluPassthroughLinear().eval()
        example_input = torch.randn(1, 2)

        quantizer = Quantizer(model, QuantizerConfig())
        prepared_model = quantizer.prepare((example_input,))
        prepared_model(example_input)

        fqs_with_relu_range = [
            (name, m)
            for name, m in prepared_model.named_modules()
            if isinstance(m, FakeQuantizeImplBase)
            and tuple(getattr(m.qparams_calculator, "float_range", ()) or ()) == (0.0, None)
        ]
        assert len(fqs_with_relu_range) == 2, (
            f"Expected 2 FQ modules with float_range=(0.0, None) — relu's own "
            f"output plus linear2's input, reached through the "
            f"view/squeeze/unsqueeze chain. Got {len(fqs_with_relu_range)}: "
            f"{[n for n, _ in fqs_with_relu_range]}"
        )
        for name, fq in fqs_with_relu_range:
            assert fq.qscheme == QuantizationScheme.ASYMMETRIC, (
                f"{name}: expected ASYMMETRIC qscheme"
            )
            assert fq.qparams_calculator.qscheme == QuantizationScheme.ASYMMETRIC, (
                f"{name}: qparams_calculator qscheme mismatch"
            )
            _, zp, _ = fq.calculate_qparams()
            assert torch.all(zp == -128), f"{name}: expected zero_point=-128"


class TestPassthroughChainReconciliation:
    """End-to-end reconciliation on a ``linear -> reshape -> permute`` chain."""

    class _LinearWithReshapeAndPermute(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(8, 3 * 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.qkv(x)
            y = y.reshape(1, -1, 3, 8)  # rank-changing: emits InheritFields
            return y.permute(0, 2, 1, 3)  # rank-preserving: emits ShareObserverInstance

    def test_shape_ops_carry_no_annotation(self, weight_input_act_output_act_config):
        """An annotation on ``reshape`` or ``permute`` could only come from a
        constraint filling a spec no config spoke for."""
        model = self._LinearWithReshapeAndPermute().eval()
        quantizer = Quantizer(model, weight_input_act_output_act_config)
        prepared_model = quantizer.prepare(example_inputs=(torch.randn(1, 4, 8),))

        by_name = {node.name: node for node in prepared_model.graph.nodes}
        # Both survive export, so the assertion below cannot pass vacuously.
        assert {"linear", "reshape", "permute"} <= by_name.keys()

        annotated = {
            name for name, node in by_name.items() if node.meta.get(Q_ANNOTATION_KEY) is not None
        }
        assert annotated == {"linear"}

    def test_linear_observes_its_activations_and_weight(self, weight_input_act_output_act_config):
        """Three observers: the input activation, the weight, and the output
        activation. The shape ops downstream add none."""
        model = self._LinearWithReshapeAndPermute().eval()
        quantizer = Quantizer(model, weight_input_act_output_act_config)
        prepared_model = quantizer.prepare(example_inputs=(torch.randn(1, 4, 8),))

        linear = next(node for node in prepared_model.graph.nodes if node.name == "linear")
        annotation = linear.meta[Q_ANNOTATION_KEY]
        assert annotation.output_qspec is not None
        assert {node.name for node in annotation.input_qspec_map} == {"x", "qkv_weight"}
        assert len(get_fake_quant_nodes(prepared_model)) == 3
