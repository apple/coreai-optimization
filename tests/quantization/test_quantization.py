# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
Quantization tests parametrized across execution modes (graph and eager).

Each test class covers a distinct scenario or feature area of the quantizer.
Tests are parametrized via the ``execution_mode`` fixture so every scenario
runs for both graph and eager mode in a single test definition.
"""

import warnings

import pytest
import torch
import torch.nn as nn

from coreai_opt import ExportBackend
from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization import (
    ModuleQuantizerConfig,
    QuantizationSpec,
    Quantizer,
    QuantizerConfig,
)
from coreai_opt.quantization._export_utils import extract_export_qparams
from coreai_opt.quantization._graph.quantizer import GraphQuantizer
from coreai_opt.quantization.config.quantization_config import QATSchedule
from coreai_opt.quantization.spec import (
    PerBlockGranularity,
    PerChannelGranularity,
    PerTensorGranularity,
    QuantizationComponentFactory,
    QuantizationGranularity,
    QuantizationScheme,
    default_activation_quantization_spec,
    default_weight_quantization_spec,
)
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase
from coreai_opt.quantization.spec.qparams_calculator import (
    DynamicQParamsCalculator,
    MovingAverageQParamsCalculator,
)
from tests.fixtures.quantization import make_quant_config
from tests.models.simple import SimpleLinearModel

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

_EXECUTION_MODES = ["graph", "eager"]


def _make_w8a8_config(execution_mode: str) -> QuantizerConfig:
    return QuantizerConfig(
        global_config=ModuleQuantizerConfig(
            op_state_spec={"weight": default_weight_quantization_spec()},
            op_input_spec={"*": default_activation_quantization_spec()},
            op_output_spec=None,
        )
    ).set_execution_mode(execution_mode)


@pytest.fixture(params=_EXECUTION_MODES, ids=_EXECUTION_MODES)
def execution_mode(request) -> str:
    return request.param


@pytest.fixture
def example_input() -> torch.Tensor:
    return torch.randn(2, 8)


def _count_fake_quant_modules(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, FakeQuantizeImplBase))


def _make_module_name_config(
    execution_mode: str,
    module_name_configs: dict,
) -> QuantizerConfig:
    """W8A8 config with the given module_name_configs applied."""
    return QuantizerConfig(
        global_config=ModuleQuantizerConfig(
            op_state_spec={"weight": default_weight_quantization_spec()},
            op_input_spec={"*": default_activation_quantization_spec()},
            op_output_spec=None,
        ),
        module_name_configs=module_name_configs,
    ).set_execution_mode(execution_mode)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAliasedSubmoduleQuantization:
    """
    The quantizer must correctly handle models where a submodule is reachable
    under more than one attribute name — the pattern used by HuggingFace wrappers
    that hoist backbone children to the top level (e.g. ClipModule).

    Eager mode: expected to pass — hook-based matching is by object identity.
    Graph mode: currently expected to fail — alias name "encoder" ends up in
                module_configs (via named_children() recursion in
                _set_config_for_module) but is absent from
                module_name_to_state_names_map (built with named_modules()
                which deduplicates), causing an AssertionError inside
                _match_and_annotate_state_node.

    For the model used here:
      canonical name: "_model.encoder"
      alias name:     "encoder"
    """

    def _make_model(self) -> nn.Module:
        class _EncoderModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(8, 8)
                self.fc2 = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc2(torch.relu(self.fc1(x)))

        class _BackboneModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = _EncoderModel()
                self.proj = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(self.encoder(x))

        class AliasedSubmoduleModel(nn.Module):
            """
            Wrapper that stores a backbone as self._model and also hoists one of its
            children (encoder) as a top-level alias self.encoder — the same pattern
            used by HuggingFace model wrappers such as ClipModule.

            self._model   — the full backbone (registered first)
            self.encoder  — alias: same object as self._model.encoder
            """

            def __init__(self):
                super().__init__()
                self._model = _BackboneModel()
                self.encoder = self._model.encoder  # alias hoisted to top level
                self.head = nn.Linear(8, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.encoder(x)  # uses the alias path
                x = self._model.proj(x)
                return self.head(x)

        return AliasedSubmoduleModel().eval()

    def _config_excluding_submodule(self, execution_mode: str, module_name: str) -> QuantizerConfig:
        """Global W8A8 config with the named submodule excluded (config=None)."""
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec={"*": default_activation_quantization_spec()},
            ),
            module_name_configs={module_name: None},
        ).set_execution_mode(execution_mode)

    def test_fake_quant_inserted_in_aliased_submodule(self, execution_mode, example_input):
        """Fake-quant modules must be inserted for ops inside the aliased submodule."""
        prepared = Quantizer(self._make_model(), _make_w8a8_config(execution_mode)).prepare(
            (example_input,)
        )
        assert _count_fake_quant_modules(prepared) > 0

    def test_canonical_and_alias_exclusion_same_result(self, execution_mode, example_input):
        """
        Excluding by canonical name and by alias name must produce the same
        fake-quant count — they refer to the same submodule.
        """
        full = Quantizer(self._make_model(), _make_w8a8_config(execution_mode)).prepare(
            (example_input,)
        )
        excl_canonical = Quantizer(
            self._make_model(), self._config_excluding_submodule(execution_mode, "_model.encoder")
        ).prepare((example_input,))
        excl_alias = Quantizer(
            self._make_model(), self._config_excluding_submodule(execution_mode, "encoder")
        ).prepare((example_input,))
        assert _count_fake_quant_modules(excl_canonical) < _count_fake_quant_modules(full)
        assert _count_fake_quant_modules(excl_canonical) == _count_fake_quant_modules(excl_alias)

    def test_later_module_name_config_wins_over_earlier(self, execution_mode, example_input):
        """
        When module_name_configs contains multiple entries that resolve to the same
        module (via canonical name or alias), the later entry in the dict wins and
        is applied to all invocations of that module.

        We verify this by comparing against single-entry configs that represent
        what the winning entry alone would produce:
          - {"_model.encoder": None, "encoder": W8A8} → later W8A8 wins
            → same count as {"encoder": W8A8} alone
          - {"encoder": W8A8, "_model.encoder": None} → later None wins
            → same count as {"_model.encoder": None} alone
        """
        global_mod_config = ModuleQuantizerConfig(
            op_state_spec={"weight": default_weight_quantization_spec()},
            op_input_spec={"*": default_activation_quantization_spec()},
            op_output_spec=None,
        )

        # Later entry is W8A8 → equivalent to only having "encoder": W8A8
        later_incl = Quantizer(
            self._make_model(),
            _make_module_name_config(
                execution_mode, {"_model.encoder": None, "encoder": global_mod_config}
            ),
        ).prepare((example_input,))
        only_incl = Quantizer(
            self._make_model(),
            _make_module_name_config(execution_mode, {"encoder": global_mod_config}),
        ).prepare((example_input,))

        # Later entry is None → equivalent to only having "_model.encoder": None
        later_excl = Quantizer(
            self._make_model(),
            _make_module_name_config(
                execution_mode, {"encoder": global_mod_config, "_model.encoder": None}
            ),
        ).prepare((example_input,))
        only_excl = Quantizer(
            self._make_model(), _make_module_name_config(execution_mode, {"_model.encoder": None})
        ).prepare((example_input,))

        assert _count_fake_quant_modules(later_incl) == _count_fake_quant_modules(only_incl)
        assert _count_fake_quant_modules(later_excl) == _count_fake_quant_modules(only_excl)
        assert _count_fake_quant_modules(later_excl) < _count_fake_quant_modules(later_incl)


class TestReusedModuleQuantization:
    """
    The quantizer must correctly handle models where the same module object is
    used (called) multiple times — the pattern seen in EDSR where a single
    nn.ReLU is shared across 16 residual blocks.

    Here we use a shared nn.Linear so that the reused module is a quantizable op.

    ReusedLinearModel has:
      self.fc       — canonical name, same object as self.fc_alias
      self.fc_alias — alias, same object as self.fc

    forward() calls both self.fc(x) and self.fc_alias(x), producing two separate
    sets of nodes in the exported graph (one per call site).

    Key behaviors to verify:
    - Both call sites get fake-quant nodes (one per invocation, not shared).
    - module_name_config applies to ALL invocations regardless of which name
      (canonical or alias) is used — configuring by module object identity.
    - op_name_config (graph mode) can target individual call-site nodes
      independently, enabling per-invocation configuration.
    """

    def _make_model(self) -> nn.Module:
        class ReusedLinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(8, 8)
                self.fc_alias = self.fc  # same object, different name
                self.head = nn.Linear(8, 4)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.fc(x)  # first invocation
                x = self.fc_alias(x)  # second invocation (same module)
                return self.head(x)

        return ReusedLinearModel().eval()

    def _config_excluding_module(self, execution_mode: str, module_name: str) -> QuantizerConfig:
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec={"*": default_activation_quantization_spec()},
            ),
            module_name_configs={module_name: None},
        ).set_execution_mode(execution_mode)

    def test_fake_quant_inserted_for_each_invocation(self, execution_mode, example_input):
        """
        Each call site of the shared module must get its own fake-quant nodes.
        Excluding the shared module by name must reduce the count compared to
        the fully-quantized baseline.
        """
        full = Quantizer(self._make_model(), _make_w8a8_config(execution_mode)).prepare(
            (example_input,)
        )
        excl = Quantizer(
            self._make_model(), self._config_excluding_module(execution_mode, "fc")
        ).prepare((example_input,))
        assert _count_fake_quant_modules(excl) < _count_fake_quant_modules(full)

    def test_module_name_config_any_alias_excludes_all_invocations(
        self, execution_mode, example_input
    ):
        """
        Excluding by canonical name ('fc') or alias name ('fc_alias') must
        both exclude ALL invocations and produce the same fake-quant count —
        module_name_config applies by module object identity.
        """
        full = Quantizer(self._make_model(), _make_w8a8_config(execution_mode)).prepare(
            (example_input,)
        )
        excl_canonical = Quantizer(
            self._make_model(), self._config_excluding_module(execution_mode, "fc")
        ).prepare((example_input,))
        excl_alias = Quantizer(
            self._make_model(), self._config_excluding_module(execution_mode, "fc_alias")
        ).prepare((example_input,))
        assert _count_fake_quant_modules(full) > _count_fake_quant_modules(excl_canonical)
        assert _count_fake_quant_modules(excl_canonical) == _count_fake_quant_modules(excl_alias)

    def test_op_name_config_allows_per_invocation_config(self, example_input):
        """
        op_name_config targets individual graph nodes by name, enabling
        per-invocation configuration of a shared module (graph mode only).

        We prepare once to discover node names, then build a config that
        excludes just one of the two fc invocations and verify the fake-quant
        count falls strictly between the full and fully-excluded counts.
        """

        # Discover compressible op names from the prepared graph
        discovery_prepared = Quantizer(self._make_model(), _make_w8a8_config("graph")).prepare(
            (example_input,)
        )
        compressible = GraphQuantizer.get_compressible_op_names(discovery_prepared)
        assert len(compressible) >= 2, f"Expected >=2 compressible ops, got: {compressible}"

        # Exclude just the first op via op_name_config
        first_op = sorted(compressible)[0]
        op_excl_config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec={"*": default_activation_quantization_spec()},
                op_name_config={first_op: None},
            )
        ).set_execution_mode("graph")

        full = Quantizer(self._make_model(), _make_w8a8_config("graph")).prepare((example_input,))
        excl_one = Quantizer(self._make_model(), op_excl_config).prepare((example_input,))
        excl_all = Quantizer(
            self._make_model(), self._config_excluding_module("graph", "fc")
        ).prepare((example_input,))

        # Excluding one invocation: count strictly between full and fully-excluded
        assert _count_fake_quant_modules(excl_all) < _count_fake_quant_modules(excl_one)
        assert _count_fake_quant_modules(excl_one) < _count_fake_quant_modules(full)

    def test_later_module_name_config_wins_all_invocations(self, execution_mode, example_input):
        """
        When module_name_configs contains multiple entries resolving to the same
        shared module, the later entry wins and applies to ALL call sites of that
        module (both invocations of self.fc and self.fc_alias).

        Verified by comparing against single-entry equivalent configs:
          - {"fc": None, "fc_alias": W8A8} → later W8A8 wins → same as {"fc_alias": W8A8}
          - {"fc_alias": W8A8, "fc": None} → later None wins → same as {"fc": None}
        """
        global_mod_config = ModuleQuantizerConfig(
            op_state_spec={"weight": default_weight_quantization_spec()},
            op_input_spec={"*": default_activation_quantization_spec()},
            op_output_spec=None,
        )

        later_incl = Quantizer(
            self._make_model(),
            _make_module_name_config(execution_mode, {"fc": None, "fc_alias": global_mod_config}),
        ).prepare((example_input,))
        only_incl = Quantizer(
            self._make_model(),
            _make_module_name_config(execution_mode, {"fc_alias": global_mod_config}),
        ).prepare((example_input,))

        later_excl = Quantizer(
            self._make_model(),
            _make_module_name_config(execution_mode, {"fc_alias": global_mod_config, "fc": None}),
        ).prepare((example_input,))
        only_excl = Quantizer(
            self._make_model(), _make_module_name_config(execution_mode, {"fc": None})
        ).prepare((example_input,))

        assert _count_fake_quant_modules(later_incl) == _count_fake_quant_modules(only_incl)
        assert _count_fake_quant_modules(later_excl) == _count_fake_quant_modules(only_excl)
        assert _count_fake_quant_modules(later_excl) < _count_fake_quant_modules(later_incl)


class TestDynamicActivationQuantization:
    """Lifecycle and finalize-rejection tests for dynamic activation quantization.

    Uses a 2-Linear model (l1=dynamic, l2=moving-average) and walks setup →
    calibration → fake-quant inference. Verifies dynamic qparams change per
    inference while moving-average qparams stay frozen post-calibration.
    """

    @staticmethod
    def _get_activation_fq(prepared_model, execution_mode, layer_prefix, calculator_cls):
        """Find the unique input-activation FakeQuantize for a layer.

        Eager identifies by submodule name (``<layer>_quantize_input``). Graph
        identifies by ``qparams_calculator`` class — each layer in this test
        has a distinct activation spec, so the calculator class is unique.
        """
        if execution_mode == "eager":
            for name, mod in prepared_model.named_modules():
                if name.startswith(layer_prefix) and name.endswith("quantize_input"):
                    return mod
            raise AssertionError(f"No input activation FQ for prefix {layer_prefix!r}")

        matches = [
            m
            for m in prepared_model.modules()
            if isinstance(m, FakeQuantizeImplBase)
            and isinstance(m.qparams_calculator, calculator_cls)
        ]
        assert len(matches) == 1, (
            f"Expected exactly 1 FakeQuantize with {calculator_cls.__name__}, got {len(matches)}"
        )
        return matches[0]

    def _make_mixed_dynamic_static_config(
        self, execution_mode: str, qat_schedule: QATSchedule | None = None
    ) -> QuantizerConfig:
        """l1: dynamic activation; l2: moving-average activation; both: static weight."""
        weight_spec = default_weight_quantization_spec()
        dynamic_act_spec = QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerTensorGranularity(),
            qparam_calculator_cls="dynamic",
        )
        moving_avg_act_spec = default_activation_quantization_spec()
        return QuantizerConfig(
            global_config=None,
            module_name_configs={
                "l1": ModuleQuantizerConfig(
                    op_state_spec={"weight": weight_spec},
                    op_input_spec={"*": dynamic_act_spec},
                    op_output_spec=None,
                    qat_schedule=qat_schedule,
                ),
                "l2": ModuleQuantizerConfig(
                    op_state_spec={"weight": weight_spec},
                    op_input_spec={"*": moving_avg_act_spec},
                    op_output_spec=None,
                    qat_schedule=qat_schedule,
                ),
            },
        ).set_execution_mode(execution_mode)

    def test_dynamic_qparams_lifecycle(self, execution_mode):
        # 1. Initialize model + mixed-spec config and prepare.
        config = self._make_mixed_dynamic_static_config(execution_mode)
        quantizer = Quantizer(SimpleLinearModel(), config)
        prepared_model = quantizer.prepare((torch.randn(4, 64),))

        # 2. Verify calculator types are wired correctly per layer.
        dynamic_fq = self._get_activation_fq(
            prepared_model, execution_mode, "l1", DynamicQParamsCalculator
        )
        moving_avg_fq = self._get_activation_fq(
            prepared_model, execution_mode, "l2", MovingAverageQParamsCalculator
        )
        assert isinstance(dynamic_fq.qparams_calculator, DynamicQParamsCalculator)
        assert isinstance(moving_avg_fq.qparams_calculator, MovingAverageQParamsCalculator)

        # 3. Calibration: feed several batches inside calibration_mode().
        torch.manual_seed(0)
        with quantizer.calibration_mode():
            for _ in range(5):
                prepared_model(torch.randn(4, 64))

        dyn_scale_before_forward = dynamic_fq.qparams_calculator.scale.clone()
        moving_avg_scale_before_forward = moving_avg_fq.qparams_calculator.scale.clone()

        # 4. Fake-quant mode (default after calibration_mode exits): run an input
        #    with deterministically larger magnitude than calibration so dynamic's
        #    recomputed scale provably differs from its calibrated value.
        prepared_model(torch.randn(4, 64) * 10.0)
        dyn_scale_after_forward = dynamic_fq.qparams_calculator.scale.clone()
        moving_avg_scale_after_forward = moving_avg_fq.qparams_calculator.scale.clone()

        # Dynamic recomputes scale per inference; moving-average is frozen post-calibration.
        assert not torch.equal(dyn_scale_before_forward, dyn_scale_after_forward)
        assert torch.equal(moving_avg_scale_before_forward, moving_avg_scale_after_forward)

    @pytest.mark.parametrize(
        "backend,is_supported",
        [
            (ExportBackend.CoreAI, False),
            (ExportBackend.CoreML, False),
            (ExportBackend.Torch, True),
        ],
    )
    def test_finalize_rejects_dynamic_for_non_torch_backends(
        self, execution_mode, backend, is_supported
    ):
        """``finalize`` must reject CoreAI/CoreML for dynamic FakeQuantize
        modules. ``Torch`` is allowed since it keeps activation fake quantization,
        so dynamic qparams are still recomputed every forward."""
        config = self._make_mixed_dynamic_static_config(execution_mode)
        quantizer = Quantizer(SimpleLinearModel(), config)
        prepared_model = quantizer.prepare((torch.randn(4, 64),))

        if is_supported:
            finalized = quantizer.finalize(prepared_model, backend=backend)
            assert finalized is not None
        else:
            with pytest.raises(NotImplementedError, match="dynamic quantization"):
                quantizer.finalize(prepared_model, backend=backend)

    def test_qat_schedule_does_not_disable_dynamic_observer(self, execution_mode):
        """QAT schedule's ``disable_observer`` transition must skip dynamic FQs."""
        config = self._make_mixed_dynamic_static_config(
            execution_mode,
            qat_schedule=QATSchedule(enable_observer=0, enable_fake_quant=1, disable_observer=2),
        )
        quantizer = Quantizer(SimpleLinearModel(), config)
        prepared_model = quantizer.prepare((torch.randn(4, 64),))

        dynamic_fq = self._get_activation_fq(
            prepared_model, execution_mode, "l1", DynamicQParamsCalculator
        )
        moving_avg_fq = self._get_activation_fq(
            prepared_model, execution_mode, "l2", MovingAverageQParamsCalculator
        )

        # Step past disable_observer=2 inside training_mode (which is what
        # actually invokes the schedule via _maybe_apply_qat_schedule).
        with quantizer.training_mode():
            for _ in range(5):
                quantizer.step()

        assert moving_avg_fq.observer_enabled.item() == 0
        assert dynamic_fq.observer_enabled.item() == 1


class TestCalibrationAfterPrepare:
    """Calibrated activation ranges must come from calibration data only.

    ``prepare()`` runs one observed forward pass on ``example_inputs`` to
    initialize qparams. Those statistics must not leak into the running range
    that calibration builds, otherwise two builds with identical calibration
    data but different (often random) example inputs produce different models.
    Only the first observed batch after ``prepare()`` replaces the range; later
    observing phases continue from it.
    """

    _OBSERVING_MODES = ["calibration_mode", "training_mode"]

    @staticmethod
    def _make_config(execution_mode: str, qparam_calculator_cls: str) -> QuantizerConfig:
        """W8A8 config with the given activation qparams calculator."""
        activation_spec = QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerTensorGranularity(),
            qparam_calculator_cls=qparam_calculator_cls,
        )
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec={"*": activation_spec},
                op_output_spec=None,
            )
        ).set_execution_mode(execution_mode)

    @staticmethod
    def _prepare(
        config: QuantizerConfig, example_input: torch.Tensor
    ) -> tuple[Quantizer, nn.Module]:
        torch.manual_seed(0)
        quantizer = Quantizer(SimpleLinearModel().eval(), config)
        return quantizer, quantizer.prepare((example_input,))

    @staticmethod
    def _observe(
        quantizer: Quantizer,
        prepared_model: nn.Module,
        observing_mode: str,
        batches: list[torch.Tensor],
    ) -> None:
        """Run ``batches`` through the model inside ``calibration_mode`` or ``training_mode``."""
        with getattr(quantizer, observing_mode)(), torch.no_grad():
            for batch in batches:
                prepared_model(batch)

    @staticmethod
    def _activation_calculators(prepared_model: nn.Module) -> list[nn.Module]:
        return [
            m.qparams_calculator
            for m in prepared_model.modules()
            if isinstance(m, FakeQuantizeImplBase)
            and m.quantization_target == CompressionTargetTensor.ACTIVATION
        ]

    @staticmethod
    def _activation_scales(prepared_model: nn.Module) -> list[torch.Tensor]:
        return [
            calculator.scale.clone()
            for calculator in TestCalibrationAfterPrepare._activation_calculators(prepared_model)
        ]

    @pytest.mark.parametrize("observing_mode", _OBSERVING_MODES)
    @pytest.mark.parametrize("qparam_calculator_cls", ["moving_average", "global_minmax"])
    def test_calibrated_scales_independent_of_example_inputs(
        self, execution_mode, qparam_calculator_cls, observing_mode
    ):
        config = self._make_config(execution_mode, qparam_calculator_cls)
        generator = torch.Generator().manual_seed(0)
        calibration_data = [torch.rand(4, 64, generator=generator) for _ in range(5)]
        small_example_input = torch.rand(4, 64, generator=generator)
        large_example_input = 100 * torch.randn(4, 64, generator=generator)

        scales = []
        for example_input in (small_example_input, large_example_input):
            quantizer, prepared_model = self._prepare(config, example_input)
            self._observe(quantizer, prepared_model, observing_mode, calibration_data)
            # Calibration must replace the unset marker (+inf/-inf) with real ranges.
            for calculator in self._activation_calculators(prepared_model):
                assert torch.isfinite(calculator.running_min).all()
                assert torch.isfinite(calculator.running_max).all()
            scales.append(self._activation_scales(prepared_model))
        scales_small, scales_large = scales

        assert len(scales_small) > 0
        for scale_small, scale_large in zip(scales_small, scales_large, strict=True):
            torch.testing.assert_close(scale_small, scale_large)

    @pytest.mark.parametrize("second_observing_mode", _OBSERVING_MODES)
    @pytest.mark.parametrize("qparam_calculator_cls", ["moving_average", "global_minmax"])
    def test_second_observing_phase_continues_from_calibrated_range(
        self, execution_mode, qparam_calculator_cls, second_observing_mode
    ):
        """A later calibration_mode or training_mode must update, not replace, calibrated ranges."""
        config = self._make_config(execution_mode, qparam_calculator_cls)
        generator = torch.Generator().manual_seed(0)
        example_input = torch.rand(4, 64, generator=generator)
        large_batch = 50 * torch.rand(4, 64, generator=generator)
        small_batch = torch.rand(4, 64, generator=generator)

        quantizer, prepared_model = self._prepare(config, example_input)
        self._observe(quantizer, prepared_model, "calibration_mode", [large_batch])
        calibrated_scales = self._activation_scales(prepared_model)

        self._observe(quantizer, prepared_model, second_observing_mode, [small_batch])

        continued_scales = self._activation_scales(prepared_model)
        assert len(continued_scales) > 0
        for calibrated, continued in zip(calibrated_scales, continued_scales, strict=True):
            # Replacing the range with the small batch's would shrink the scale ~50x. Global
            # min/max keeps it unchanged; the moving average moves it 1% towards the small batch.
            torch.testing.assert_close(continued, calibrated, rtol=0.05, atol=0.0)

    def test_loaded_state_dict_range_is_updated_not_replaced(self, execution_mode):
        """Resuming calibration from a loaded state_dict must keep the loaded range."""
        generator = torch.Generator().manual_seed(0)
        example_input = torch.rand(4, 64, generator=generator)
        large_batch = 50 * torch.rand(4, 64, generator=generator)
        small_batch = torch.rand(4, 64, generator=generator)

        def prepare() -> tuple[Quantizer, nn.Module]:
            torch.manual_seed(0)
            quantizer = Quantizer(SimpleLinearModel().eval(), _make_w8a8_config(execution_mode))
            return quantizer, quantizer.prepare((example_input,))

        quantizer, prepared_model = prepare()
        with quantizer.calibration_mode(), torch.no_grad():
            prepared_model(large_batch)
        state_dict = prepared_model.state_dict()
        calibrated_scales = self._activation_scales(prepared_model)

        quantizer, prepared_model = prepare()
        prepared_model.load_state_dict(state_dict)
        with quantizer.calibration_mode(), torch.no_grad():
            prepared_model(small_batch)

        resumed_scales = self._activation_scales(prepared_model)
        assert len(resumed_scales) > 0
        for calibrated, resumed in zip(calibrated_scales, resumed_scales, strict=True):
            # The moving average moves 1% towards the small batch, so the scale stays close.
            torch.testing.assert_close(resumed, calibrated, rtol=0.05, atol=0.0)

    def test_partial_load_without_ranges_does_not_keep_prepare_range(self, execution_mode):
        """A ``strict=False`` load without range keys (e.g. weights only) must not keep the
        range observed in ``prepare()``."""
        config = _make_w8a8_config(execution_mode)
        generator = torch.Generator().manual_seed(0)
        calibration_data = [torch.rand(4, 64, generator=generator) for _ in range(5)]
        small_example_input = torch.rand(4, 64, generator=generator)
        large_example_input = 100 * torch.randn(4, 64, generator=generator)

        quantizer, calibrated_model = self._prepare(config, small_example_input)
        self._observe(quantizer, calibrated_model, "calibration_mode", calibration_data)
        expected_scales = self._activation_scales(calibrated_model)

        quantizer, prepared_model = self._prepare(config, large_example_input)
        prepared_model.load_state_dict(dict(calibrated_model.named_parameters()), strict=False)
        self._observe(quantizer, prepared_model, "calibration_mode", calibration_data)

        scales = self._activation_scales(prepared_model)
        assert len(scales) > 0
        for expected, scale in zip(expected_scales, scales, strict=True):
            torch.testing.assert_close(scale, expected)

    def test_uncalibrated_checkpoint_does_not_keep_prepare_range(self, execution_mode):
        """Calibrating after reloading a checkpoint saved before calibration starts afresh."""
        config = _make_w8a8_config(execution_mode)
        generator = torch.Generator().manual_seed(0)
        calibration_data = [torch.rand(4, 64, generator=generator) for _ in range(5)]
        small_example_input = torch.rand(4, 64, generator=generator)
        large_example_input = 100 * torch.randn(4, 64, generator=generator)

        quantizer, prepared_model = self._prepare(config, small_example_input)
        self._observe(quantizer, prepared_model, "calibration_mode", calibration_data)
        expected_scales = self._activation_scales(prepared_model)

        _, uncalibrated_model = self._prepare(config, large_example_input)
        state_dict = uncalibrated_model.state_dict()
        torch.manual_seed(0)
        quantizer = Quantizer(SimpleLinearModel().eval(), config)
        prepared_model = quantizer.prepare((large_example_input,), state_dict=state_dict)
        self._observe(quantizer, prepared_model, "calibration_mode", calibration_data)

        scales = self._activation_scales(prepared_model)
        assert len(scales) > 0
        for expected, scale in zip(expected_scales, scales, strict=True):
            torch.testing.assert_close(scale, expected)

    @pytest.mark.parametrize("float_range", [[-1.0, 1.0], [None, 1.0]], ids=["both", "one_sided"])
    def test_fixed_float_range_keeps_finite_running_range(self, execution_mode, float_range):
        """With fixed ``float_range`` bounds, calibrated running ranges are finite.

        Both bounds fixed: prepare() skips the reset. One bound fixed: the reset runs and the
        first calibration batch replaces the marker.
        """
        activation_spec = QuantizationSpec(dtype=torch.int8, float_range=float_range)
        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec={"*": activation_spec},
                op_output_spec=None,
            )
        ).set_execution_mode(execution_mode)
        quantizer, prepared_model = self._prepare(config, torch.randn(4, 64))
        self._observe(quantizer, prepared_model, "calibration_mode", [torch.rand(4, 64)])

        calculators = self._activation_calculators(prepared_model)
        assert len(calculators) > 0
        for calculator in calculators:
            assert torch.isfinite(calculator.running_min).all()
            assert torch.isfinite(calculator.running_max).all()

    def test_prepared_model_runs_without_calibration(self, execution_mode):
        """prepare() unsets the running range but keeps the qparams from ``example_inputs``."""
        example_input = torch.rand(4, 64)
        _, prepared_model = self._prepare(_make_w8a8_config(execution_mode), example_input)

        calculators = self._activation_calculators(prepared_model)
        assert len(calculators) > 0
        for calculator in calculators:
            assert torch.isposinf(calculator.running_min).all()
            assert torch.isneginf(calculator.running_max).all()
            assert calculator.scale.numel() > 0
        with torch.no_grad():
            assert torch.isfinite(prepared_model(example_input)).all()


class TestSkippedTensorSummary:
    """prepare() must summarize tensors left unquantized due to block size incompatibility."""

    @staticmethod
    def _make_model(depthwise: bool = True) -> nn.Module:
        class ConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(128, 128, 1)
                # Depthwise weight (128, 1, 3, 3) can't be blocked along axis 1.
                self.dw = nn.Conv2d(128, 128, 3, padding=1, groups=128) if depthwise else None
                self.pw = nn.Conv2d(128, 72, 1)
                self.pw2 = nn.Conv2d(72, 128, 1)  # weight (128, 72, 1, 1)
                self.fc = nn.Linear(128, 10)

            def forward(self, x):
                x = self.conv(x)
                if self.dw is not None:
                    x = self.dw(x)
                x = self.pw2(self.pw(x))
                return self.fc(x.mean((2, 3)))

        return ConvModel().eval()

    def test_summary_warning_counts_skipped_tensors(self, execution_mode, caplog):
        config = QuantizerConfig.presets.w4_per_block(
            block_size=128, axis=1, execution_mode=execution_mode
        )
        with pytest.warns(UserWarning, match=r"left 2 tensor\(s\) unquantized") as record:
            Quantizer(self._make_model(), config).prepare((torch.randn(1, 128, 8, 8),))

        assert len([w for w in record if "unquantized" in str(w.message)]) == 1
        # The details the summary points to: one log record per skipped tensor.
        skipped_logs = [
            r.getMessage() for r in caplog.records if "Skipping quantization" in r.getMessage()
        ]
        assert len(skipped_logs) == 2
        assert any("'dw.weight'" in message for message in skipped_logs)

    def test_no_summary_when_nothing_skipped(self, execution_mode):
        config = QuantizerConfig.presets.w4_per_block(
            block_size=8, axis=1, execution_mode=execution_mode
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            Quantizer(self._make_model(depthwise=False), config).prepare(
                (torch.randn(1, 128, 8, 8),)
            )
        assert not [w for w in record if "unquantized" in str(w.message)]


class TestPerBlockActivationQuantization:
    """Per-block activation quantization is supported for prepare/simulation but
    is not exportable."""

    class _TwoConvModel(nn.Module):
        def __init__(self, channels: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv2(self.conv1(x))

    @staticmethod
    def _make_per_block_activation_config(
        execution_mode: str, weight_axis: int = 1, activation_axis: int = -1
    ) -> QuantizerConfig:
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={
                    "weight": QuantizationSpec(
                        dtype=torch.int8,
                        qscheme=QuantizationScheme.SYMMETRIC,
                        granularity=PerBlockGranularity(axis=weight_axis, block_size=16),
                    )
                },
                op_input_spec={
                    "*": QuantizationSpec(
                        dtype=torch.int8,
                        qscheme=QuantizationScheme.SYMMETRIC,
                        granularity=PerBlockGranularity(axis=activation_axis, block_size=16),
                    )
                },
                op_output_spec=None,
            ),
        ).set_execution_mode(execution_mode)

    @pytest.mark.parametrize(
        "weight_axis,expected_weight_scale_shape,activation_axis,expected_activation_scale_shape",
        [
            (1, (32, 2, 1, 1), 1, (1, 2, 16, 16)),
            (0, (2, 32, 1, 1), -1, (1, 32, 16, 1)),
        ],
    )
    def test_per_block_scale_shape(
        self,
        execution_mode,
        weight_axis,
        expected_weight_scale_shape,
        activation_axis,
        expected_activation_scale_shape,
    ):
        """Weight and Activations should use respective logic for block_size"""
        config = self._make_per_block_activation_config(
            execution_mode, weight_axis, activation_axis
        )

        example_input = torch.randn(1, 32, 16, 16)
        quantizer = Quantizer(self._TwoConvModel(), config)
        prepared_model = quantizer.prepare((example_input,))
        prepared_model(example_input)

        act_scale_shapes = {
            tuple(m.calculate_qparams()[0].shape)
            for m in prepared_model.modules()
            if isinstance(m, FakeQuantizeImplBase)
            and m.quantization_target == CompressionTargetTensor.ACTIVATION
            and not m.is_disabled()
        }
        assert act_scale_shapes == {expected_activation_scale_shape}, (
            f"Expected activation scale shape {expected_activation_scale_shape}, "
            f"got {act_scale_shapes}"
        )

        weight_scale_shapes = {
            tuple(m.calculate_qparams()[0].shape)
            for m in prepared_model.modules()
            if isinstance(m, FakeQuantizeImplBase)
            and m.quantization_target == CompressionTargetTensor.WEIGHT
            and not m.is_disabled()
        }
        assert weight_scale_shapes == {expected_weight_scale_shape}, (
            f"Expected weight scale shape {expected_weight_scale_shape}, got {weight_scale_shapes}"
        )

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(ExportBackend.CoreAI, marks=pytest.mark.requires_coreai),
            ExportBackend.CoreML,
        ],
    )
    def test_finalize_rejects_per_block_activation(self, execution_mode, backend):
        config = self._make_per_block_activation_config(execution_mode)
        quantizer = Quantizer(SimpleLinearModel(), config)

        prepared_model = quantizer.prepare((torch.randn(4, 64),))
        prepared_model(torch.randn(4, 64))

        with pytest.raises(Exception, match="does not support PerBlockGranularity on activation"):
            quantizer.finalize(prepared_model, backend=backend)


class TestInt6Uint6Quantization:
    """``torch.int6`` and ``torch.uint6`` are only supported for the Torch backend for now."""

    @pytest.mark.parametrize("dtype", [torch.int6, torch.uint6], ids=["int6", "uint6"])
    @pytest.mark.parametrize("target", ["weight", "activation"])
    def test_finalize_supports_6bit_only_for_torch_backend(self, execution_mode, dtype, target):
        if target == "weight":
            weight_dtype, act_dtype = dtype, None
        else:
            weight_dtype, act_dtype = torch.int8, dtype
        config = make_quant_config(
            weight_dtype=weight_dtype, act_dtype=act_dtype, execution_mode=execution_mode
        )
        quantizer = Quantizer(SimpleLinearModel(), config)
        example_input = torch.randn(4, 64)
        prepared_model = quantizer.prepare((example_input,))
        prepared_output = prepared_model(example_input)

        for backend in (ExportBackend.CoreAI, ExportBackend.CoreML):
            with pytest.raises(NotImplementedError, match=str(dtype)):
                quantizer.finalize(prepared_model, backend=backend)
        # No explicit model: the check falls back to the quantizer's own prepared model.
        with pytest.raises(NotImplementedError, match=str(dtype)):
            quantizer.finalize(backend=ExportBackend.CoreAI)

        finalized = quantizer.finalize(prepared_model, backend=ExportBackend.Torch)
        torch.testing.assert_close(finalized(example_input), prepared_output)


class TestIntegerE8M0Quantization:
    """int8 with e8m0 scales runs in torch at any granularity; built-in export rejects it."""

    @staticmethod
    def _int8_e8m0_spec(granularity: QuantizationGranularity) -> QuantizationSpec:
        return QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=granularity,
            scale_dtype=torch.float8_e8m0fnu,
        )

    @staticmethod
    def _e8m0_fake_quants(model: nn.Module) -> list[FakeQuantizeImplBase]:
        return [
            m
            for m in model.modules()
            if isinstance(m, FakeQuantizeImplBase)
            and m.qparams_calculator.scale_dtype == torch.float8_e8m0fnu
        ]

    @classmethod
    def _make_config(cls, execution_mode: str, target: str) -> QuantizerConfig:
        """int8 with e8m0 scales on per-block weights or on per-tensor activations."""
        is_weight = target == "weight"
        return QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={
                    "weight": cls._int8_e8m0_spec(PerBlockGranularity(axis=1, block_size=32))
                    if is_weight
                    else default_weight_quantization_spec()
                },
                op_input_spec=None
                if is_weight
                else {"*": cls._int8_e8m0_spec(PerTensorGranularity())},
                op_output_spec=None,
            )
        ).set_execution_mode(execution_mode)

    @pytest.mark.parametrize("target", ["weight", "activation"])
    def test_scales_are_powers_of_two(self, execution_mode, target):
        quantizer = Quantizer(SimpleLinearModel(), self._make_config(execution_mode, target))
        prepared_model = quantizer.prepare((torch.randn(4, 64),))
        with quantizer.calibration_mode():
            prepared_model(torch.randn(4, 64))
        prepared_model(torch.randn(4, 64))

        scales = [m.calculate_qparams()[0] for m in self._e8m0_fake_quants(prepared_model)]
        assert scales, f"No e8m0 FakeQuantize modules for target={target}"
        for scale in scales:
            assert torch.equal(scale.log2(), scale.log2().round())

    @pytest.mark.parametrize("target", ["weight", "activation"])
    @pytest.mark.parametrize(
        "backend,is_supported",
        [
            (ExportBackend.CoreAI, False),
            (ExportBackend.CoreML, False),
            (ExportBackend.Torch, True),
        ],
    )
    def test_finalize_rejects_non_torch_backends(
        self, execution_mode, target, backend, is_supported
    ):
        quantizer = Quantizer(SimpleLinearModel(), self._make_config(execution_mode, target))
        prepared_model = quantizer.prepare((torch.randn(4, 64),))
        prepared_model(torch.randn(4, 64))

        if is_supported:
            assert quantizer.finalize(prepared_model, backend=backend) is not None
        else:
            with pytest.raises(NotImplementedError, match="float8_e8m0fnu"):
                quantizer.finalize(prepared_model, backend=backend)

    def test_graph_relu_output_keeps_symmetric_scheme(self):
        """relu's asymmetric proposal yields to the symmetric scheme an e8m0 spec requires."""
        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec=None,
                op_output_spec={"*": self._int8_e8m0_spec(PerTensorGranularity())},
            )
        ).set_execution_mode("graph")
        model = nn.Sequential(nn.Linear(64, 64), nn.ReLU())

        prepared_model = Quantizer(model, config).prepare((torch.randn(4, 64),))

        e8m0_qschemes = {m.qscheme for m in self._e8m0_fake_quants(prepared_model)}
        assert e8m0_qschemes == {QuantizationScheme.SYMMETRIC}

    def test_graph_shared_observer_keeps_symmetric_scheme(self):
        """sigmoid's asymmetric proposal yields to the e8m0 scale its consumer brings in."""
        int8_spec = QuantizationSpec(
            dtype=torch.int8,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerTensorGranularity(),
        )
        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": default_weight_quantization_spec()},
                op_input_spec=None,
                op_output_spec={"*": int8_spec},
            ),
            module_name_configs={
                "2": ModuleQuantizerConfig(
                    op_state_spec={"weight": default_weight_quantization_spec()},
                    op_input_spec={"*": self._int8_e8m0_spec(PerTensorGranularity())},
                    op_output_spec=None,
                )
            },
        ).set_execution_mode("graph")
        # sigmoid's output and the second Linear's input share one observer.
        model = nn.Sequential(nn.Linear(64, 64), nn.Sigmoid(), nn.Linear(64, 64))

        prepared_model = Quantizer(model, config).prepare((torch.randn(4, 64),))

        e8m0_qschemes = {m.qscheme for m in self._e8m0_fake_quants(prepared_model)}
        assert e8m0_qschemes == {QuantizationScheme.SYMMETRIC}


class TestSharedWeightQuantization:
    class _LeafA(nn.Module):
        def __init__(self):
            super().__init__()
            self.my_weight = nn.Parameter(torch.randn(2, 2))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.my_weight)

    class _LeafB(nn.Module):
        def __init__(self):
            super().__init__()
            self.other_weight = nn.Parameter(torch.randn(2, 2))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.other_weight)

    class _SharedWeightModel(nn.Module):
        """Two leaves whose state tensors alias the same parameter.

        ``linear2.other_weight is linear1.my_weight`` after construction.
        """

        def __init__(self):
            super().__init__()
            self.linear1 = TestSharedWeightQuantization._LeafA()
            self.linear2 = TestSharedWeightQuantization._LeafB()
            self.linear2.other_weight = self.linear1.my_weight

        def forward(self, x):
            return self.linear2(self.linear1(x))

    # In the below model, the add op consumes a state tensor which is referenced by multiple local
    # names: "my_weight" through leaf_a and "other_weight" through leaf_b.
    class _AddModelSharedStateInput(torch.nn.Module):
        """Model with add op consuming a state tensor which is referenced by multiple local
        names: "my_weight" through leaf_a and "other_weight" through leaf_b.
        """

        def __init__(self):
            super().__init__()
            self.leaf_a = TestSharedWeightQuantization._LeafA()
            self.leaf_b = TestSharedWeightQuantization._LeafB()
            self.leaf_b.other_weight = self.leaf_a.my_weight

        def forward(self, inp):
            x = self.leaf_a.my_weight + inp
            return x

    @staticmethod
    def _w4_spec() -> QuantizationSpec:
        return QuantizationSpec(dtype=torch.int4)

    @pytest.mark.parametrize(
        "config, expected_dtype",
        [
            (
                QuantizerConfig(
                    global_config=None,
                    module_type_configs={
                        _LeafA: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                ),
                torch.int4,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_type_configs={
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"other_weight": _w4_spec()},
                        ),
                        _LeafA: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                ),
                default_weight_quantization_spec().dtype,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_name_configs={
                        "linear1": ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                    module_type_configs={
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                ),
                default_weight_quantization_spec().dtype,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_name_configs={
                        "linear2": ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                    module_type_configs={
                        _LeafA: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                ),
                torch.int4,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_name_configs={
                        "linear1": ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                    module_type_configs={
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                ),
                torch.int4,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_type_configs={
                        _LeafA: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                ),
                torch.int4,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_type_configs={
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"other_weight": _w4_spec()},
                        ),
                        _LeafA: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                ),
                default_weight_quantization_spec().dtype,
            ),
            (
                QuantizerConfig(
                    global_config=None,
                    module_name_configs={
                        "linear1": ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"my_weight": default_weight_quantization_spec()},
                        ),
                    },
                    module_type_configs={
                        _LeafB: ModuleQuantizerConfig(
                            op_input_spec=None,
                            op_output_spec=None,
                            op_state_spec=None,
                            module_state_spec={"other_weight": _w4_spec()},
                        ),
                    },
                ),
                default_weight_quantization_spec().dtype,
            ),
        ],
    )
    def test_shared_weight_quantization(self, config, expected_dtype, execution_mode):
        """
        Test shared weight quantization for different variations and orderings of configurations
        applied to the same shared weight.
        """
        model = self._SharedWeightModel()
        inp = (torch.randn(1, 2),)

        config = config.set_execution_mode(execution_mode)
        quantizer = Quantizer(model, config)
        prepared_model = quantizer.prepare(inp)

        if execution_mode == "graph":
            node_dict = {node.name: node for node in prepared_model.graph.nodes}
            leaf_a_linear_weight = getattr(
                prepared_model, node_dict["linear"].all_input_nodes[1].name
            )
            assert leaf_a_linear_weight.qparams_calculator.dtype == expected_dtype
            leaf_b_linear_weight = getattr(
                prepared_model, node_dict["linear_1"].all_input_nodes[1].name
            )
            assert leaf_a_linear_weight is leaf_b_linear_weight
        else:
            assert (
                prepared_model.linear1.parametrizations["my_weight"][0].qparams_calculator.dtype
                == expected_dtype
            )
            assert (
                prepared_model.linear1.parametrizations["my_weight"][0]
                is prepared_model.linear2.parametrizations["other_weight"][0]
            )

    @pytest.mark.parametrize(
        "config",
        [
            QuantizerConfig(
                global_config=None,
                module_name_configs={
                    "": ModuleQuantizerConfig(
                        op_input_spec=None,
                        op_output_spec=None,
                        op_state_spec={"my_weight": default_weight_quantization_spec()},
                    ),
                },
            ),
            QuantizerConfig(
                global_config=None,
                module_name_configs={
                    "": ModuleQuantizerConfig(
                        op_input_spec=None,
                        op_output_spec=None,
                        op_state_spec={"other_weight": default_weight_quantization_spec()},
                    ),
                },
            ),
        ],
    )
    @pytest.mark.parametrize("execution_mode", ["graph", "eager"])
    def test_independent_state_tensor_usage(self, config, execution_mode):
        """
        Test that modules using a state tensor can configure the tensor using a local name which is
        used by the module owning the tensor.
        """

        model = self._AddModelSharedStateInput()
        inp = (torch.randn(1, 2),)

        config = config.set_execution_mode(execution_mode)
        quantizer = Quantizer(model, config)
        prepared_model = quantizer.prepare(inp)

        quantizers = [
            module
            for module in prepared_model.modules()
            if isinstance(module, FakeQuantizeImplBase)
        ]
        assert len(quantizers) == 1

        if execution_mode == "graph":
            node_dict = {node.name: node for node in prepared_model.graph.nodes}
            assert "activation_post_process" in node_dict["add"].all_input_nodes[0].name
        else:
            assert (
                prepared_model.leaf_a.parametrizations["my_weight"][0]
                is prepared_model.leaf_b.parametrizations["other_weight"][0]
            )

    def test_op_state_spec_last_key_wins_for_aliased_state(self, execution_mode):
        """Last key in op_state_spec wins when a state tensor matches multiple alias keys."""
        model = self._SharedWeightModel()
        inp = (torch.randn(1, 2),)

        config = QuantizerConfig(
            global_config=None,
            module_name_configs={
                "": ModuleQuantizerConfig(
                    op_input_spec=None,
                    op_output_spec=None,
                    op_state_spec={
                        "my_weight": default_weight_quantization_spec(),
                        "other_weight": self._w4_spec(),
                    },
                ),
            },
        ).set_execution_mode(execution_mode)

        quantizer = Quantizer(model, config)
        prepared_model = quantizer.prepare(inp)

        if execution_mode == "graph":
            node_dict = {node.name: node for node in prepared_model.graph.nodes}
            weight = getattr(prepared_model, node_dict["linear"].all_input_nodes[1].name)
            assert weight.qparams_calculator.dtype == torch.int4
        else:
            assert (
                prepared_model.linear1.parametrizations["my_weight"][0].qparams_calculator.dtype
                == torch.int4
            )


class TestE8M0ExportDtype:
    """Verify e8m0 scales cast directly from fp32 on export without fp16 underflow."""

    @staticmethod
    def _fp8_e8m0_spec() -> QuantizationSpec:
        return QuantizationSpec(
            dtype=torch.float8_e4m3fn,
            qscheme=QuantizationScheme.SYMMETRIC,
            granularity=PerChannelGranularity(axis=0),
            scale_dtype=torch.float8_e8m0fnu,
        )

    def test_extract_export_qparams_preserves_sub_fp16_scales(self):
        fq = QuantizationComponentFactory.create_fake_quantizer(
            self._fp8_e8m0_spec(), CompressionTargetTensor.ACTIVATION
        )

        # max_abs = 2^-18 (valid fp16 subnormal) with e4m3fn target_max_pow2 = 8 -> scale = 2^-26,
        # which is representable in e8m0/fp32 but would underflow to 0.0 if cast through fp16.
        x = torch.full((4, 32), 2.0**-18, dtype=torch.float16)
        fq(x)

        scale, _, _ = extract_export_qparams(fq)
        assert scale.dtype == torch.float8_e8m0fnu
        assert torch.equal(scale.to(torch.float32), torch.full((4,), 2.0**-26))

    @pytest.mark.requires_coreai
    def test_weight_export_preserves_sub_fp16_scales(self, execution_mode):
        model = nn.Sequential(nn.Linear(32, 4, bias=False)).to(torch.float16)
        with torch.no_grad():
            model[0].weight.fill_(2.0**-18)

        config = QuantizerConfig(
            global_config=ModuleQuantizerConfig(
                op_state_spec={"weight": self._fp8_e8m0_spec()},
                op_input_spec=None,
                op_output_spec=None,
            )
        ).set_execution_mode(execution_mode)

        example_input = (torch.randn(1, 32, dtype=torch.float16),)
        quantizer = Quantizer(model, config)
        quantizer.prepare(example_input)
        finalized = quantizer.finalize(backend=ExportBackend.CoreAI)

        e8m0_scales = [
            buf for _, buf in finalized.named_buffers() if buf.dtype == torch.float8_e8m0fnu
        ]
        assert len(e8m0_scales) == 1
        scale = e8m0_scales[0]
        assert torch.equal(
            scale.to(torch.float32), torch.full_like(scale, 2.0**-26, dtype=torch.float32)
        )

        quantized_weights = [
            buf for _, buf in finalized.named_buffers() if buf.dtype == torch.float8_e4m3fn
        ]
        assert len(quantized_weights) == 1
        assert torch.isfinite(quantized_weights[0].to(torch.float32)).all()
