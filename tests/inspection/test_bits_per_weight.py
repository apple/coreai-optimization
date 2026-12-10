# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the bits_per_weight utility."""

import pytest
import torch
import torch.nn as nn

from coreai_opt import ExportBackend
from coreai_opt.inspection import bits_per_weight
from coreai_opt.inspection._bpw_utils import (
    _SUPPORTED_QFORMULATIONS,
    _SUPPORTED_QSCHEMES,
    _SUPPORTED_QUANT_DTYPES,
)
from coreai_opt.palettization import (
    KMeansPalettizer,
    KMeansPalettizerConfig,
    ModuleKMeansPalettizerConfig,
)
from coreai_opt.palettization.spec import (
    PalettizationSpec,
    PerGroupedChannelGranularity,
    PerTensorGranularity as PalettPerTensorGranularity,
)
from coreai_opt.pruning import MagnitudePruner
from coreai_opt.quantization import ModuleQuantizerConfig, Quantizer, QuantizerConfig
from coreai_opt.quantization.spec import (
    PerBlockGranularity,
    PerChannelGranularity,
    PerTensorGranularity,
    QuantizationScheme,
    QuantizationSpec,
)
from coreai_opt.quantization.spec.qformulation import QuantizationFormulation
from tests.models.simple import LinearBatchNormModel, SharedParamsModel, SimpleLinearModel

# SimpleLinearModel and LinearBatchNormModel are both Linear(64, 128) -> Linear(128, 64),
# so their weights are 128 x 64 and 64 x 128.
# Expected bits and num_weights are derived by
# hand from these shapes and used as the golden values for testing the utility.
_IN_FEATURES = 64
_HIDDEN_FEATURES = 128
_OUT_FEATURES = 64
_WEIGHT_ELEMS = _HIDDEN_FEATURES * _IN_FEATURES + _OUT_FEATURES * _HIDDEN_FEATURES

_BIAS_ELEMS = _HIDDEN_FEATURES + _OUT_FEATURES
# One per-channel qparam (quantization scale, or palettization per-channel scale) per
# output channel of each layer.
_OUT_CHANNELS = _HIDDEN_FEATURES + _OUT_FEATURES
_FP32_BITS = 32
_INT64_BITS = 64
_E8M0_BITS = 8

# Sanity envelope for the qparam / LUT / bias overhead a sane config adds on top of the
# nominal bit width, in bpw.
_MAX_EXPECTED_BPW_OVERHEAD_OVER_NOMINAL_BITWIDTH = 2.0

_EXAMPLE_INPUT = torch.rand(4, _IN_FEATURES)

_EXECUTION_MODES = ["eager", "graph"]


def _expected_elems(bias: bool) -> int:
    """Logical parameter elements: the dense weights, plus biases when present."""
    return _WEIGHT_ELEMS + (_BIAS_ELEMS if bias else 0)


def _expected_quant_bits(
    n_bits: int,
    num_qparam_blocks: int,
    qscheme: str,
    bias: bool,
    qformulation: str = "zp",
    scale_dtype_bits: int = _FP32_BITS,
) -> int:
    """Hand-derived cost of the weight-quantized model, in bits.

    Payload is ``n_bits`` per weight. Overhead is one scale per qparam block, the
    per-block offset, and the fp32 biases which are not quantized.

    ``scale_dtype_bits`` is the stored width of one scale.
    """
    scale_bits = num_qparam_blocks * scale_dtype_bits
    if qformulation == "minval":
        offset_bits = num_qparam_blocks * _FP32_BITS
    elif qscheme == "asymmetric":
        offset_bits = num_qparam_blocks * n_bits
    else:
        offset_bits = 0
    bias_bits = _BIAS_ELEMS * _FP32_BITS if bias else 0
    return _WEIGHT_ELEMS * n_bits + scale_bits + offset_bits + bias_bits


def _expected_palettized_bits(
    n_bits: int, num_lut_blocks: int, bias: bool, per_channel_scale: bool, cluster_dim: int = 1
) -> int:
    """Hand-derived cost of the palettized model, in bits.

    Payload is one ``n_bits`` index per ``cluster_dim``-sized group of weights. Overhead
    is one LUT of ``2**n_bits`` centroids of width ``cluster_dim`` per LUT block, one fp32
    per-channel scale per output channel when that is enabled, and the fp32 biases, which
    are not palettized.
    """
    payload_bits = (_WEIGHT_ELEMS // cluster_dim) * n_bits
    lut_bits = num_lut_blocks * (2**n_bits) * cluster_dim * _FP32_BITS
    per_channel_scale_bits = _OUT_CHANNELS * _FP32_BITS if per_channel_scale else 0
    bias_bits = _BIAS_ELEMS * _FP32_BITS if bias else 0
    return payload_bits + lut_bits + per_channel_scale_bits + bias_bits


def _assert_bpw_is_plausible(bpw: float, n_bits: int) -> None:
    """Structural sanity bounds on bpw, independent of how the cost is modelled."""
    assert n_bits <= bpw < n_bits + _MAX_EXPECTED_BPW_OVERHEAD_OVER_NOMINAL_BITWIDTH


def _prepare_quant(
    model: nn.Module,
    dtype: torch.dtype,
    qscheme: str = "symmetric",
    granularity: object | None = None,
    qformulation: str = "zp",
    scale_dtype: torch.dtype | None = None,
    execution_mode: str = "eager",
) -> nn.Module:
    """Prepare a weight-quantized model."""
    spec = QuantizationSpec(
        dtype=dtype,
        qscheme=qscheme,
        granularity=granularity or PerChannelGranularity(axis=0),
        qformulation=qformulation,
        scale_dtype=scale_dtype,
    )
    config = QuantizerConfig(
        global_config=ModuleQuantizerConfig(op_state_spec={"weight": spec}, op_input_spec=None),
        execution_mode=execution_mode,
    )
    return Quantizer(model, config).prepare(example_inputs=(_EXAMPLE_INPUT,))


def _prepare_palettized(
    model: nn.Module,
    spec: PalettizationSpec,
    enable_fast_kmeans_mode: bool = True,
    example_input: torch.Tensor = _EXAMPLE_INPUT,
) -> nn.Module:
    """Prepare a palettized model."""
    config = KMeansPalettizerConfig(
        global_config=ModuleKMeansPalettizerConfig(
            op_state_spec={"weight": spec}, enable_fast_kmeans_mode=enable_fast_kmeans_mode
        )
    )
    return KMeansPalettizer(model, config).prepare((example_input,))


def test_full_precision_bits_per_weight():
    assert bits_per_weight(SimpleLinearModel()).bpw == 32.0
    assert bits_per_weight(SimpleLinearModel().half()).bpw == 16.0
    assert bits_per_weight(SimpleLinearModel().bfloat16()).bpw == 16.0


@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("qscheme", ["symmetric", "asymmetric"])
@pytest.mark.parametrize(
    ("granularity", "num_qparam_blocks", "qformulation"),
    [
        pytest.param(PerTensorGranularity(axis=None), 2, "zp", id="per_tensor_zp"),
        pytest.param(PerTensorGranularity(axis=None), 2, "minval", id="per_tensor_minval"),
        pytest.param(PerChannelGranularity(axis=0), _OUT_CHANNELS, "zp", id="per_channel_zp"),
        pytest.param(
            PerChannelGranularity(axis=0), _OUT_CHANNELS, "minval", id="per_channel_minval"
        ),
        # One qparam block per 32 weights along the input-feature axis of each layer.
        pytest.param(
            PerBlockGranularity(axis=1, block_size=32),
            _HIDDEN_FEATURES * (_IN_FEATURES // 32) + _OUT_FEATURES * (_HIDDEN_FEATURES // 32),
            "zp",
            id="per_block_zp",
        ),
    ],
)
# Graph mode shares the cost model with eager but prepares far slower, so it covers a
# subset of dtypes.
@pytest.mark.parametrize(
    ("dtype", "n_bits", "execution_mode"),
    [
        pytest.param(dtype, n_bits, mode, id=f"{dtype_id}_{mode}")
        for dtype, n_bits, dtype_id in [
            (torch.int8, 8, "int8"),
            (torch.int6, 6, "int6"),
            (torch.int4, 4, "int4"),
            (torch.int2, 2, "int2"),
            (torch.uint8, 8, "uint8"),
            (torch.uint6, 6, "uint6"),
            (torch.uint4, 4, "uint4"),
            (torch.uint2, 2, "uint2"),
        ]
        for mode in _EXECUTION_MODES
        if mode == "eager" or dtype in (torch.int8, torch.int4)
    ],
)
def test_quant_matches_analytical(
    dtype: torch.dtype,
    n_bits: int,
    execution_mode: str,
    granularity: object,
    num_qparam_blocks: int,
    qformulation: str,
    qscheme: str,
    bias: bool,
):
    prepared = _prepare_quant(
        SimpleLinearModel(bias=bias),
        dtype,
        qscheme,
        granularity,
        qformulation,
        execution_mode=execution_mode,
    )
    result = bits_per_weight(prepared)

    expected_bits = _expected_quant_bits(n_bits, num_qparam_blocks, qscheme, bias, qformulation)
    expected_elems = _expected_elems(bias)
    assert result.total_bits == expected_bits
    # The inserted scale / zero-point buffers must not inflate the denominator: only the
    # original dense parameters are counted.
    assert result.total_weights == expected_elems
    assert result.bpw == expected_bits / expected_elems
    _assert_bpw_is_plausible(result.bpw, n_bits)


@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("per_channel_scale", [False, True], ids=["no_pcs", "pcs"])
@pytest.mark.parametrize(
    ("n_bits", "granularity", "num_lut_blocks"),
    [
        pytest.param(n_bits, granularity, num_lut_blocks, id=f"n{n_bits}_{granularity_id}")
        for n_bits in (1, 2, 4)
        for granularity, num_lut_blocks, granularity_id in (
            (PalettPerTensorGranularity(axis=None), 2, "per_tensor"),
            (
                PerGroupedChannelGranularity(axis=0, group_size=8),
                _HIDDEN_FEATURES // 8 + _OUT_FEATURES // 8,
                "group8",
            ),
            (
                PerGroupedChannelGranularity(axis=0, group_size=32),
                _HIDDEN_FEATURES // 32 + _OUT_FEATURES // 32,
                "group32",
            ),
        )
    ]
    # n_bits=8 only at per-tensor granularity. Its grouped variants carry more LUT than
    # payload, so they break the sanity envelope and live in
    # test_overhead_heavy_configs_exceed_bitwidth instead.
    + [pytest.param(8, PalettPerTensorGranularity(axis=None), 2, id="n8_per_tensor")],
)
def test_palettized_matches_analytical(
    n_bits: int,
    granularity: object,
    num_lut_blocks: int,
    per_channel_scale: bool,
    bias: bool,
):
    prepared = _prepare_palettized(
        SimpleLinearModel(bias=bias),
        PalettizationSpec(
            n_bits=n_bits,
            granularity=granularity,
            enable_per_channel_scale=per_channel_scale,
        ),
    )
    result = bits_per_weight(prepared)

    expected_bits = _expected_palettized_bits(n_bits, num_lut_blocks, bias, per_channel_scale)
    expected_elems = _expected_elems(bias)
    assert result.total_bits == expected_bits
    # The inserted LUT buffers must not inflate the denominator.
    assert result.total_weights == expected_elems
    assert result.bpw == expected_bits / expected_elems
    _assert_bpw_is_plausible(result.bpw, n_bits)


@pytest.mark.parametrize("cluster_dim", [2, 4], ids=["cluster_dim2", "cluster_dim4"])
def test_vector_palettized_matches_analytical(cluster_dim: int):
    """Vector palettization (``cluster_dim > 1``): one index per group, wider LUT."""
    n_bits = 4
    num_lut_blocks = 2
    prepared = _prepare_palettized(
        SimpleLinearModel(bias=False),
        PalettizationSpec(
            n_bits=n_bits,
            granularity=PalettPerTensorGranularity(axis=None),
            cluster_dim=cluster_dim,
        ),
        enable_fast_kmeans_mode=False,
    )
    result = bits_per_weight(prepared)

    expected_bits = _expected_palettized_bits(
        n_bits, num_lut_blocks, bias=False, per_channel_scale=False, cluster_dim=cluster_dim
    )
    assert result.total_bits == expected_bits
    assert result.total_weights == _expected_elems(bias=False)
    assert result.bpw == expected_bits / _expected_elems(bias=False)


@pytest.mark.parametrize(
    ("weight_dtype", "scale_bits"),
    [(torch.float32, 32), (torch.float16, 16), (torch.bfloat16, 16)],
    ids=["fp32", "fp16", "bf16"],
)
def test_quantized_lut_scale_follows_weight_dtype(weight_dtype: torch.dtype, scale_bits: int):
    """One LUT scale per LUT block, stored at the weight dtype like the export does."""
    n_bits = 4
    num_lut_blocks = 2
    prepared = _prepare_palettized(
        SimpleLinearModel(bias=False).to(weight_dtype),
        PalettizationSpec(
            n_bits=n_bits,
            granularity=PalettPerTensorGranularity(axis=None),
            lut_qspec=QuantizationSpec(dtype=torch.int8, qscheme="symmetric"),
        ),
        enable_fast_kmeans_mode=False,
        example_input=_EXAMPLE_INPUT.to(weight_dtype),
    )

    payload_bits = _WEIGHT_ELEMS * n_bits
    lut_bits = num_lut_blocks * (2**n_bits) * 8
    assert bits_per_weight(prepared).total_bits == (
        payload_bits + lut_bits + num_lut_blocks * scale_bits
    )


@pytest.mark.parametrize(
    ("compression", "dtype", "n_bits", "granularity", "num_blocks"),
    [
        # One fp32 scale and zero-point per 8 weights: 4.25 bpw of qparams over a 2 bpw
        # payload.
        pytest.param(
            "quantization",
            torch.int2,
            2,
            PerBlockGranularity(axis=1, block_size=8),
            _HIDDEN_FEATURES * (_IN_FEATURES // 8) + _OUT_FEATURES * (_HIDDEN_FEATURES // 8),
            id="quant_int2_block8",
        ),
        # One 2**8-entry fp32 LUT per 8 output channels: 12 bpw of LUT over an 8 bpw
        # payload. Palettization takes n_bits directly, so it needs no dtype.
        pytest.param(
            "palettization",
            None,
            8,
            PerGroupedChannelGranularity(axis=0, group_size=8),
            _HIDDEN_FEATURES // 8 + _OUT_FEATURES // 8,
            id="palett_n8_group8",
        ),
    ],
)
def test_overhead_heavy_configs_exceed_bitwidth(
    compression: str,
    dtype: torch.dtype | None,
    n_bits: int,
    granularity: object,
    num_blocks: int,
):
    """Configs whose qparam or LUT overhead outweighs the payload it serves.

    So the bpw will exceed n_bits by a non-trivial amount. These are in-efficient
    compression configs which the utility should be agnostic to. And their bpw values
    will not be close to n_bits, so they will not adhere to the
    ``_assert_bpw_is_plausible`` check that the above tests perform.
    """
    model = SimpleLinearModel(bias=False)
    if compression == "quantization":
        prepared = _prepare_quant(model, dtype, "asymmetric", granularity)
        expected_bits = _expected_quant_bits(n_bits, num_blocks, "asymmetric", bias=False)
    else:
        prepared = _prepare_palettized(
            model, PalettizationSpec(n_bits=n_bits, granularity=granularity)
        )
        expected_bits = _expected_palettized_bits(
            n_bits, num_blocks, bias=False, per_channel_scale=False
        )
    result = bits_per_weight(prepared)

    assert result.total_bits == expected_bits
    assert result.total_weights == _expected_elems(bias=False)
    assert n_bits + _MAX_EXPECTED_BPW_OVERHEAD_OVER_NOMINAL_BITWIDTH < result.bpw < _FP32_BITS


def test_persistent_buffers_counted():
    """BatchNorm running stats ship in ``state_dict()``, so they are amortized in."""
    result = bits_per_weight(LinearBatchNormModel())

    # Params: the two fp32 weights (the model is bias-free), plus BatchNorm's fp32
    # weight and bias.
    param_elems = _WEIGHT_ELEMS + 2 * _HIDDEN_FEATURES
    # Buffers: fp32 running_mean and running_var, one of each per hidden feature, plus
    # a scalar int64 num_batches_tracked.
    buffer_elems = 2 * _HIDDEN_FEATURES + 1

    assert result.total_weights == param_elems + buffer_elems
    assert result.total_bits == (
        param_elems * _FP32_BITS + 2 * _HIDDEN_FEATURES * _FP32_BITS + _INT64_BITS
    )


def test_multi_original_parametrization_is_unsupported():
    """``weight_norm`` stores original0 / original1 rather than a single original.

    There is no one dense tensor to attribute a storage cost to, so this must raise
    rather than fail with ``AttributeError``.
    """
    model = nn.utils.parametrizations.weight_norm(nn.Linear(_IN_FEATURES, _HIDDEN_FEATURES))

    with pytest.raises(NotImplementedError, match="multiple original tensors"):
        bits_per_weight(model)


def test_pruned_weight_is_unsupported():
    """A pruned weight raises rather than being priced as a dense tensor."""
    model = SimpleLinearModel(bias=False)
    prepared = MagnitudePruner(model).prepare((_EXAMPLE_INPUT,))

    with pytest.raises(NotImplementedError, match="pruned"):
        bits_per_weight(prepared)


def test_non_persistent_buffer_counted():
    """Buffers count regardless of ``persistent=``: every tensor the model carries."""

    class _ModuleWithScratch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l = nn.Linear(8, 8, bias=False)
            self.register_buffer("scratch", torch.zeros(1000), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l(x) + self.scratch[: x.shape[-1]]

    result = bits_per_weight(_ModuleWithScratch())
    assert result.total_weights == 8 * 8 + 1000
    assert result.total_bits == (8 * 8 + 1000) * 32


_PER_BLOCK_32 = PerBlockGranularity(axis=1, block_size=32)
# One qparam block per 32 weights along the input-feature axis of each layer.
_PER_BLOCK_32_BLOCKS = _HIDDEN_FEATURES * (_IN_FEATURES // 32) + _OUT_FEATURES * (
    _HIDDEN_FEATURES // 32
)


@pytest.mark.parametrize("execution_mode", _EXECUTION_MODES)
@pytest.mark.parametrize(
    ("dtype", "n_bits", "granularity", "num_qparam_blocks"),
    [
        pytest.param(torch.float8_e4m3fn, 8, None, _OUT_CHANNELS, id="fp8_e4m3_per_channel"),
        pytest.param(torch.float8_e5m2, 8, None, _OUT_CHANNELS, id="fp8_e5m2_per_channel"),
        pytest.param(
            torch.float8_e4m3fn, 8, _PER_BLOCK_32, _PER_BLOCK_32_BLOCKS, id="fp8_e4m3_per_block"
        ),
    ],
)
def test_float_quant_matches_analytical(
    dtype: torch.dtype,
    n_bits: int,
    granularity: object | None,
    num_qparam_blocks: int,
    execution_mode: str,
):
    """Floating-point weight quantization against hand-derived goldens.

    These cells carry an fp32 scale, so they exercise the fp8 payload and dtype
    dispatch. The e8m0 scale width is covered by test_e8m0_scale_width.
    """
    prepared = _prepare_quant(
        SimpleLinearModel(bias=False),
        dtype,
        granularity=granularity,
        execution_mode=execution_mode,
    )
    result = bits_per_weight(prepared)

    expected_bits = _expected_quant_bits(n_bits, num_qparam_blocks, "symmetric", bias=False)
    expected_elems = _expected_elems(bias=False)
    assert result.total_bits == expected_bits
    assert result.total_weights == expected_elems
    assert result.bpw == expected_bits / expected_elems
    _assert_bpw_is_plausible(result.bpw, n_bits)


@pytest.mark.parametrize("execution_mode", _EXECUTION_MODES)
def test_e8m0_scale_width(execution_mode: str):
    """An e8m0-scaled fp8 config charges one 8-bit scale per block, no splat discount.

    e8m0 scales are stored one byte per block regardless of whether the scale values
    happen to be uniform across blocks: the cost model counts ``num_blocks`` scales
    unconditionally. This pins that width (8 bits) against the golden helper.
    """
    prepared = _prepare_quant(
        SimpleLinearModel(bias=False),
        torch.float8_e4m3fn,
        granularity=_PER_BLOCK_32,
        scale_dtype=torch.float8_e8m0fnu,
        execution_mode=execution_mode,
    )
    result = bits_per_weight(prepared)

    expected_bits = _expected_quant_bits(
        8, _PER_BLOCK_32_BLOCKS, "symmetric", bias=False, scale_dtype_bits=_E8M0_BITS
    )
    expected_elems = _expected_elems(bias=False)
    assert result.total_bits == expected_bits
    assert result.total_weights == expected_elems
    assert result.bpw == expected_bits / expected_elems
    _assert_bpw_is_plausible(result.bpw, 8)


def test_supported_quantization_settings_cover_the_library():
    """Every dtype, scheme, and formulation the library defines must have a known storage cost."""
    assert _SUPPORTED_QUANT_DTYPES == frozenset(QuantizationSpec.SUPPORTED_DTYPES)
    assert _SUPPORTED_QSCHEMES == frozenset(QuantizationScheme)
    assert _SUPPORTED_QFORMULATIONS == frozenset(QuantizationFormulation)


@pytest.mark.parametrize("execution_mode", _EXECUTION_MODES)
def test_per_module_attributes_cost_to_the_owning_module(execution_mode: str):
    """Under mixed precision, each module's bpw lands on that module."""

    spec = QuantizationSpec(
        dtype=torch.int8, qscheme="symmetric", granularity=PerChannelGranularity(axis=0)
    )
    config = QuantizerConfig(
        global_config=ModuleQuantizerConfig(op_state_spec={"weight": spec}, op_input_spec=None),
        # l2 stays fp32 while l1 is int8
        module_name_configs={"l2": None},
        execution_mode=execution_mode,
    )
    prepared = Quantizer(SimpleLinearModel(bias=False), config).prepare(
        example_inputs=(_EXAMPLE_INPUT,)
    )
    prepared(_EXAMPLE_INPUT)
    result = bits_per_weight(prepared)

    # l1 carries 8 bits per weight plus one fp32 scale per output channel.
    l1_elems = _HIDDEN_FEATURES * _IN_FEATURES
    expected_l1_bits = l1_elems * 8 + _HIDDEN_FEATURES * _FP32_BITS
    l2_elems = _OUT_FEATURES * _HIDDEN_FEATURES

    assert result.per_module_map == {
        "l1": pytest.approx(expected_l1_bits / l1_elems),
        "l2": _FP32_BITS,
    }

    assert result.total_bits == expected_l1_bits + l2_elems * _FP32_BITS
    assert result.bpw == result.total_bits / (l1_elems + l2_elems)

    assert result.per_module_map["l1"] < result.bpw < result.per_module_map["l2"]


def test_per_module_counts_a_tied_weight_once():
    """A weight shared by several modules is charged only to the first one."""
    per_module_map = bits_per_weight(SharedParamsModel()).per_module_map

    assert per_module_map["shared_linear"] == _FP32_BITS
    assert "layer1" not in per_module_map
    assert "layer2" not in per_module_map
    # Modules that own tensors of their own are unaffected.
    assert per_module_map["input_layer"] == _FP32_BITS
    assert per_module_map["output"] == _FP32_BITS


def test_graph_conv_bn_weight_is_charged_as_quantized():
    """A Conv+BN weight reaches its fake-quantizer through a BatchNorm scale.

    Graph mode only: graph prepare fuses Conv+BN (in PTQ too), so the conv weight
    feeds an ``aten.mul`` before its fake-quantizer and must be traced back through it.
    Eager mode parametrizes the conv weight directly, with no node in between.
    """

    class _ConvBN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(8, 16, 3, bias=False)
            self.bn = nn.BatchNorm2d(16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x))

    spec = QuantizationSpec(
        dtype=torch.int8, qscheme="symmetric", granularity=PerChannelGranularity(axis=0)
    )
    config = QuantizerConfig(
        global_config=ModuleQuantizerConfig(op_state_spec={"weight": spec}, op_input_spec=None),
        execution_mode="graph",
    )
    prepared = Quantizer(_ConvBN().eval(), config).prepare((torch.rand(1, 8, 8, 8),))
    result = bits_per_weight(prepared)

    conv_elems = 16 * 8 * 3 * 3
    assert result.per_module_map["conv"] == (conv_elems * 8 + 16 * _FP32_BITS) / conv_elems


def _graph_finalized_model() -> nn.Module:
    config = QuantizerConfig(
        global_config=ModuleQuantizerConfig(
            op_state_spec={"weight": QuantizationSpec(dtype=torch.int8)}, op_input_spec=None
        ),
        execution_mode="graph",
    )
    quantizer = Quantizer(SimpleLinearModel(), config)
    quantizer.prepare((_EXAMPLE_INPUT,))
    return quantizer.finalize(backend=ExportBackend.Torch)


@pytest.mark.parametrize(
    "make_model",
    [
        pytest.param(
            lambda: torch.export.export(SimpleLinearModel(), (_EXAMPLE_INPUT,)).module(),
            id="dense_export",
        ),
        pytest.param(_graph_finalized_model, id="finalized"),
    ],
)
def test_unprepared_graph_model_is_unsupported(make_model):
    """A graph model without the prepared marker may be finalized, so it is rejected."""
    with pytest.raises(NotImplementedError, match="prepare"):
        bits_per_weight(make_model())


@pytest.mark.parametrize("execution_mode", _EXECUTION_MODES)
def test_unused_layer_is_counted_only_in_eager_mode(execution_mode: str):
    """An unused layer counts at full precision in eager mode and not at all in graph mode.

    bits_per_weight counts what the prepared model carries. Neither mode quantizes a
    layer that ``forward`` never calls, but only graph mode prepare removes it.
    """

    class _WithUnusedLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.used = nn.Linear(_IN_FEATURES, _IN_FEATURES, bias=False)
            self.unused = nn.Linear(_IN_FEATURES, _IN_FEATURES, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.used(x)

    prepared = _prepare_quant(_WithUnusedLayer(), torch.int8, execution_mode=execution_mode)
    result = bits_per_weight(prepared)

    layer_elems = _IN_FEATURES * _IN_FEATURES
    used_bits = layer_elems * 8 + _IN_FEATURES * _FP32_BITS
    if execution_mode == "eager":
        assert result.per_module_map["unused"] == _FP32_BITS
        assert result.total_weights == 2 * layer_elems
        assert result.total_bits == used_bits + layer_elems * _FP32_BITS
    else:
        assert "unused" not in result.per_module_map
        assert result.total_weights == layer_elems
        assert result.total_bits == used_bits
