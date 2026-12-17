# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import pytest
import torch

from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization.spec import qparams_calculator
from coreai_opt.quantization.spec._mse_fit import _ITERATIONS, OffsetMode, fit_mse_grid
from coreai_opt.quantization.spec.factory import QuantizationComponentFactory
from coreai_opt.quantization.spec.granularity import (
    PerBlockGranularity,
    PerChannelGranularity,
    PerTensorGranularity,
)
from coreai_opt.quantization.spec.qparams_calculator import (
    MSEQParamsCalculator,
)
from coreai_opt.quantization.spec.spec import QuantizationSpec

BLOCK = PerBlockGranularity(axis=1, block_size=32)
SCHEMES = ["asymmetric", "symmetric", "symmetric_with_clipping"]
FORMULATIONS = ["zp", "minval"]


def _blocks(n=512, k=32, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, k) * torch.rand(n, 1) * 3


def _spec(dtype=torch.int4, qscheme="asymmetric", qformulation="zp", calc="mse", **kwargs):
    return QuantizationSpec(
        dtype=dtype,
        qscheme=qscheme,
        qformulation=qformulation,
        granularity=kwargs.pop("granularity", BLOCK),
        qparam_calculator_cls=calc,
        **kwargs,
    )


def _calc(spec):
    return QuantizationComponentFactory.create_qparams_calculator(
        spec, CompressionTargetTensor.WEIGHT
    )


def _fake_quant_error(spec, w, scale, zero_point, minval):
    """Squared error of fake-quantizing ``w`` under the spec's formulation."""
    block = spec.granularity.block_size
    s, zp, mv = (t.repeat_interleave(block, dim=1) for t in (scale, zero_point, minval))
    qmin, qmax = spec.quant_min, spec.quant_max
    if spec.qformulation == "zp":
        q = torch.clamp(torch.round(w / s) + zp, qmin, qmax)
        deq = (q - zp) * s
    else:
        q = torch.clamp(torch.round((w - mv) / s) + qmin, qmin, qmax)
        deq = (q - qmin) * s + mv
    return ((w - deq) ** 2).sum(1)


@pytest.mark.parametrize("qscheme", SCHEMES)
@pytest.mark.parametrize("qformulation", FORMULATIONS)
@pytest.mark.parametrize("dtype", [torch.int2, torch.int4, torch.uint4, torch.int8])
def test_not_worse_than_minmax_under_actual_fake_quant(dtype, qformulation, qscheme):
    """The fitted qparams beat the default calculator under the formulation actually used."""
    spec = _spec(dtype, qscheme, qformulation)
    ref_spec = _spec(dtype, qscheme, qformulation, calc="static")
    w = _blocks()
    err = _fake_quant_error(spec, w, *_calc(spec)(w))
    ref = _fake_quant_error(ref_spec, w, *_calc(ref_spec)(w))
    assert err.sum() <= ref.sum() * (1 + 1e-4)
    assert err.sum() < ref.sum() or dtype == torch.int8


def _brute_force_error(x, num_levels, mode, offset_in_steps, half_range):
    """Direct alternating least squares over whole rows for each offset mode."""
    top = num_levels - 1
    lo, hi = x.amin(1).clamp(max=0), x.amax(1).clamp(min=0)
    if mode == OffsetMode.FIXED:
        step = x.abs().amax(1) / half_range
        offset = offset_in_steps * step
    else:
        step = (hi - lo) / top
        offset = lo
        if mode == OffsetMode.INTEGER:
            offset = torch.round(lo / step.clamp_min(1e-30)).clamp(-top, 0) * step
    best = torch.full((x.shape[0],), float("inf"))
    for _ in range(_ITERATIONS):
        j = torch.clamp(torch.round((x - offset[:, None]) / step[:, None].clamp_min(1e-30)), 0, top)
        err = ((x - (offset[:, None] + step[:, None] * j)) ** 2).sum(1)
        best = torch.minimum(best, err)
        if mode == OffsetMode.FIXED:
            v = j + offset_in_steps
            new_step = (x * v).sum(1) / (v * v).sum(1).clamp_min(1e-30)
            step = torch.where(new_step > 0, new_step, step)
            offset = offset_in_steps * step
            continue
        jm, wm = j.mean(1), x.mean(1)
        var = ((j - jm[:, None]) ** 2).sum(1)
        s = ((j - jm[:, None]) * (x - wm[:, None])).sum(1) / var.clamp_min(1e-30)
        a = wm - s * jm
        if mode == OffsetMode.FREE:
            new_lo, new_hi = a.clamp(max=0), (a + top * s).clamp(min=0)
            keep = (var > 1e-9) & (new_hi > new_lo)
            offset = torch.where(keep, new_lo, offset)
            step = torch.where(keep, (new_hi - new_lo) / top, step)
        else:
            c = torch.round(a / s.clamp_min(1e-30)).clamp(-top, 0)
            v = j + c[:, None]
            new_step = (x * v).sum(1) / (v * v).sum(1).clamp_min(1e-30)
            keep = (var > 1e-9) & (new_step > 0)
            step = torch.where(keep, new_step, step)
            offset = torch.where(keep, c * new_step, offset)
    return best


@pytest.mark.parametrize(
    "mode,offset_in_steps,levels,half",
    [
        (OffsetMode.FREE, 0.0, 16, 7.5),
        (OffsetMode.INTEGER, 0.0, 16, 7.5),
        (OffsetMode.FIXED, -8.0, 16, 7.5),
        (OffsetMode.FIXED, -7.5, 16, 7.5),
        (OffsetMode.FREE, 0.0, 4, 1.5),
    ],
)
def test_fit_matches_brute_force_als(mode, offset_in_steps, levels, half):
    x = _blocks()
    step, offset = fit_mse_grid(
        x, levels, mode, fixed_offset_in_steps=offset_in_steps, init_half_range=half
    )
    j = torch.clamp(torch.round((x - offset[:, None]) / step[:, None]), 0, levels - 1)
    err = ((x - (offset[:, None] + step[:, None] * j)) ** 2).sum(1)
    ref = _brute_force_error(x, levels, mode, offset_in_steps, half)
    # Rounding ties can send the two implementations to nearby fixed points.
    assert torch.isclose(err.sum(), ref.sum(), rtol=3e-2)


def test_fixed_mode_requires_offset_and_half_range():
    with pytest.raises(ValueError, match="FIXED"):
        fit_mse_grid(_blocks(), 16, OffsetMode.FIXED)


@pytest.mark.parametrize("qscheme", SCHEMES)
@pytest.mark.parametrize("qformulation", FORMULATIONS)
def test_degenerate_blocks_are_finite(qscheme, qformulation):
    spec = _spec(torch.int4, qscheme, qformulation)
    w = torch.cat([torch.zeros(4, 32), torch.full((4, 32), 0.3), -torch.ones(4, 32)])
    scale, zero_point, minval = _calc(spec)(w)
    assert torch.isfinite(scale).all() and (scale > 0).all()
    assert torch.isfinite(minval).all()
    assert (_fake_quant_error(spec, w, scale, zero_point, minval) < 0.1).all()


@pytest.mark.parametrize(
    "granularity,shape",
    [
        (BLOCK, (8, 128)),
        (PerBlockGranularity(axis=0, block_size=32), (64, 8)),
        (PerChannelGranularity(axis=0), (8, 64)),
        (PerChannelGranularity(axis=1), (64, 8)),
        (PerTensorGranularity(), (8, 64)),
    ],
)
def test_blocks_are_fit_independently(granularity, shape):
    spec = _spec(torch.int4, "asymmetric", "minval", granularity=granularity)
    torch.manual_seed(0)
    w = torch.randn(*shape) * (0.1 + torch.rand(*shape))
    scale, _, minval = _calc(spec)(w)
    br, bc = spec.granularity.get_block_size(w.shape, CompressionTargetTensor.WEIGHT)
    rows = (
        w.reshape(shape[0] // br, br, shape[1] // bc, bc).permute(0, 2, 1, 3).reshape(-1, br * bc)
    )
    step, offset = fit_mse_grid(rows, 16, OffsetMode.FREE)
    assert scale.shape == (shape[0] // br, shape[1] // bc)
    assert torch.allclose(scale.flatten(), step, rtol=1e-4)
    assert torch.allclose(minval.flatten(), offset, rtol=1e-4, atol=1e-6)


def test_does_not_track_gradients():
    w = torch.randn(4, 32, requires_grad=True)
    scale, _, minval = _calc(_spec())(w)
    assert not scale.requires_grad and not minval.requires_grad


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"dtype": torch.float8_e4m3fn, "qscheme": "symmetric"}, "integer dtypes"),
        ({"float_range": [-1.0, 1.0]}, "float_range"),
        (
            {"dtype": torch.int8, "qscheme": "symmetric", "scale_dtype": torch.float8_e8m0fnu},
            "scale_dtype",
        ),
    ],
)
def test_unsupported_specs_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _calc(_spec(**kwargs))


def test_activation_target_rejected():
    with pytest.raises(ValueError, match="weight"):
        QuantizationComponentFactory.create_qparams_calculator(
            _spec(), CompressionTargetTensor.ACTIVATION
        )


def _fit_error(x, levels, step, off):
    j = torch.clamp(torch.round((x - off[:, None]) / step[:, None]), 0, levels - 1)
    return ((x - (off[:, None] + step[:, None] * j)) ** 2).sum(1)


def _calc_kwargs():
    spec = _spec()
    return {
        "dtype": spec.dtype,
        "qscheme": spec.qscheme,
        "granularity": spec.granularity,
        "target_dtype": spec.target_dtype,
        "quant_min": spec.quant_min,
        "quant_max": spec.quant_max,
        "range_calculator": QuantizationComponentFactory.create_range_calculator(
            spec, CompressionTargetTensor.WEIGHT
        ),
        "float_range": spec.float_range,
        "qformulation": spec.qformulation,
    }


@pytest.fixture
def fit_calls(monkeypatch):
    calls = []
    real = qparams_calculator._fit_mse_grid

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(qparams_calculator, "_fit_mse_grid", counting)
    return calls


def test_unchanged_weights_are_not_refit(fit_calls):
    calc = _calc(_spec())
    w = _blocks()
    first = calc(w)
    second = calc(w.clone())
    assert len(fit_calls) == 1
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("through_data", [False, True])
def test_modified_weights_are_refit(fit_calls, through_data):
    calc = _calc(_spec())
    w = torch.nn.Parameter(_blocks())
    first_scale = calc(w)[0].clone()
    if through_data:
        w.data.mul_(2.0)
    else:
        with torch.no_grad():
            w.mul_(2.0)
    second_scale = calc(w)[0]
    assert len(fit_calls) == 2
    assert not torch.equal(first_scale, second_scale)


def test_swapped_blocks_are_refit(fit_calls):
    calc = _calc(_spec())
    w = _blocks()
    first_scale = calc(w)[0].clone()
    swapped = w.clone()
    swapped[0], swapped[1] = w[1].clone(), w[0].clone()
    second_scale = calc(swapped)[0]
    assert len(fit_calls) == 2
    assert torch.equal(second_scale[0], first_scale[1])
    assert torch.equal(second_scale[1], first_scale[0])


def test_swapped_single_element_blocks_are_refit(fit_calls):
    calc = _calc(_spec(granularity=PerChannelGranularity(axis=0)))
    w = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    first_minval = calc(w)[2].clone()
    swapped = w.clone()
    swapped[0], swapped[1] = w[1].clone(), w[0].clone()
    second_minval = calc(swapped)[2]
    assert len(fit_calls) == 2
    assert torch.equal(second_minval[0], first_minval[1])
    assert torch.equal(second_minval[1], first_minval[0])


def test_qformulation_is_required():
    kwargs = _calc_kwargs()
    del kwargs["qformulation"]
    with pytest.raises(TypeError, match="qformulation"):
        MSEQParamsCalculator(**kwargs)


@pytest.mark.parametrize("qformulation", FORMULATIONS)
def test_factory_passes_spec_qformulation(qformulation):
    assert _calc(_spec(qformulation=qformulation)).qformulation == qformulation
