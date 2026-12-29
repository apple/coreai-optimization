# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import copy
import logging
from typing import Any

import pytest
import torch
import torch.nn as nn

from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization import Quantizer, QuantizerConfig
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase


def random_inputs(*shapes: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(torch.randn(*shape) for shape in shapes)


def activation_fqs(model: nn.Module) -> dict[str, FakeQuantizeImplBase]:
    # A quantizer shared by several sites is registered under each of their names.
    return {
        name: module
        for name, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, FakeQuantizeImplBase)
        and module.quantization_target == CompressionTargetTensor.ACTIVATION
    }


def activation_fq_names(model: nn.Module) -> set[str]:
    return set(activation_fqs(model))


def distinct_activation_fqs(model: nn.Module) -> list[FakeQuantizeImplBase]:
    return list({id(fq): fq for fq in activation_fqs(model).values()}.values())


def coreai_opt_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name.startswith("coreai_opt")
    ]


def prepare(
    model: nn.Module,
    inputs: tuple,
    execution_mode: str = "eager",
    pattern_aware: bool = True,
    **config_kwargs,
) -> tuple[Quantizer, nn.Module]:
    quantizer = Quantizer(model, QuantizerConfig(execution_mode=execution_mode, **config_kwargs))
    return quantizer, quantizer.prepare(inputs, _pattern_aware=pattern_aware)


def prepare_and_calibrate_both_modes(
    model: nn.Module, batches: list[tuple], **config_kwargs
) -> dict[str, tuple[nn.Module, Any]]:
    """Return the calibrated prepared model and its output on a batch, per execution mode."""
    results = {}
    for execution_mode in ("eager", "graph"):
        quantizer, prepared = prepare(
            copy.deepcopy(model), batches[0], execution_mode, **config_kwargs
        )
        with quantizer.calibration_mode():
            for batch in batches:
                prepared(*batch)
        with torch.no_grad():
            results[execution_mode] = (prepared, prepared(*batches[1]))
    return results


def assert_matches_graph_mode(model: nn.Module, batches: list[tuple], **config_kwargs) -> None:
    results = prepare_and_calibrate_both_modes(model, batches, **config_kwargs)
    torch.testing.assert_close(results["eager"][1], results["graph"][1], rtol=0, atol=1e-6)
