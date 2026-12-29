# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for insertion utilities."""

from collections import deque

import pytest
import torch
import torch.nn.functional as F

from coreai_opt._utils.insertion.torch_function.module_boundary_tracker import (
    ModuleBoundaryInfo,
    ModuleBoundaryTracker,
    TensorIdVersion,
)
from coreai_opt._utils.insertion.torch_function.op_graph import OpGraphRecorder, TensorSlot
from coreai_opt._utils.torch_utils import NamedModule


@pytest.mark.parametrize("in_place", [False, True])
def test_module_boundary_tracker(simple_conv_linear_model, simple_model_input, in_place):
    module_boundary_tracker = ModuleBoundaryTracker()

    class ReLU(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, inp):
            return torch.relu_(inp)

    if in_place:
        simple_conv_linear_model.relu = ReLU()

    relu_input_id_version = None
    relu_output_id_version = None

    def forward_pre_hook(self, inps):
        nonlocal relu_input_id_version
        module_boundary_tracker.record_module_boundary_tensors(
            (type(self).__name__, self), inps, "input"
        )
        if type(self).__name__ == "ReLU":
            relu_input_id_version = TensorIdVersion(id(inps[0]), inps[0]._version)

    def forward_hook(self, _, out):
        nonlocal relu_output_id_version
        module_boundary_tracker.record_module_boundary_tensors(
            (type(self).__name__, self), out, "output"
        )
        if type(self).__name__ == "ReLU":
            relu_output_id_version = TensorIdVersion(id(out), out._version)

    for module in simple_conv_linear_model.modules():
        module.register_forward_hook(forward_hook)
        module.register_forward_pre_hook(forward_pre_hook)

    _ = simple_conv_linear_model(simple_model_input)

    # Check that in_place operation actually took place
    if in_place:
        assert relu_input_id_version.id == relu_output_id_version.id
        assert relu_input_id_version.version == 0
        assert relu_output_id_version.version == 1
    else:
        assert relu_input_id_version.id != relu_output_id_version.id
        assert relu_input_id_version.version == 0
        assert relu_output_id_version.version == 0

    # Regardless of in_place or not, the module boundary tensors should end up being tracked
    # the same. Keys are the counters which uniquely identify the tensor
    # objects (solving GC reuse of id()) and version distinguishes in-place mutation states.
    expected_values = [
        {
            "input": deque(
                [
                    ModuleBoundaryInfo(NamedModule("Conv2d", simple_conv_linear_model.conv), 0),
                    ModuleBoundaryInfo(NamedModule("SimpleModel", simple_conv_linear_model), 0),
                ]
            ),
            "output": deque(),
        },
        {
            "input": deque(
                [ModuleBoundaryInfo(NamedModule("ReLU", simple_conv_linear_model.relu), 0)]
            ),
            "output": deque(
                [ModuleBoundaryInfo(NamedModule("Conv2d", simple_conv_linear_model.conv), 0)]
            ),
        },
        {
            "input": deque(),
            "output": deque(
                [ModuleBoundaryInfo(NamedModule("ReLU", simple_conv_linear_model.relu), 0)]
            ),
        },
        {
            "input": deque(
                [ModuleBoundaryInfo(NamedModule("Linear", simple_conv_linear_model.linear), 0)]
            ),
            "output": deque(),
        },
        {
            "input": deque(),
            "output": deque(
                [
                    ModuleBoundaryInfo(NamedModule("Linear", simple_conv_linear_model.linear), 0),
                    ModuleBoundaryInfo(NamedModule("SimpleModel", simple_conv_linear_model), 0),
                ]
            ),
        },
    ]

    for tensor_boundary in module_boundary_tracker.tensor_boundaries.values():
        assert tensor_boundary in expected_values

    assert len(module_boundary_tracker.tensor_boundaries) == len(expected_values)


def test_op_graph_recorder_tracks_invocations_inputs_and_in_place_results():
    x = torch.randn(2, 4)
    y = torch.randn(2, 4)
    recorder = OpGraphRecorder(lambda tensor: False, lambda tensor: id(tensor))
    recorder.register_model_inputs((x, y))

    def call(module_name, func, *args, **kwargs):
        inputs = recorder.resolve_inputs(func, args, kwargs)
        out, unaliased = recorder.alias_returned_inputs(func(*args, **kwargs), args, kwargs)
        return recorder.record(module_name, func, inputs, out, unaliased), out

    recorder.note_module_call("relu")
    first, a = call("relu", F.relu, x)
    second, b = call("", torch.add, a, y)
    recorder.note_module_call("relu")
    reused, _ = call("relu", F.relu, b)

    model_input = TensorSlot.MODEL_INPUT
    assert (first.module_call_index, first.func_call_index) == (0, 0)
    assert (reused.module_call_index, reused.func_call_index, reused.lineage_only) == (1, 0, True)
    assert first.named_inputs == (("input", TensorSlot(model_input, 0)),)
    assert second.named_inputs == (
        ("input", TensorSlot(first.index, 0)),
        ("other", TensorSlot(model_input, 1)),
    )

    # An in-place result is replaced by an alias, so later reads of the mutated input are not
    # attributed to the in-place call.
    in_place, alias = call("", torch.Tensor.relu_, b)
    assert alias is not b and not in_place.unaliased_in_place
    assert recorder.producer_slot(alias) == TensorSlot(in_place.index, 0)
    assert recorder.producer_slot(b) is None
