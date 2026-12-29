# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn.functional as F

from coreai_opt._utils.insertion.torch_function.modes import (
    RegisterEagerOptimizationMode,
    call_name_parts,
    call_tracker_key,
)
from coreai_opt._utils.insertion.torch_function.op_graph import OpGraph, OpNode, TensorSlot
from coreai_opt._utils.insertion.torch_function.types import (
    FunctionPreregistrationRecord,
    PendingOptimizerRegistration,
)
from coreai_opt.quantization.config import QuantizerConfig

from ._graph_plan import EagerPlacementPlan, PlacementFallback, plan_from_graph

logger = logging.getLogger(__name__)

_Registrations = list[PendingOptimizerRegistration]

# Composite functions that torch.export decomposes. Eager mode intercepts the calls inside them,
# so graph mode's quantizers inside them have eager call sites.
DECOMPOSED_FUNCS: tuple[Callable, ...] = (F.multi_head_attention_forward,)


@dataclass
class _RecordLayout:
    """Records the plan needs, computed before anything in the trackers is changed.

    Attributes:
        records (dict[int, FunctionPreregistrationRecord]): Record of every op graph node that
            gets registrations.
        new_lists (dict[tuple[str, str], list[FunctionPreregistrationRecord]]): Record lists to
            add, per (tracker key, function name).
        call_keys (list[str]): Tracker keys of the later calls of reused modules.
        module_level (dict[int, tuple[list, list]]): Module-level input and output registrations
            of a reused module's first call, carried over to the corresponding calls of its later
            invocations, per node.
    """

    records: dict[int, FunctionPreregistrationRecord] = field(default_factory=dict)
    new_lists: dict[tuple[str, str], list[FunctionPreregistrationRecord]] = field(
        default_factory=dict
    )
    call_keys: list[str] = field(default_factory=list)
    module_level: dict[int, tuple[_Registrations, _Registrations]] = field(default_factory=dict)


class GraphPlannedPlacement:
    """Eager activation post-pass that places activation quantizers where graph mode would.

    Plans the placement with :func:`plan_from_graph` and replaces the op-level activation
    registrations of the eager registration pass with the plan. Registrations decided by
    module-level specs are kept and win over planned quantizers of the same name. Each later call
    of a reused module gets its own records, so graph mode's per-call quantizers map one to one.
    When the model cannot be exported or graph mode's placement cannot be mapped onto the eager
    trace, it logs a warning and keeps the per-op registrations.

    Args:
        config (QuantizerConfig): The quantization config.
    """

    def __init__(self, config: QuantizerConfig) -> None:
        self._config = config

    def __call__(
        self,
        mode: RegisterEagerOptimizationMode,
        model: torch.nn.Module,
        example_inputs: tuple[Any, ...],
    ) -> None:
        graph = mode.op_graph_recorder.graph
        try:
            plan = plan_from_graph(model, example_inputs, self._config, graph)
            layout = self._layout(mode, graph, plan)
        except PlacementFallback as e:
            logger.warning(
                "Eager mode could not place activation quantizers like graph mode does and "
                "falls back to per-op placement: %s.",
                e,
            )
            return

        pending = mode.preregistration_tracker.get_all_pending_registrations()
        for key in layout.call_keys:
            mode.preregistration_tracker.initialize_module(key)
            mode.registered_optimizers_tracker.initialize_module(key)
        for (key, func_name), record_list in layout.new_lists.items():
            pending[key][func_name] = record_list
        for module_funcs in pending.values():
            for func_records in module_funcs.values():
                for record in func_records:
                    record.pending_inputs[:] = [
                        r for r in record.pending_inputs if r.is_module_level
                    ]
                    record.pending_outputs[:] = [
                        r for r in record.pending_outputs if r.is_module_level
                    ]
        for node_index, (inputs, outputs) in layout.module_level.items():
            layout.records[node_index].pending_inputs.extend(inputs)
            layout.records[node_index].pending_outputs.extend(outputs)

        planned = {index for index, _ in plan.outputs} | {index for index, _ in plan.inputs}
        for node_index in planned:
            node = graph.nodes[node_index]
            record = layout.records[node_index]
            self._merge(
                record.pending_inputs,
                self._input_registrations(mode, graph, node, plan),
                [mode.activation_optimizer_name(node, key) for key, _ in node.named_inputs or ()],
            )
            self._merge(
                record.pending_outputs,
                self._output_registrations(mode, node, plan),
                [
                    mode.activation_optimizer_name(node, "output", i)
                    for i in range(node.num_outputs)
                ],
            )

    @staticmethod
    def _merge(
        registrations: _Registrations, planned: _Registrations, name_order: list[str]
    ) -> None:
        """Add planned registrations with free names, ordered as the optimization pass applies."""
        taken = {registration.optimizer_name for registration in registrations}
        registrations.extend(r for r in planned if r.optimizer_name not in taken)
        position = {name: index for index, name in enumerate(name_order)}
        registrations.sort(key=lambda r: position.get(r.optimizer_name, len(position)))

    @staticmethod
    def _layout(
        mode: RegisterEagerOptimizationMode, graph: OpGraph, plan: EagerPlacementPlan
    ) -> _RecordLayout:
        """Work out the records the plan needs without changing the trackers.

        A call the registration pass did not record (e.g. an activation outside the eager
        registry, or any call of a reused module after its first) gets records for all calls of
        its function in its module call, so the optimization pass counts them like during
        registration.
        """
        pending = mode.preregistration_tracker.get_all_pending_registrations()
        layout = _RecordLayout()
        layout.records = {
            record.node_index: record
            for module_funcs in pending.values()
            for func_records in module_funcs.values()
            for record in func_records
            if record.node_index is not None
        }
        calls: defaultdict[tuple[str, int, str], list[OpNode]] = defaultdict(list)
        for node in graph.nodes:
            calls[(node.module_name, node.module_call_index, node.base_name)].append(node)

        def ensure_records(node: OpNode) -> None:
            key = call_tracker_key(node.module_name, node.module_call_index)
            func_calls = calls[(node.module_name, node.module_call_index, node.base_name)]
            recorded = pending.get(key, {}).get(node.base_name)
            if recorded is None:
                if (key, node.base_name) not in layout.new_lists:
                    layout.new_lists[(key, node.base_name)] = [
                        FunctionPreregistrationRecord(call.func, [], [], call.index)
                        for call in func_calls
                    ]
                    layout.records.update(
                        (record.node_index, record)
                        for record in layout.new_lists[(key, node.base_name)]
                    )
            elif node.index not in layout.records or len(recorded) != len(func_calls):
                raise PlacementFallback(
                    f"calls of '{node.base_name}' in module '{node.module_name}' were only partly "
                    "recorded for registration"
                )

        for module_name, call_count in graph.module_call_counts.items():
            if module_name not in pending:
                continue
            layout.call_keys.extend(call_tracker_key(module_name, k) for k in range(1, call_count))
            # Module-level registrations used to apply to every call of the module; give each
            # later call its own copy, sharing the optimizer.
            for func_name, func_records in pending[module_name].items():
                for position, record in enumerate(func_records):
                    inputs = [r for r in record.pending_inputs if r.is_module_level]
                    outputs = [r for r in record.pending_outputs if r.is_module_level]
                    if not inputs and not outputs:
                        continue
                    for k in range(1, call_count):
                        later = calls.get((module_name, k, func_name), [])
                        if position >= len(later):
                            continue
                        ensure_records(later[position])
                        suffixed = [
                            replace(
                                r, optimizer_name="_".join([r.optimizer_name, *call_name_parts(k)])
                            )
                            for r in inputs + outputs
                        ]
                        layout.module_level[later[position].index] = (
                            suffixed[: len(inputs)],
                            suffixed[len(inputs) :],
                        )

        for node_index in sorted({i for i, _ in plan.outputs} | {i for i, _ in plan.inputs}):
            ensure_records(graph.nodes[node_index])
        return layout

    @staticmethod
    def _input_registrations(
        mode: RegisterEagerOptimizationMode,
        graph: OpGraph,
        node: OpNode,
        plan: EagerPlacementPlan,
    ) -> _Registrations:
        registrations = []
        for key, slot in node.named_inputs or ():
            fake_quantizer = plan.inputs.get((node.index, key))
            if fake_quantizer is not None:
                registrations.append(
                    mode.build_activation_registration(
                        node, (key,), _tensor_counter(graph, slot), fake_quantizer
                    )
                )
        return registrations

    @staticmethod
    def _output_registrations(
        mode: RegisterEagerOptimizationMode, node: OpNode, plan: EagerPlacementPlan
    ) -> _Registrations:
        return [
            mode.build_activation_registration(
                node, ("output", output), node.output_counters[output], plan.outputs[key]
            )
            for output in range(node.num_outputs)
            if (key := (node.index, output)) in plan.outputs
        ]


def _tensor_counter(graph: OpGraph, slot: TensorSlot | None) -> int:
    """Return the module boundary tracker counter of the tensor in ``slot``, or -1 if unknown."""
    if slot is None or slot.node == TensorSlot.MODEL_INPUT:
        return -1
    return graph.nodes[slot.node].output_counters[slot.output]
