# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import copy
import logging
import operator
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import torch
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

from coreai_opt._utils.fx_utils import normalize_module_fqn
from coreai_opt._utils.insertion.torch_function.op_graph import OpGraph, OpNode, TensorSlot
from coreai_opt._utils.insertion.torch_function.utils import get_func_name
from coreai_opt._utils.torch_utils import export_model
from coreai_opt.config.compression_config import _build_module_alias_map
from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization._graph._utils import force_per_tensor_for_channel_altering_ops
from coreai_opt.quantization._graph.quantizer import insert_fake_quantizers
from coreai_opt.quantization.config import QuantizerConfig
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase

from .supported_ops_registry import EagerQuantizerSupportedOpsRegistry

logger = logging.getLogger(__name__)

# (module_name, module_call_index, function base name, occurrence within that module call)
CallSiteKey: TypeAlias = tuple[str, int, str, int]


class PlacementFallback(Exception):
    """Raised when graph mode's placement cannot be carried over to the eager trace."""


@dataclass
class EagerPlacementPlan:
    """Activation fake quantizers to register in eager mode.

    Attributes:
        outputs (dict[tuple[int, int], FakeQuantizeImplBase]): Quantizer per (op graph node
            index, output index).
        inputs (dict[tuple[int, int | str], FakeQuantizeImplBase]): Quantizer per (op graph node
            index, input naming key).
    """

    outputs: dict[tuple[int, int], FakeQuantizeImplBase] = field(default_factory=dict)
    inputs: dict[tuple[int, int | str], FakeQuantizeImplBase] = field(default_factory=dict)


@dataclass(frozen=True)
class _FakeQuantizeEdge:
    """Activation fake quantizers graph mode applies between a producer and a consumer node."""

    producer: torch.fx.Node
    consumer: torch.fx.Node
    fake_quantizers: tuple[FakeQuantizeImplBase, ...]


def plan_from_graph(
    model: torch.nn.Module,
    example_inputs: tuple[Any, ...],
    config: QuantizerConfig,
    op_graph: OpGraph,
) -> EagerPlacementPlan:
    """Plan eager activation quantizers by carrying graph mode's placement over to the eager trace.

    Exports ``model``, annotates it with the graph-mode patterns (matching ``op_name_config`` and
    ``op_type_config`` keys against eager op names), inserts fake quantizers, and maps every
    activation fake-quantize edge of the prepared graph onto the calls recorded in ``op_graph``.
    Quantizers shared across channel-altering ops are made per-tensor first, as in graph mode.
    Each graph quantizer becomes one uncalibrated copy, shared by all the sites it maps to (graph
    mode shares quantizers across value-preserving ops and consumers). Module-level specs
    are left out of the graph pass; eager mode applies them on top of the plan.

    Args:
        model (torch.nn.Module): The model being prepared in eager mode.
        example_inputs (tuple[Any, ...]): The inputs of the eager registration pass.
        config (QuantizerConfig): The quantization config.
        op_graph (OpGraph): The calls recorded during the eager registration pass.

    Returns:
        EagerPlacementPlan: The activation quantizers to register.

    Raises:
        PlacementFallback: If the model cannot be exported or graph mode's placement cannot be
            mapped onto the eager trace.
    """
    try:
        exported = export_model(model, example_inputs, None, True)
    except RuntimeError as e:
        raise PlacementFallback(f"torch.export failed ({str(e).splitlines()[0]})") from e

    call_sites = _GraphCallSites(
        model, {node.composite for node in op_graph.nodes if node.composite is not None}
    )
    eager_calls = _eager_calls_by_key(op_graph)

    def op_identity(node: torch.fx.Node) -> tuple[str, str | None] | None:
        key = call_sites.key(node)
        eager_node = None if key is None else eager_calls.get(key)
        if eager_node is None:
            return None
        return _eager_op_name(eager_node), _eager_op_type(eager_node)

    prepared = insert_fake_quantizers(
        exported, model, config, op_identity, module_level_specs=False
    )
    # As graph mode does after inserting fake quantizers.
    force_per_tensor_for_channel_altering_ops(prepared)
    edges = _collect_fake_quantize_edges(prepared)
    return _Translator(call_sites, eager_calls, op_graph).translate(edges)


def _eager_calls_by_key(op_graph: OpGraph) -> dict[CallSiteKey, OpNode]:
    """Key the recorded calls that return tensors like :class:`_GraphCallSites` keys calls."""
    calls = {}
    occurrences: Counter[tuple[str, int, str]] = Counter()
    for node in op_graph.nodes:
        if node.num_outputs:
            group = (
                node.module_name,
                node.module_call_index,
                _call_group_name(_export_func_name(node), node.composite),
            )
            calls[(*group, occurrences[group])] = node
            occurrences[group] += 1
    return calls


def _export_func_name(node: OpNode) -> str:
    """Name a recorded call like export's ``torch_fn`` metadata names it, from ``__name__``.

    Eager op names use ``torch.overrides.resolve_name`` instead, which differs for builtins whose
    public path differs from their ``__name__`` (``torch.linalg.vector_norm`` is
    ``linalg_vector_norm``).
    """
    return getattr(node.func, "__name__", node.base_name).rsplit(".", 1)[-1]


def _call_group_name(base_name: str, composite: str | None) -> str:
    """Name a call made by the body of a decomposed composite function after both functions."""
    return base_name if composite is None else f"{composite}/{base_name}"


def _eager_op_name(node: OpNode) -> str:
    local_name = get_func_name(node.func, node.func_call_index)
    return f"{node.module_name}.{local_name}" if node.module_name else local_name


def _eager_op_type(node: OpNode) -> str:
    return EagerQuantizerSupportedOpsRegistry.get_func_type(node.func) or node.base_name


def _describe(node: OpNode) -> str:
    call_idx = f" (call {node.module_call_index})" if node.module_call_index else ""
    return f"'{_eager_op_name(node)}'{call_idx}"


def _metadata_signature(node: torch.fx.Node) -> tuple[Any, ...]:
    stack = node.meta.get("nn_module_stack") or {}
    return (tuple(node.meta.get("torch_fn") or ()), next(reversed(stack), None))


def _returns_tensor(node: torch.fx.Node) -> bool:
    value = node.meta.get("val")
    if isinstance(value, (tuple, list)):
        return any(isinstance(item, torch.Tensor) for item in value)
    return isinstance(value, torch.Tensor)


class _GraphCallSites:
    """Identifies the torch-level call behind each node of an exported graph.

    Nodes recorded for one torch-level call share a ``torch_fn`` tuple and consume each other
    (e.g. a multi-output call and its getitem nodes); calls of different functions can share a
    tuple (e.g. the ``T`` and ``mT`` properties). A call is keyed by its innermost module
    (canonical name), the module invocation (position of the call's ``nn_module_stack`` key among
    the keys of the module's calls, so calls through aliases count too), its function base name
    and its occurrence among calls with the same module, invocation and base name. Calls
    returning no tensor (e.g. metadata asserts) are not keyed.

    Export records the ``torch_fn`` of a composite function for all nodes of its body. For the
    ``composites`` eager mode decomposes, every node is keyed as its own call named after the
    composite and the aten op (e.g. ``multi_head_attention_forward/linear``), as eager mode names
    the calls of the composite's body.

    Keys are computed from the graph of the first node looked up (during annotation). Nodes that
    graph-mode rewrites create afterwards, such as QAT Conv-BN fusion, carry over the original
    node's metadata and are keyed through it when that metadata identifies a single call.
    """

    def __init__(self, model: torch.nn.Module, composites: Collection[str] = ()) -> None:
        self._composites = frozenset(composites)
        canonical_to_aliases, _ = _build_module_alias_map(model)
        self._alias_to_canonical = {
            alias: canonical
            for canonical, aliases in canonical_to_aliases.items()
            for alias in aliases
        }
        self._keys: dict[torch.fx.Node, CallSiteKey] | None = None
        self._keys_by_metadata: defaultdict[tuple[Any, ...], set[CallSiteKey]] = defaultdict(set)
        self.counts: Counter[tuple[str, int, str]] = Counter()
        self._invocations: defaultdict[str, dict[str, int]] = defaultdict(dict)
        self.input_positions: dict[torch.fx.Node, int] = {}

    def key(self, node: torch.fx.Node) -> CallSiteKey | None:
        """Return the call-site key of a ``call_function`` node, or None if it has none."""
        if self._keys is None:
            self._build(node.graph)
        if node in self._keys:
            return self._keys[node]
        candidates = self._keys_by_metadata.get(_metadata_signature(node), ())
        return next(iter(candidates)) if len(candidates) == 1 else None

    def _build(self, graph: torch.fx.Graph) -> None:
        self._keys = {}
        latest_calls: dict[tuple[str, str], tuple[set[torch.fx.Node], CallSiteKey]] = {}
        for node in graph.nodes:
            if node.op == "placeholder" and isinstance(node.meta.get("val"), torch.Tensor):
                self.input_positions[node] = len(self.input_positions)
            torch_fn = node.meta.get("torch_fn")
            if node.op != "call_function" or not torch_fn:
                continue
            torch_fn = tuple(torch_fn)
            base_name = torch_fn[1].rsplit(".", 1)[-1]
            if base_name in self._composites:
                self._key_composite_node(node, base_name)
                continue
            latest = latest_calls.get(torch_fn)
            if latest is not None and any(arg in latest[0] for arg in node.all_input_nodes):
                latest[0].add(node)
                self._keys[node] = latest[1]
                self._keys_by_metadata[_metadata_signature(node)].add(latest[1])
                continue
            if not _returns_tensor(node):
                continue
            key = self._new_key(node, base_name)
            latest_calls[torch_fn] = ({node}, key)

    def _new_key(self, node: torch.fx.Node, base_name: str) -> CallSiteKey:
        module_name, invocation = self._module_and_invocation(node)
        group = (module_name, invocation, base_name)
        key = (*group, self.counts[group])
        self.counts[group] += 1
        self._keys[node] = key
        self._keys_by_metadata[_metadata_signature(node)].add(key)
        return key

    def _key_composite_node(self, node: torch.fx.Node, composite: str) -> None:
        if node.target is operator.getitem:
            if node.args[0] in self._keys:
                self._keys[node] = self._keys[node.args[0]]
            return
        if not _returns_tensor(node) or not isinstance(node.target, torch._ops.OpOverload):
            return
        self._new_key(node, _call_group_name(node.target.overloadpacket.__name__, composite))

    def _module_and_invocation(self, node: torch.fx.Node) -> tuple[str, int]:
        stack = node.meta.get("nn_module_stack") or {}
        if not stack:
            return "", 0
        stack_key, (path, _) = list(stack.items())[-1]
        name = normalize_module_fqn(path)
        name = self._alias_to_canonical.get(name, name)
        invocations = self._invocations[name]
        return name, invocations.setdefault(stack_key, len(invocations))


def _quantizes_output(node: torch.fx.Node) -> bool:
    """Whether graph mode annotated the output of ``node`` (or of the op a getitem reads)."""
    if node.target is operator.getitem:
        node = node.args[0]
    annotation = node.meta.get(Q_ANNOTATION_KEY)
    return annotation is not None and annotation.output_qspec is not None


def _activation_fake_quantizer(
    model: torch.fx.GraphModule, node: torch.fx.Node
) -> FakeQuantizeImplBase | None:
    if node.op != "call_module":
        return None
    module = model.get_submodule(node.target)
    if (
        isinstance(module, FakeQuantizeImplBase)
        and module.quantization_target == CompressionTargetTensor.ACTIVATION
    ):
        return module
    return None


def _collect_fake_quantize_edges(prepared: torch.fx.GraphModule) -> list[_FakeQuantizeEdge]:
    """Return every producer -> consumer edge carrying activation fake quantizers, in order."""
    edges = []
    for consumer in prepared.graph.nodes:
        if consumer.op not in ("call_function", "output"):
            continue
        for node in consumer.all_input_nodes:
            fake_quantizers = []
            while (fake_quantizer := _activation_fake_quantizer(prepared, node)) is not None:
                fake_quantizers.append(fake_quantizer)
                node = node.args[0]
            if fake_quantizers:
                edges.append(_FakeQuantizeEdge(node, consumer, tuple(reversed(fake_quantizers))))
    return edges


class _Translator:
    """Maps graph fake-quantize edges onto the eager trace (see :func:`plan_from_graph`)."""

    def __init__(
        self,
        call_sites: _GraphCallSites,
        eager_calls: dict[CallSiteKey, OpNode],
        op_graph: OpGraph,
    ) -> None:
        self._call_sites = call_sites
        self._eager_calls = eager_calls
        self._op_graph = op_graph
        self._eager_counts = Counter(key[:3] for key in eager_calls)
        # Single-input calls of functions graph mode never traced (e.g. no-op calls such as
        # contiguous() that export elides) pass their input through for lineage purposes.
        self._pass_through = {
            node.index
            for key, node in eager_calls.items()
            if call_sites.counts[key[:3]] == 0 and len(node.inputs) == 1
        }
        self._plan = EagerPlacementPlan()
        self._copies: dict[int, FakeQuantizeImplBase] = {}

    def _copy(self, fake_quantizer: FakeQuantizeImplBase) -> FakeQuantizeImplBase:
        """Return the eager copy of a graph quantizer, shared by all its sites."""
        if id(fake_quantizer) not in self._copies:
            self._copies[id(fake_quantizer)] = copy.deepcopy(fake_quantizer)
        return self._copies[id(fake_quantizer)]

    def translate(self, edges: list[_FakeQuantizeEdge]) -> EagerPlacementPlan:
        edges_by_producer: defaultdict[torch.fx.Node, list[_FakeQuantizeEdge]] = defaultdict(list)
        for edge in edges:
            edges_by_producer[edge.producer].append(edge)
        for producer, producer_edges in edges_by_producer.items():
            self._translate_producer(producer, producer_edges)
        return self._plan

    def _translate_producer(self, producer: torch.fx.Node, edges: list[_FakeQuantizeEdge]) -> None:
        if producer.op == "get_attr":
            logger.debug("Skipping activation quantizers on constant %s.", producer.name)
            return
        slot, host = self._resolve_producer(producer)
        external = [edge for edge in edges if not self._is_internal(edge.consumer, slot)]
        if len(external) < len(edges):
            logger.debug(
                "Skipping quantizers inside eager call %s: export decomposes it, eager mode "
                "intercepts it as one call.",
                _describe(self._op_graph.nodes[slot.node]),
            )
        if not external:
            return
        edges = external

        # A quantizer shared by every edge out of the producer goes on the producer's output when
        # graph mode annotated that output, or when a consumer cannot take an input quantizer;
        # otherwise each consumer's input gets one, as graph mode annotated those inputs.
        output_fq = edges[0].fake_quantizers[0]
        covered = (
            host is not None
            and all(edge.fake_quantizers[0] is output_fq for edge in edges)
            and (
                _quantizes_output(producer)
                or not all(self._takes_input(edge.consumer, slot) for edge in edges)
            )
        )
        if covered:
            self._plan.outputs[(host.index, slot.output)] = self._copy(output_fq)

        for edge in edges:
            remaining = edge.fake_quantizers[1:] if covered else edge.fake_quantizers
            if edge.consumer.op == "output":
                if not covered:
                    logger.debug(
                        "Leaving model output %s unquantized: model inputs returned as outputs "
                        "have no call to host a quantizer in eager mode.",
                        producer.name,
                    )
                continue
            self._translate_consumer(producer, edge.consumer, slot, covered, remaining)

    def _resolve_producer(self, producer: torch.fx.Node) -> tuple[TensorSlot, OpNode | None]:
        """Return the eager slot of a producer and the call that can host its output quantizer."""
        if producer.op == "placeholder":
            return TensorSlot(
                TensorSlot.MODEL_INPUT, self._call_sites.input_positions[producer]
            ), None
        output = 0
        if producer.target is operator.getitem:
            producer, output = producer.args
        node = self._eager_call(producer)
        if node.unaliased_in_place:
            raise PlacementFallback(
                f"the result of in-place call {_describe(node)} cannot be told apart from its input"
            )
        if output >= node.num_outputs:
            raise PlacementFallback(f"eager call {_describe(node)} has no output {output}")
        return TensorSlot(node.index, output), node

    def _is_internal(self, consumer: torch.fx.Node, slot: TensorSlot) -> bool:
        """Whether ``consumer`` belongs to the same eager call that produces ``slot``."""
        return consumer.op == "call_function" and self._eager_call(consumer).index == slot.node

    def _source(self, slot: TensorSlot | None) -> TensorSlot | None:
        """Follow ``slot`` back through pass-through calls to the slot graph mode knows."""
        while slot is not None and slot.node in self._pass_through:
            slot = self._op_graph.nodes[slot.node].inputs[0]
        return slot

    def _takes_input(self, consumer: torch.fx.Node, slot: TensorSlot) -> bool:
        """Whether the eager call of ``consumer`` can take an input quantizer for ``slot``."""
        if consumer.op != "call_function":
            return False
        node = self._eager_call(consumer)
        return any(self._source(input_slot) == slot for _, input_slot in node.named_inputs or ())

    def _translate_consumer(
        self,
        producer: torch.fx.Node,
        consumer: torch.fx.Node,
        slot: TensorSlot,
        covered: bool,
        remaining: tuple[FakeQuantizeImplBase, ...],
    ) -> None:
        node = self._eager_call(consumer)
        keys = [
            key for key, input_slot in node.named_inputs or () if self._source(input_slot) == slot
        ]
        if not keys:
            if (
                covered
                and not remaining
                and any(self._source(input_slot) == slot for input_slot in node.inputs)
            ):
                # Read through a list argument (e.g. torch.cat); the output quantizer covers it.
                return
            raise PlacementFallback(
                f"eager call {_describe(node)} does not read the result of graph node "
                f"'{producer.name}' through an argument it can quantize (e.g. an in-place result "
                "used as a statement)"
            )
        if not remaining:
            return
        if len(remaining) > 1:
            raise PlacementFallback(
                f"several quantizers on one input of eager call {_describe(node)}"
            )
        for key in keys:
            self._plan.inputs[(node.index, key)] = self._copy(remaining[0])

    def _eager_call(self, graph_node: torch.fx.Node) -> OpNode:
        key = self._call_sites.key(graph_node)
        if key is None:
            raise PlacementFallback(
                f"graph node '{graph_node.name}' cannot be matched to a single torch-level call"
            )
        group = key[:3]
        if self._call_sites.counts[group] != self._eager_counts[group]:
            raise PlacementFallback(
                f"graph mode traced {self._call_sites.counts[group]} '{group[2]}' call(s) in "
                f"module '{group[0]}' (invocation {group[1]}), eager mode traced "
                f"{self._eager_counts[group]}"
            )
        return self._eager_calls[key]
