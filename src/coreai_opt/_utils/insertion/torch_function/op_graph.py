# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import contextlib
import itertools
import weakref
from collections import defaultdict
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, TypeVar

import torch

from coreai_opt._utils.torch_utils import flatten_tensors_to_list

from .module_boundary_tracker import TensorIdVersion
from .utils import get_func_base_name, normalize_args_kwargs

_V = TypeVar("_V")


class TensorProducerMap(Generic[_V]):
    """Maps a tensor's (id, version) to a value, auto-evicting the entry when the tensor is GC'd."""

    def __init__(self) -> None:
        self._entries: dict[TensorIdVersion, _V] = {}

    def register(self, tensor: torch.Tensor, value: _V) -> None:
        """Associate ``value`` with ``tensor``; remove the entry once ``tensor`` is GC'd."""
        key = TensorIdVersion(id(tensor), tensor._version)
        self._entries[key] = value
        weakref.finalize(tensor, self._entries.pop, key, None)

    def get(self, key: TensorIdVersion) -> _V | None:
        return self._entries.get(key)


@dataclass(frozen=True)
class TensorSlot:
    """Output slot ``output`` of the recorded op at index ``node``.

    ``node == MODEL_INPUT`` marks the model's flattened input tensor at position ``output``.
    """

    MODEL_INPUT: ClassVar[int] = -1

    node: int
    output: int


@dataclass(frozen=True)
class OpNode:
    """One ``__torch_function__`` call recorded during the registration pass.

    Attributes:
        index (int): Position of the call in execution order.
        module_name (str): Name of the innermost module executing the call.
        func (Callable): The intercepted function.
        base_name (str): ``get_func_base_name(func)``.
        module_call_index (int): Which forward call of ``module_name`` ran the call; 0 is the
            first traversal, the only one whose calls carry registrations.
        func_call_index (int): Count of earlier calls with the same ``(module_name,
            module_call_index, base_name)``; for ``module_call_index == 0`` this is the op-name
            counter of the optimization pass.
        inputs (tuple[TensorSlot | None, ...]): Producer slot of every activation tensor argument,
            including tensors inside lists, in flattened args/kwargs order. None for tensors no
            recorded op produced. Registered parameters and buffers are excluded.
        named_inputs (tuple[tuple[int | str, TensorSlot | None], ...] | None): For each top-level
            activation tensor argument, the key the optimization pass names its input optimizer
            with (positional index or keyword name after argument normalization) and its producer
            slot. None if the arguments could not be normalized.
        num_outputs (int): Number of tensor outputs. 0 marks a metadata call such as ``dim``.
        output_counters (tuple[int, ...]): Module boundary tracker counter of each output.
        unaliased_in_place (bool): True when the call returned one of its input tensors and the
            result could not be replaced by an alias, so its output slot cannot be told apart
            from the mutated input.
        composite (str | None): Base name of the decomposed composite function (e.g.
            ``multi_head_attention_forward``) whose body made the call, if any.
    """

    index: int
    module_name: str
    func: Callable
    base_name: str
    module_call_index: int
    func_call_index: int
    inputs: tuple[TensorSlot | None, ...]
    named_inputs: tuple[tuple[int | str, TensorSlot | None], ...] | None
    num_outputs: int
    output_counters: tuple[int, ...]
    unaliased_in_place: bool
    composite: str | None = None

    @property
    def lineage_only(self) -> bool:
        """Whether the call ran in an already traversed module, so it carries no registrations."""
        return self.module_call_index > 0


@dataclass
class OpGraph:
    """Dataflow graph of the calls recorded during one forward pass.

    Attributes:
        nodes (list[OpNode]): Recorded calls in execution order.
        module_call_counts (dict[str, int]): Forward invocations per module name; a count above 1
            marks a reused module.
    """

    nodes: list[OpNode] = field(default_factory=list)
    module_call_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CallInputs:
    """Producer slots of a call's activation tensor arguments, resolved before the call runs."""

    slots: tuple[TensorSlot | None, ...]
    named: tuple[tuple[int | str, TensorSlot | None], ...] | None


class OpGraphRecorder:
    """Builds an :class:`OpGraph` from intercepted calls without holding tensor references.

    Args:
        is_state_tensor (Callable[[Any], bool]): Returns True for registered parameters and
            buffers, which are excluded from node inputs.
        tensor_counter (Callable[[torch.Tensor], int]): Returns the module boundary tracker
            counter of a tensor.
    """

    def __init__(
        self,
        is_state_tensor: Callable[[Any], bool],
        tensor_counter: Callable[[torch.Tensor], int],
    ) -> None:
        self.graph = OpGraph()
        self._is_state_tensor = is_state_tensor
        self._tensor_counter = tensor_counter
        self._producers: TensorProducerMap[TensorSlot] = TensorProducerMap()
        self._call_counts: defaultdict[tuple[str, int, str], int] = defaultdict(int)
        self._composites: list[str] = []

    def note_module_call(self, module_name: str) -> None:
        """Count one forward invocation of ``module_name``."""
        counts = self.graph.module_call_counts
        counts[module_name] = counts.get(module_name, 0) + 1

    @contextlib.contextmanager
    def inside_composite(self, func: Callable) -> Generator[None, None, None]:
        """Mark the calls recorded within the context as made by the body of ``func``."""
        self._composites.append(get_func_base_name(func))
        try:
            yield
        finally:
            self._composites.pop()

    def register_model_inputs(self, inputs: Any) -> None:
        """Register the model's input tensors as produced by :attr:`TensorSlot.MODEL_INPUT`."""
        for position, tensor in enumerate(flatten_tensors_to_list(inputs)):
            self._producers.register(tensor, TensorSlot(TensorSlot.MODEL_INPUT, position))

    def resolve_inputs(self, func: Callable, args: tuple, kwargs: dict) -> CallInputs:
        """Resolve the producer slots of a call's activation tensors.

        Must run before the call executes so in-place ops resolve their pre-mutation producer.
        """
        slots = tuple(
            self.producer_slot(tensor)
            for tensor in flatten_tensors_to_list((*args, *kwargs.values()))
            if not self._is_state_tensor(tensor)
        )
        if not slots:
            return CallInputs(slots, ())
        try:
            norm_args, norm_kwargs = normalize_args_kwargs(func, args, kwargs)
        except Exception:
            return CallInputs(slots, None)
        named = tuple(
            (index if keyword is None else keyword, self.producer_slot(value))
            for index, (keyword, value) in enumerate(
                itertools.chain(((None, arg) for arg in norm_args), norm_kwargs.items())
            )
            if isinstance(value, torch.Tensor) and not self._is_state_tensor(value)
        )
        return CallInputs(slots, named)

    def alias_returned_inputs(self, out: Any, args: tuple, kwargs: dict) -> tuple[Any, bool]:
        """Replace a returned input tensor (in-place ops, no-op conversions) by a fresh alias.

        Lets the op's result be told apart from later reads of the mutated input, which the
        result's optimizers do not reach. Returns the possibly replaced output and whether a
        returned input could not be aliased.
        """
        input_ids = {id(tensor) for tensor in flatten_tensors_to_list((*args, *kwargs.values()))}
        if isinstance(out, torch.Tensor):
            if id(out) not in input_ids or self._is_state_tensor(out):
                return out, False
            if out.layout != torch.strided or type(out) not in (torch.Tensor, torch.nn.Parameter):
                return out, True
            return out.view_as(out), False
        returns_input = any(id(tensor) in input_ids for tensor in flatten_tensors_to_list(out))
        return out, returns_input

    def record(
        self,
        module_name: str,
        func: Callable,
        inputs: CallInputs,
        out: Any,
        unaliased_in_place: bool,
    ) -> OpNode:
        """Append a node for a completed call and register its tensor outputs as produced by it."""
        index = len(self.graph.nodes)
        base_name = get_func_base_name(func)
        module_call_index = self.graph.module_call_counts.get(module_name, 1) - 1
        count_key = (module_name, module_call_index, base_name)
        outputs = flatten_tensors_to_list(out)
        node = OpNode(
            index=index,
            module_name=module_name,
            func=func,
            base_name=base_name,
            module_call_index=module_call_index,
            func_call_index=self._call_counts[count_key],
            inputs=inputs.slots,
            named_inputs=inputs.named,
            num_outputs=len(outputs),
            output_counters=tuple(self._tensor_counter(tensor) for tensor in outputs),
            unaliased_in_place=unaliased_in_place,
            composite=self._composites[-1] if self._composites else None,
        )
        self._call_counts[count_key] += 1
        self.graph.nodes.append(node)
        for output_idx, tensor in enumerate(outputs):
            self._producers.register(tensor, TensorSlot(index, output_idx))
        return node

    def producer_slot(self, tensor: torch.Tensor) -> TensorSlot | None:
        """Return the slot that currently produces ``tensor``, or None if nothing recorded did."""
        return self._producers.get(TensorIdVersion(id(tensor), tensor._version))
