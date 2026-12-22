# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""PyTorch 2.0 Export (PT2E) quantization implementation.

This module provides quantization functionality using PyTorch 2.0's export and
quantization APIs, supporting both post-training quantization (PTQ) and
quantization-aware training (QAT) workflows.
"""

from __future__ import annotations

import copy
import itertools
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from enum import Enum, auto
from os import PathLike
from typing import Any, NamedTuple, TypeAlias

import torch
import torchao
from torch.fx.graph_module import _USER_PRESERVED_ATTRIBUTES_KEY
from torchao.quantization.pt2e import (
    allow_exported_model_train_eval,
    disable_fake_quant,
    disable_observer,
    enable_fake_quant,
    enable_observer,
)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
from torchao.quantization.pt2e.quantizer import (
    QuantizationAnnotation,
    Quantizer as TorchPT2EQuantizer,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY

from coreai_opt._utils.config_utils import ALL_TENSORS, ConfigLevel
from coreai_opt._utils.fx_utils import get_node_type, is_empty_tensor, normalize_module_fqn
from coreai_opt._utils.metadata_utils import STATE_DICT_METADATA_BUFFER_PREFIX
from coreai_opt._utils.torch_utils import (
    export_model,
    get_parent_module_and_attr_name,
    move_model_to_eval,
    move_model_to_train,
)
from coreai_opt._utils.version_utils import version_ge
from coreai_opt.common import ExportBackend
from coreai_opt.config.compression_config import ModuleConfigDict, _build_module_alias_map
from coreai_opt.config.spec.compression_simulator import CompressionSimulatorBase
from coreai_opt.quantization._axis_defaults import (
    apply_weight_axis_defaults_graph as _apply_weight_axis_defaults,
    validate_activation_axes,
)
from coreai_opt.quantization._fake_quant_utils import (
    disable_activation_fake_quant,
    enable_weight_fake_quant,
    reset_activation_running_ranges,
    warn_unquantized_tensors,
)
from coreai_opt.quantization.base_quantizer import _BaseQuantizer
from coreai_opt.quantization.config import (
    KVCacheQuantConfig,
    ModuleQuantizerConfig,
    OpQuantizerConfig,
    QuantizerConfig,
)
from coreai_opt.quantization.config.quantization_config import _ACTIVATION_SPEC_DICT
from coreai_opt.quantization.spec.fake_quantize import (
    FakeQuantizeImplBase,
)

from ._annotation_config import AnnotationConfig, AnnotationContext
from ._annotation_pattern_registry import (
    AnnotatorMatchInfo,
    SharedObserverModulePattern,
    _AnnotationPatternRegistry,
    _make_kv_cache_update_pattern,
)
from ._annotation_utils import (
    _get_input_qspec_map,
    annotate_module_level_specs,
)
from ._conv_bn_utils import fold_conv_bn_weights, remove_conv_bn_zeros_like_dtype
from ._prepare_for_export import (
    _move_cache_dequant_to_output,
    prepare_for_mil_export,
    prepare_for_mlir_export,
    prepare_for_torch_inference,
)
from ._qspec_reconcile import (
    _AnnotationContext,
    _nodes_covered_by,
    annotate_via_reconciliation,
)
from ._utils import (
    force_per_tensor_for_channel_altering_ops,
    get_source_module_name,
    remove_fake_quant_nodes,
    restore_kwargs,
    strip_non_aten_metadata_kwargs,
)

logger = logging.getLogger(__name__)


def _matches_cache(pattern: str, node: torch.fx.Node) -> bool:
    """Whether a cache (placeholder) input of ``node`` has a name fullmatching ``pattern``."""
    return any(
        n.op == "placeholder" and re.fullmatch(pattern, n.name) for n in node.all_input_nodes
    )


def _kv_cache_config_for(
    node: torch.fx.Node, configs: dict[str, KVCacheQuantConfig]
) -> KVCacheQuantConfig | None:
    """The config for the cache op ``node``: the one whose cache-name key matches it, else
    the ``"*"`` fallback, if any."""
    matched = [kc for name, kc in configs.items() if name != "*" and _matches_cache(name, node)]
    if len(matched) > 1:
        raise ValueError(f"Cache op {node.name!r} matches several kv_cache_quant_configs.")
    return matched[0] if matched else configs.get("*")


def _record_tensor_fqns_graph(model: torch.fx.GraphModule) -> None:
    """Record the FQN of each compressed parameter on the simulator compressing it.

    A simulator reading from anything other than a ``get_attr`` node keeps the
    default name: an activation, or a weight arriving through a decompression op,
    has no parameter to name.
    """
    simulators = dict(model.named_modules(remove_duplicate=False))
    for node in model.graph.nodes:
        if node.op != "call_module" or not node.args:
            continue
        simulator = simulators.get(str(node.target))
        if isinstance(simulator, CompressionSimulatorBase) and node.args[0].op == "get_attr":
            simulator.tensor_fqn = str(node.args[0].target)


class _OpConfigLevel(Enum):
    """
    Enum to specify the op-level config type within a module config.

    Enum entries should be defined in order of highest priority to lowest priority.

    - OP_NAME: Applied to ops matching specific name patterns
    - OP_TYPE: Applied to ops matching specific types
    - DEFAULT: Default op input/output/state specs from the module config
    """

    OP_NAME = auto()
    OP_TYPE = auto()
    DEFAULT = auto()

    @classmethod
    def priority_order(cls) -> list[_OpConfigLevel]:
        """Return op config levels in priority order (highest to lowest)."""
        return list(cls)


class _NodePriorityConfig(NamedTuple):
    """Config attached to a node, paired with its priority within a config level.

    Attributes:
        config (OpQuantizerConfig): The op-level config to apply at this node.
        priority (int): Position of the matching module in
            ``module_config_dict[level]``. Lower = higher precedence within
            the level (matches eager-mode ``module_priority_dict`` semantics:
            ``build_module_config_dict`` processes user configs in reverse, so
            the last-listed user config claims modules first and gets the
            smallest index).
    """

    config: OpQuantizerConfig
    priority: int


class _RankedAnnotation(NamedTuple):
    """One annotator match ranked for the priority sort.

    Attributes:
        node (torch.fx.Node): The node being annotated.
        config (OpQuantizerConfig): The op-level config to apply.
        match (_AnnotatorMatchInfo): The annotator match info for ``node``.
        priority (int): Within-level priority carried over from
            :class:`_NodePriorityConfig`.
    """

    node: torch.fx.Node
    config: OpQuantizerConfig
    match: AnnotatorMatchInfo
    priority: int


NodeConfigDict: TypeAlias = dict[_OpConfigLevel, dict[torch.fx.Node, _NodePriorityConfig]]


class _AnnotationHandler(TorchPT2EQuantizer):
    """
    Handles quantization annotations for PyTorch models using PT2E framework.

    This class extends TorchAO's PT2E quantizer to provide custom annotation
    logic for different quantization patterns and module configurations.
    """

    def __init__(
        self,
        module_configs: ModuleConfigDict,
        module_name_to_state_names_map: Mapping[str, Mapping[str, list[str]]],
        canonical_to_aliases: dict[str, list[str]],
        extra_patterns: list[type] | None = None,
        kv_cache_quant_configs: dict[str, dict[str, KVCacheQuantConfig]] | None = None,
        op_identity: Callable[[torch.fx.Node], tuple[str, str | None] | None] | None = None,
        module_level_specs: bool = True,
    ):
        """
        Initialize the annotation handler.

        Args:
            module_configs: Dictionary mapping config level scopes to dictionaries which
                map module names to their respective quantization configurations. Each
                configuration specifies how the corresponding module should be
                quantized.
            module_name_to_state_names_map: A two level dictionary mapping module names
                to another dictionary. The inner dictionary maps full state names to all
                local names in that module which points to the state object referenced
                by the full state name.
            canonical_to_aliases: Mapping from canonical module name to all
                known names (aliases) for the same module object.  Used during node
                matching so that a node whose nn_module_stack carries an alias path is
                still matched to the correct canonical config entry.
            extra_patterns: Per-instance annotation pattern classes. Used alongside
                the global ``_AnnotationPatternRegistry`` for matching during this
                handler's lifetime; not registered globally.
            kv_cache_quant_configs: When set, a post-annotation override forcibly
                applies each cache spec to every matched cache-update op, even if a
                module-scope config would otherwise have claimed the op. Makes each
                cache spec a global-only knob that wins over module-scope shadowing.
            op_identity: Optional callable returning a node's op name and op type, or None to
                keep the node's graph name and type. ``op_name_config`` and ``op_type_config``
                keys are matched against these, e.g. to apply a config written with eager-mode
                op names.
            module_level_specs: Whether to annotate module-level input, output and state specs.
        """
        if module_configs is None:
            raise ValueError("Module configurations cannot be None")
        self._module_configs = module_configs
        self._module_name_to_state_names_map = module_name_to_state_names_map
        self._extra_patterns: list[type] = list(extra_patterns or [])
        self._kv_cache_quant_configs = kv_cache_quant_configs or {}
        self._op_identity = op_identity
        self._module_level_specs = module_level_specs
        # Populated by annotate(): maps each annotated node to the priority
        # (lower = higher precedence) its winning config carried during
        # annotation ordering. Exposed via the _node_priorities property so
        # GraphQuantizer can later resolve a shared FQ module's owning module
        # using the same priority that decided its DTYPE field (see
        # GraphQuantizer._get_fake_quantize_modules).
        self._priority_by_node: dict[torch.fx.Node, int] = {}

        # Build reverse map: alias → canonical for O(1) lookup during node matching.
        self._alias_to_canonical: dict[str, str] = {
            alias: canonical
            for canonical, aliases in canonical_to_aliases.items()
            for alias in aliases
        }

    @property
    def _node_priorities(self) -> dict[torch.fx.Node, int]:
        """A copy of the node-priority map, safe for callers to hold onto.

        Returning a copy rather than ``self._priority_by_node`` directly keeps
        a caller's reference (e.g. ``GraphQuantizer``) from aliasing this
        instance's internal, mutable state.
        """
        return dict(self._priority_by_node)

    def _all_patterns(self) -> list[type]:
        """Globally-registered patterns plus per-instance ``extra_patterns``."""
        return list(_AnnotationPatternRegistry.list_registry_values()) + self._extra_patterns

    def _get_shared_observer_nodes(
        self, model: torch.fx.GraphModule
    ) -> dict[torch.fx.Node, type[SharedObserverModulePattern]]:
        """Return every shared-observer node in the model, mapped to the
        pattern class that matched it.

        The pattern class is what owns the node's qspec-sharing semantics
        (via :meth:`SharedObserverModulePattern.generate_qspec_sharing_constraints`).
        Callers that only need the node set can take ``.keys()``.
        """
        shared_observer_annotators = [
            a_class
            for a_class in self._all_patterns()
            if issubclass(a_class, SharedObserverModulePattern)
        ]
        shared_observer_nodes: dict[torch.fx.Node, type[SharedObserverModulePattern]] = {}
        for annotator in shared_observer_annotators:
            node_to_annotator_and_match_dict = annotator._match_all_patterns(model)
            for node in node_to_annotator_and_match_dict:
                # First match wins if multiple patterns claim the same node —
                # deterministic given registry iteration order.
                shared_observer_nodes.setdefault(node, annotator)
        return shared_observer_nodes

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        """
        Annotate the model with quantization specifications.

        This method applies quantization annotations to modules and operations
        based on the provided configuration. It processes module-specific configurations
        first, then handles operation-specific configurations.

        Args:
            model: The FX GraphModule to annotate.

        Returns:
            The annotated GraphModule.
        """
        if not isinstance(model, torch.fx.GraphModule):
            raise TypeError("Model must be a torch.fx.GraphModule")

        # Match all annotator patterns.
        node_to_annotator_match_info_dict = self._match_all_annotators(model)

        # Sort matches into priority order (config-level > pattern-length > topo).
        # Used to pick each node's winning config when multiple matches touch it.
        sorted_nodes_with_annotation_match_info = self._sort_nodes_in_annotation_order(
            model, node_to_annotator_match_info_dict
        )

        # Winning config per node + priority + pattern group. Pattern-match
        # dicts key on a single primary node but annotate every covered node
        # (Conv+Sigmoid annotates both conv and sigmoid); expand the coverage
        # so every covered node has (config, priority, pattern_group) for
        # its slots. Priority = position in the sorted list (lower = higher
        # priority); used by reconcile() to break dtype ties within a
        # shared-observer group. self._priority_by_node is populated here
        # directly (rather than via a local dict copied in afterward) so it's
        # always in sync with what this annotate() call actually decided.
        winning_configs: dict[torch.fx.Node, Any] = {}
        self._priority_by_node = {}
        pattern_groups: dict[torch.fx.Node, frozenset[torch.fx.Node]] = {}
        primary_nodes: set[torch.fx.Node] = set()
        for priority, (primary_node, cfg, match_info) in enumerate(
            sorted_nodes_with_annotation_match_info
        ):
            covered = frozenset(_nodes_covered_by(match_info))
            for covered_node in covered:
                if covered_node in winning_configs:
                    continue  # first (highest-priority) pattern wins
                winning_configs[covered_node] = cfg
                self._priority_by_node[covered_node] = priority
                pattern_groups[covered_node] = covered
                if covered_node is primary_node:
                    primary_nodes.add(covered_node)

        shared_observer_node_to_pattern = self._get_shared_observer_nodes(model)
        # Build pass-invariant AnnotationContext once; still needed for the
        # kv-cache-override pass below, which reuses the standard annotator
        # helpers (``_get_input_qspec_map``) to compute its overrides.
        context = AnnotationContext(
            module_name_to_state_names_map=self._module_name_to_state_names_map,
        )

        # Reconciliation pipeline: every config, op-intrinsic and structural
        # demand on a tensor becomes a constraint, and a fixed-point loop
        # settles them. See docs/architecture_notes/graph_annotation.md.
        ctx = _AnnotationContext(
            winning_configs=winning_configs,
            node_priorities=self._priority_by_node,
            pattern_groups=pattern_groups,
            primary_nodes=primary_nodes,
            shared_observer_nodes=shared_observer_node_to_pattern,
            module_name_to_state_names_map=self._module_name_to_state_names_map,
        )
        annotate_via_reconciliation(model, ctx)

        # Module-level input/output/state overrides. TODO: express these as
        # ordinary constraints so they participate in reconciliation; as a
        # post-pass they overwrite reconciled specs on module-boundary nodes.
        if self._module_level_specs:
            annotate_module_level_specs(
                self._module_configs, self._module_name_to_state_names_map, model
            )

        # Force-apply each cache spec last so it wins over any module-scope
        # annotation that may have claimed the cache op via a wildcard. Cache
        # specs are global-only knobs (see KVCacheQuantConfig docstring).
        if self._kv_cache_quant_configs:
            self._override_cache_op_annotations(model, context)
        return model

    def _override_cache_op_annotations(
        self,
        model: torch.fx.GraphModule,
        context: AnnotationContext,
    ) -> None:
        """Overwrite each cache-op node's annotation with its cache spec.

        Mirrors what the standard annotator would produce for a cache-op match
        (``annotate_n_ary_act_match`` → ``_get_input_qspec_map``), but applied
        last so it wins over any prior annotation a module-scope config may
        have produced via a wildcard ``op_input_spec``/``op_output_spec``.
        """
        for node in model.graph.nodes:
            if node.op != "call_function":
                continue
            op_type = get_node_type(node, warn_on_failure=False)
            kc = _kv_cache_config_for(node, self._kv_cache_quant_configs.get(op_type, {}))
            if kc is None:
                continue
            ann_config = AnnotationConfig.from_quantizer_config(kc.op_quantizer_config)
            # A read-only fetch (e.g. a KV-shared layer) passes an empty update, which has
            # nothing to quantize. Drop its spec so it is skipped without the warning about
            # a spec set on a non-quantizable tensor: that spec is needed by the writers.
            # ann_config is built fresh for this node, so editing it in place is safe.
            for idx, input_node in enumerate(node.all_input_nodes):
                if idx in ann_config.op_input_spec and is_empty_tensor(input_node):
                    del ann_config.op_input_spec[idx]
            input_qspec_map = _get_input_qspec_map(node.all_input_nodes, ann_config, context)
            node.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation(
                input_qspec_map=input_qspec_map,
                output_qspec=None,
                _annotated=True,
            )

    def _match_all_annotators(
        self,
        model: torch.fx.GraphModule,
    ) -> dict[torch.fx.Node, list[AnnotatorMatchInfo]]:
        """
        Given an exported model, use all registered annotators to match nodes in the
        model. Build a dictionary mapping nodes to _AnnotatorMatchInfo objects
        containing information about matched patterns.
        """
        node_to_annotator_match_info_dict: dict[torch.fx.Node, list[AnnotatorMatchInfo]] = {}
        for annotator_class in self._all_patterns():
            # Match patterns for this annotator across entire model
            annotator_node_match_dict = annotator_class._match_all_patterns(model)
            for node, annotator_match_info in annotator_node_match_dict.items():
                # A node may already correspond to other matches.
                # Ex. a Conv node may have been earlier matched with Conv -> BN -> ReLU,
                # and now it is being processed again for Conv only match.
                # This is ok, we keep track of all matches associated with the node in
                # a list.
                if node in node_to_annotator_match_info_dict:
                    node_to_annotator_match_info_dict[node].append(annotator_match_info)
                else:
                    node_to_annotator_match_info_dict[node] = [annotator_match_info]
        return node_to_annotator_match_info_dict

    def _sort_nodes_in_annotation_order(
        self,
        model: torch.fx.GraphModule,
        node_to_annotator_match_info_dict: dict[torch.fx.Node, list[AnnotatorMatchInfo]],
    ) -> list[tuple[torch.fx.Node, OpQuantizerConfig, AnnotatorMatchInfo]]:
        """
        Produce a list of tuples of (node, config to apply, annotator match info) which
        will later be iterated to annotate matches.

        The same node can appear multiple times in the list being associated with
        different annotator match info objects if it was matched with multiple patterns.

        The list is sorted with the following criteria, in decreasing priority:
        - Config type (module_name > module_type > global)
        - Pattern length (Longer pattern > shorter pattern)
        - Config index within a config level (Later config > earlier config)
        - Topological ordering in the model (Earlier in the graph > later in the graph)
        """
        config_level_node_dicts = self._get_config_level_node_dicts(
            model, node_to_annotator_match_info_dict
        )

        nodes_with_annotation_match_info: list[
            tuple[torch.fx.Node, OpQuantizerConfig, AnnotatorMatchInfo]
        ] = []
        for config_level_node_dict in config_level_node_dicts:
            for op_config_level in _OpConfigLevel.priority_order():
                nodes_with_annotation_match_info.extend(
                    self._expand_and_sort_nodes_for_pattern_length(
                        config_level_node_dict[op_config_level], node_to_annotator_match_info_dict
                    )
                )

        return nodes_with_annotation_match_info

    def _get_config_level_node_dicts(
        self,
        model: torch.fx.GraphModule,
        node_to_annotator_match_info_dict: dict[torch.fx.Node, list[AnnotatorMatchInfo]],
    ) -> tuple[NodeConfigDict, NodeConfigDict, NodeConfigDict]:
        """
        Create and return three dicts corresponding to config levels for mapping nodes
        to appropriate quantizer configs using information in self._module_configs.

        The only purpose of node_to_annotator_match_info_dict is to optimize the number
        of nodes for which we track configs for since we can skip nodes which we don't
        intend to annotate.

        For each node, the config is determined by the innermost module in its
        nn_module_stack at the most specific config level possible
        (module_name > module_type > global).
        """
        global_node_config_dict: NodeConfigDict = {level: {} for level in _OpConfigLevel}
        module_type_node_config_dict: NodeConfigDict = {level: {} for level in _OpConfigLevel}
        module_name_node_config_dict: NodeConfigDict = {level: {} for level in _OpConfigLevel}

        # Precompute {canonical_key: insertion_index} once per config level so that
        # _set_config_to_use_for_node can look up a key's priority in O(1)
        config_key_index: dict[ConfigLevel, dict[object, int]] = {
            level: {key: idx for idx, key in enumerate(self._module_configs[level].keys())}
            for level in (ConfigLevel.MODULE_NAME, ConfigLevel.MODULE_TYPE)
        }

        # Iterating through the nodes in topological ordering guarantees that when
        # sorting nodes later, any nodes with identical config priority and pattern
        # lengths will remain ordered by topological ordering (essentially the last
        # tiebreaker).
        for node in model.graph.nodes:
            if node in node_to_annotator_match_info_dict:
                # Try to find a config to set for the node for module_name config level
                if self._set_config_to_use_for_node(
                    node,
                    module_name_node_config_dict,
                    ConfigLevel.MODULE_NAME,
                    config_key_index[ConfigLevel.MODULE_NAME],
                ):
                    continue

                # Try to find a config to set for the node for module_type config level
                if self._set_config_to_use_for_node(
                    node,
                    module_type_node_config_dict,
                    ConfigLevel.MODULE_TYPE,
                    config_key_index[ConfigLevel.MODULE_TYPE],
                ):
                    continue

                # Take a shortcut for global since the config will be the same for all
                # other modules (no need to name match).
                global_config = list(self._module_configs[ConfigLevel.GLOBAL].values())[0]

                config, op_config_level = self._get_config_for_node(node, global_config)
                # GLOBAL level has a single config, so priority is trivially 0.
                global_node_config_dict[op_config_level][node] = _NodePriorityConfig(
                    config, priority=0
                )

        return (module_name_node_config_dict, module_type_node_config_dict, global_node_config_dict)

    def _set_config_to_use_for_node(
        self,
        node: torch.fx.Node,
        node_config_dict: NodeConfigDict,
        config_level: ConfigLevel,
        config_key_index: dict[object, int],
    ) -> bool:
        """
        Add a node to config entry for node_config_dict for the given config_level if
        applicable. Returns True if a config was set, False otherwise.

        The stored entry pairs the matched config with its position in
        ``self._module_configs[config_level]``. That position is used as a
        within-level priority during the sort phase: lower index = higher
        precedence.
        """
        qualified_name = get_source_module_name(node)
        if qualified_name is None:
            return False

        name = normalize_module_fqn(qualified_name)

        # Always use the canonical name to look up in self._module_configs
        canonical = self._alias_to_canonical.get(name, name)
        if canonical not in self._module_configs[config_level]:
            return False

        config_to_use = self._module_configs[config_level][canonical]
        config_idx = config_key_index[canonical]
        config_to_use, op_config_level = self._get_config_for_node(node, config_to_use)
        node_config_dict[op_config_level][node] = _NodePriorityConfig(config_to_use, config_idx)
        return True

    def _get_config_for_node(
        self, node: torch.fx.Node, module_level_config: ModuleQuantizerConfig
    ) -> tuple[OpQuantizerConfig, _OpConfigLevel]:
        """
        Given a node and a module_level_config, return the config to apply for the node
        specifically.
        """
        identity = None if self._op_identity is None else self._op_identity(node)
        node_name = node.name if identity is None else identity[0]

        # Use reversed to identify the last matching config
        # Check for op_name match
        for op_name, op_name_config in reversed(module_level_config.op_name_config.items()):
            try:
                if re.fullmatch(op_name, node_name):
                    return op_name_config, _OpConfigLevel.OP_NAME
            except re.error as e:
                error_msg = f"Invalid regex pattern '{op_name}' in op_name_config: {op_name_config}"
                raise ValueError(error_msg) from e

        # Check for op_type match
        for op_type, op_type_config in reversed(module_level_config.op_type_config.items()):
            node_type = get_node_type(node) if identity is None else identity[1]
            if node_type is not None and op_type == node_type:
                return op_type_config, _OpConfigLevel.OP_TYPE

        # If no matching op_name or op_type found, use default op input/output/state
        # settings as found in ModuleQuantizerConfig.
        config = OpQuantizerConfig(
            op_input_spec=module_level_config.op_input_spec,
            op_output_spec=module_level_config.op_output_spec,
            op_state_spec=module_level_config.op_state_spec,
        )
        return config, _OpConfigLevel.DEFAULT

    def _expand_and_sort_nodes_for_pattern_length(
        self,
        node_to_config_dict: dict[torch.fx.Node, _NodePriorityConfig],
        node_to_annotator_match_info_dict: dict[torch.fx.Node, list[AnnotatorMatchInfo]],
    ) -> list[tuple[torch.fx.Node, OpQuantizerConfig, AnnotatorMatchInfo]]:
        """
        Return a list of lists consisting of (node, config, annotator match info).

        This method combines information from node_to_config_dict and
        node_to_annotator_match_info_dict to create a sorted list which will later be
        traversed to apply annotations to matches.

        The sorting will ensure that nodes which matched longer patterns appear
        earlier in the list to give priority. A node can potentially match with multiple
        annotations of different lengths. In such cases, multiple tuple entries for the
        same node will be created in the sorted list, but will be interleaved with other
        potentially duplicated nodes based on length of the different patterns a node
        matched with.

        For example, say there is a model with conv1 -> relu1 ->conv2 -> relu2, and
        annotation patterns exist for Conv and Conv->ReLU. We will start with

        node_to_config_dict = {'conv1': config1, 'conv2': config2}
        # conv1 appears before conv2 in node_to_config_dict due to topological sorting

        node_to_annotator_match_info_dict =
            {'conv1': [Conv->Relu annotation match info, Conv annotation match info],
             'conv2': [Conv->Relu annotation match info, Conv annotation match info]}

        The final sorted and returned list would look like
        [['conv1', config1, Conv->ReLU annotation match info],
         ['conv2', config2, Conv->ReLU annotation match info],
         ['conv1', config1, Conv annotation match info],
         ['conv2', config2, Conv annotation match info]]

        Note how conv1 and conv2 have interleaved entries in the final sorted list since
        length 2 Conv->ReLU pattern takes precedence over length 1 Conv pattern.
        Within nodes with equal pattern lengths, the topological ordering is preserved.
        Because conv1 appears earlier in the model than conv2, conv1 appears earlier in
        the list compared to conv2 whenever the pattern length is equal.

        Args:
            node_to_config_dict: Maps nodes to corresponding configs. This is an
                ordered dict in which nodes will show up in topological order as seen in
                the exported model

            node_to_annotator_match_info_dict: Maps nodes to tuples of annotator match
                info. A node can be associated with multiple annotations, for
                example a Conv node may have matched Conv, Conv->BN, and Conv->BN->ReLU
                if these nodes were present in the model.

        Returns:
            A list of lists of (node, config, annotation match info) ordered by
            priority.
        """
        nodes_with_annotation_info: list[_RankedAnnotation] = [
            _RankedAnnotation(node, entry.config, match, entry.priority)
            for node, entry in node_to_config_dict.items()
            for match in node_to_annotator_match_info_dict[node]
        ]
        # Higher pattern_length wins; within equal length, lower priority wins
        # (later-listed user configs claim modules first, so they get the
        # smaller index in module_config_dict). Stable sort preserves
        # topological order as the final tiebreaker.
        nodes_with_annotation_info.sort(key=lambda r: (-r.match.pattern_length, r.priority))

        return [(r.node, r.config, r.match) for r in nodes_with_annotation_info]

    def validate(self, model: torch.fx.GraphModule) -> None:
        """
        Validate the annotated model.

        Args:
            model: The annotated GraphModule to validate.

        Note:
            Currently a no-op. Future implementations may add validation logic
            to ensure annotations are correctly applied.
        """
        pass


class GraphQuantizer(_BaseQuantizer):
    """
    Graph-mode quantizer implementation, built on top of ``torchao``'s PT2E framework.

    This quantizer provides a complete quantization workflow using PyTorch 2.0's
    export and quantization APIs. It supports both post-training quantization (PTQ)
    and quantization-aware training (QAT) workflows with proper state management
    to ensure correct usage patterns.

    The quantizer follows a structured workflow:
    1. prepare() - Prepares the model for quantization (required first step)
       - Produces a data-free PTQ compressed model
       - For weight-only PTQ: prepare() → finalize() is sufficient
       - For activation quantization: model may have poor accuracy until calibrated
    2(a). calibration_mode() - Context manager for calibration (optional, PTQ only)
       - Required for activation quantization to achieve good accuracy
    2(b). training_mode() - Context manager for quantization-aware training (QAT)
       - Enables fine-tuning the prepared model with the quantization active
    3. finalize() - Converts to final quantized model (required last step)

    Example:
        Basic usage with default configuration:

        >>> import torch
        >>> from coreai_opt.quantization._graph import GraphQuantizer
        >>>
        >>> # Your model
        >>> model = MyModel()
        >>>
        >>> # Create quantizer with default config
        >>> quantizer = GraphQuantizer(model)
        >>>
        >>> # Prepare for quantization
        >>> example_input = torch.randn(1, 10)
        >>> prepared_model = quantizer.prepare((example_input,))
        >>>
        >>> # For activation quantization: Run calibration data
        >>> with quantizer.calibration_mode():
        ...     for batch in calibration_dataloader:
        ...         prepared_model(batch)
        >>>
        >>> # Finalize quantized model
        >>> quantized_model = quantizer.finalize()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: QuantizerConfig,
    ):
        """
        Initialize the PT2E quantizer.

        Args:
            model: The PyTorch model to quantize. Must be traceable by torch.export.
            config: Optional quantization configuration. If None, default configuration
                   will be used.
        """
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Model must be a torch.nn.Module")

        self._validate_config(config)
        super().__init__(model, config)
        # Set by prepare() from the annotation handler's node priorities; used
        # by _get_fake_quantize_modules() to resolve a shared FQ module's
        # owner. Empty until prepare() has run.
        self._node_priorities: dict[torch.fx.Node, int] = {}

    @staticmethod
    def _fill_input_output_specs_to_check_for_module_config(
        specs_to_check_for_index_or_wildcard: list[_ACTIVATION_SPEC_DICT],
        specs_to_check_for_zero_or_wildcard: list[_ACTIVATION_SPEC_DICT],
        module_config: ModuleQuantizerConfig,
    ):
        """
        Helper function to populate lists of op_input_specs and op_output_specs to
        validate.
        """
        # Combine all configs: module config + op_name_config + op_type_config
        all_configs = itertools.chain(
            [module_config],
            module_config.op_name_config.values(),
            module_config.op_type_config.values(),
        )

        # Extract specs from all configs
        for config in all_configs:
            specs_to_check_for_index_or_wildcard.append(config.op_input_spec)
            specs_to_check_for_zero_or_wildcard.append(config.op_output_spec)
            if isinstance(config, ModuleQuantizerConfig):
                specs_to_check_for_index_or_wildcard.append(config.module_input_spec)
                specs_to_check_for_index_or_wildcard.append(config.module_output_spec)

    @staticmethod
    def _validate_config(config: QuantizerConfig) -> None:
        """
        Validate the current state of support for config. This function will be
        continually updated as support for different aspects of QuantizerConfig is
        implemented.
        """
        specs_to_check_for_index_or_wildcard = []
        specs_to_check_for_zero_or_wildcard = []
        # Get op input/output specs for global
        GraphQuantizer._fill_input_output_specs_to_check_for_module_config(
            specs_to_check_for_index_or_wildcard,
            specs_to_check_for_zero_or_wildcard,
            config.global_config,
        )

        # Get op input/output specs for each module type
        for module_config in config.module_type_configs.values():
            GraphQuantizer._fill_input_output_specs_to_check_for_module_config(
                specs_to_check_for_index_or_wildcard,
                specs_to_check_for_zero_or_wildcard,
                module_config,
            )

        # Get op input/output specs for each module name
        for module_config in config.module_name_configs.values():
            GraphQuantizer._fill_input_output_specs_to_check_for_module_config(
                specs_to_check_for_index_or_wildcard,
                specs_to_check_for_zero_or_wildcard,
                module_config,
            )

        # Check for currently unsupported string based input/output tensor
        # identification.
        for spec in specs_to_check_for_index_or_wildcard:
            for key in spec:
                if isinstance(key, str) and key != ALL_TENSORS:
                    error_msg = (
                        "Only integer indices or '*' are supported for op and module "
                        f"input and output specs currently. Got {spec}"
                    )
                    raise NotImplementedError(error_msg)

        # Check for currently unsupported nonzero index for output tensors ("*" is still
        # valid)
        for spec in specs_to_check_for_zero_or_wildcard:
            for key in spec:
                if key not in [ALL_TENSORS, 0]:
                    error_msg = (
                        "op_output_qspec currently supports setting for '*' or 0 "
                        f"tensor only. Got {spec}"
                    )
                    raise NotImplementedError(error_msg)

    @staticmethod
    def _get_module_name_to_state_names_map(
        model: torch.nn.Module,
    ) -> Mapping[str, Mapping[str, list[str]]]:
        """
        Get a two level dictionary mapping module names to another dictionary. The
        inner dictionary maps full state names to all local names in that module which
        points to the state object referenced by the full state name.
        """
        # Step 1: get dictionaries mapping states to full names
        # A state can have multiple full names associated with it if it is shared by
        # multiple modules.
        state_to_full_name_map: defaultdict[torch.nn.Parameter, list[str]] = defaultdict(list)
        for full_name, param in model.named_parameters(remove_duplicate=False):
            state_to_full_name_map[param].append(full_name)
        for full_name, buffer in model.named_buffers(remove_duplicate=False):
            state_to_full_name_map[buffer].append(full_name)

        # Step 2: go through each module in the model and associate each full name of
        # parameters defined in that model with all local names for that parameter in
        # the model.

        # For example, consider modules with states
        # inner_model_1: (a, b, c)
        # inner_model_2: (a, b)
        # and set the following shared associations:
        # inner_model_1.a = inner_model_1.b = inner_model_2.b
        # inner_model_1.c = inner_model_2.a

        # Then we would have:
        # module_name_to_state_names["inner_model_1"]["inner_model_1.a"] = ["a", "b"]
        # module_name_to_state_names["inner_model_1"]["inner_model_1.b"] = ["a", "b"]
        # module_name_to_state_names["inner_model_1"]["inner_model_2.b"] = ["a", "b"]
        # module_name_to_state_names["inner_model_1"]["inner_model_1.c"] = ["c"]
        # module_name_to_state_names["inner_model_1"]["inner_model_2.a"] = ["c"]

        # module_name_to_state_names["inner_model_2"]["inner_model_2.b"] = ["b"]
        # module_name_to_state_names["inner_model_2"]["inner_model_1.a"] = ["b"]
        # module_name_to_state_names["inner_model_2"]["inner_model_1.b"] = ["b"]
        # module_name_to_state_names["inner_model_2"]["inner_model_1.c"] = ["a"]
        # module_name_to_state_names["inner_model_2"]["inner_model_2.a"] = ["a"]

        # Observe that since "inner_model_1.a", "inner_model_1.b", and "inner_model_2.a"
        # all refer to the same parameter object, both inner_model_1 and inner_model_2
        # contain all 3 of these full names as keys. However, from the perspective of
        # inner_model_1, there are only two local names which would point to this param:
        # "a" and "b". Thus all 3 full names are associated with ["a", "b"] in
        # module_name_to_state_names["inner_model_1"].
        # From inner_model_2's perspective, the same parameter would be referenced by
        # local name "b" only, so all 3 full names map to ["b"].

        # It is necessary to have mappings for all full names of a parameter in all
        # modules for which there is some local name pointing to the parameter because
        # during torch.export, typically only one node will be created and used wherever
        # the shared param is consumed. This node will have a node.target string
        # matching one of the multiple possible full names of a parameter. Thus a module
        # which has some local reference to the parameter would need to associate that
        # particular full name to its local reference, even if that specific module's
        # name doesn't show up in the full name used by the node.

        module_name_to_state_names = {}
        for module_name, module in model.named_modules():
            module_name_to_state_names[module_name] = defaultdict(list)
            for local_name, param in module.named_parameters(remove_duplicate=False, recurse=False):
                for full_name in state_to_full_name_map[param]:
                    module_name_to_state_names[module_name][full_name].append(local_name)
            for local_name, buffer in module.named_buffers(remove_duplicate=False, recurse=False):
                for full_name in state_to_full_name_map[buffer]:
                    module_name_to_state_names[module_name][full_name].append(local_name)

        return module_name_to_state_names

    def _validate_kv_cache_quant_ops(
        self,
        exported_model: torch.fx.GraphModule,
    ) -> None:
        """Validate ``kv_cache_quant_configs`` entries against the prepared graph.

        Runs after ``torch.export``. Catches two classes of misconfiguration
        that the annotator would otherwise let through silently:

        - A ``kv_cache_quant_configs`` key matches no node (e.g. a typo). The
          pattern would simply match nothing and the finalize-side rewrite
          would have nothing to relocate.
        - A ``kc.op_quantizer_config.op_input_spec`` keys an input index that's
          out of range for the matched op. The annotator would silently skip
          the index (``_get_input_qspec_map`` only enumerates the op's actual
          inputs), so no observer is inserted on the cache op's input edge and
          the failure would surface much later in the finalize-side rewrite.
        """
        for op, configs in (self._config.kv_cache_quant_configs or {}).items():
            ops = [
                n
                for n in exported_model.graph.nodes
                if n.op == "call_function" and get_node_type(n, warn_on_failure=False) == op
            ]
            if not ops:
                raise ValueError(
                    f"kv_cache_quant_configs key {op!r} matches no ops in the prepared graph."
                )
            for name in configs:
                if name != "*" and not any(_matches_cache(name, node) for node in ops):
                    raise ValueError(
                        f"kv_cache_quant_configs[{op!r}] cache name {name!r} matches no cache "
                        "in the prepared graph."
                    )
            matched = {node: _kv_cache_config_for(node, configs) for node in ops}
            unselected = [node.name for node, kc in matched.items() if kc is None]
            if unselected:
                raise ValueError(
                    f"kv_cache_quant_configs[{op!r}] selects no config for cache ops {unselected}."
                )
            for node, kc in matched.items():
                if kc is not None and kc.quant_input_idx >= len(node.all_input_nodes):
                    raise ValueError(
                        f"kv_cache_quant_configs[{op!r}].op_quantizer_config.op_input_spec "
                        f"key {kc.quant_input_idx} is out of range for op {node.target!r}, "
                        f"which has {len(node.all_input_nodes)} inputs."
                    )

    @classmethod
    def get_compressible_op_names(
        cls,
        model: torch.fx.GraphModule,
    ) -> set[str]:
        """Return op names in *model* that this quantizer can target.

        Args:
            model (torch.nn.Module): The exported graph module.

        Returns:
            set[str]: Op names that can be compressed via quantization.
        """
        names: set[str] = set()
        for annotator_class in _AnnotationPatternRegistry.list_registry_values():
            node_to_match = annotator_class._match_all_patterns(model)
            names.update(node.name for node in node_to_match.keys())
        return names

    def prepare(
        self,
        example_inputs: tuple[Any, ...],
        dynamic_shapes: dict[str, Any] | tuple[Any] | list[Any] | None = None,
        export_with_no_grad: bool = True,
        *,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.fx.GraphModule:
        """
        Prepare the model for quantization.

        This method exports the model using torch.export, applies quantization
        annotations, and sets up fake quantization modules. The prepared model
        represents a data-free PTQ compressed model.

        **Important Notes:**
        - For weight-only PTQ: The prepared model can be directly finalized
          (prepare() → finalize() workflow)
        - For activation quantization: The prepared model may have poor accuracy
          and should be calibrated using calibration_mode() before finalization
          to achieve good accuracy

        Args:
            example_inputs: Tuple of example inputs for model tracing. With activation
                        quantization, they also initialize the activation ranges.
                        The first batch observed after ``prepare()`` (e.g. in
                        ``calibration_mode()`` or ``training_mode()``) replaces them,
                        unless ``state_dict`` restores observed ranges.
            dynamic_shapes: Optional dynamic shapes specification for torch.export.
                          Can be a dict mapping input names to dynamic dimensions,
                          a tuple/list of dynamic shapes per input, or None for
                          static shapes. Used to specify which dimensions can vary
                          at runtime during model export.
            export_with_no_grad: Whether to call torch.export.export within a
                               torch.no_grad() context. Defaults to True.
            state_dict: Optional state dict of a model previously prepared with the
                same config, example inputs, dynamic shapes and torch version. When
                provided, its quantization state (e.g. calibrated qparams) is loaded
                after preparing.

        Returns:
            The prepared GraphModule with quantization annotations and fake quantization
            modules inserted. This is a data-free PTQ compressed model.

        Raises:
            RuntimeError: If the model has already been prepared.
            RuntimeError: If ``state_dict`` does not match the prepared model.
            TypeError: If example_inputs is not a tuple.
            ValueError: If example_inputs is empty or contains invalid data.
        """
        if self._is_model_prepared(self._model):
            raise RuntimeError(
                "Model has already been prepared. Cannot re-prepare a prepared model. "
            )

        if not isinstance(example_inputs, tuple):
            raise TypeError("example_inputs must be a tuple")

        if len(example_inputs) == 0:
            raise ValueError("example_inputs cannot be empty")

        # Capture original model's training state before export.
        # After export, GraphModule.training is always True regardless of the
        # original model's mode, so we must record it here to restore later.
        original_train_mode = self._model.training

        # Collect user specified attributes that should be preserved
        preserved_attrs = {}
        if self._config.preserved_attributes is not None:
            for attr in self._config.preserved_attributes:
                if not hasattr(self._model, attr):
                    logger.warning(
                        f"Attribute '{attr}' specified in preserved_attributes was "
                        f"not found on model {type(self._model).__name__} and will "
                        f"be skipped."
                    )
                    continue
                preserved_attrs[attr] = getattr(self._model, attr)

        # Export the model to FX GraphModule
        exported_model = export_model(
            self._model, example_inputs, dynamic_shapes, export_with_no_grad
        )

        # Catch KV cache misconfiguration (missing op type, out-of-range op_input_spec int key).
        self._validate_kv_cache_quant_ops(exported_model)

        # Prepare the model for quantization-aware training.
        prepared_model, handler = _insert_fake_quantizers_with_handler(
            exported_model, self._model, self._config
        )

        # Carry over the node priorities computed during annotation so
        # _get_fake_quantize_modules can later resolve a shared FQ module's
        # owner using the same priority that decided its DTYPE field.
        self._node_priorities = handler._node_priorities

        # Apply post-processing fixes to the prepared model
        self._postprocess_prepared_model(prepared_model)

        # Enable model.train() / model.eval() on the exported GraphModule.
        # By default, torchao's prepare_qat_pt2e blocks these calls with NotImplementedError.
        allow_exported_model_train_eval(prepared_model)

        # Ensure fake quant is disabled and observers enabled before forward pass
        prepared_model.apply(disable_fake_quant)
        prepared_model.apply(enable_observer)

        # Run a forward pass to initialize quantization parameters
        # Place model in eval mode for this always. Switch model back to train mode
        # if original model was in train mode.
        with move_model_to_eval(prepared_model, original_state=original_train_mode):
            with torch.no_grad():
                prepared_model(*example_inputs)

        # Remove FakeQuantize nodes that were disabled during the forward
        # pass due to incompatible tensor shapes (e.g., non-divisible block sizes).
        self._remove_disabled_fake_quant_nodes(prepared_model)

        # Set up initial quantization state: fake quant enabled, observers disabled
        if state_dict is not None:
            self._load_prepared_state_dict(prepared_model, state_dict)
        else:
            prepared_model.apply(reset_activation_running_ranges)
        prepared_model.apply(enable_fake_quant)
        prepared_model.apply(disable_observer)

        # Mark the model as prepared to prevent re-preparation
        self._mark_model_as_prepared(prepared_model)

        # Attach preserved attributes to prepared model
        self._attach_preserved_attrs_to_model(prepared_model, preserved_attrs)

        # Update internal model reference
        self._model = prepared_model

        return self._model

    def finalize(
        self,
        model: torch.fx.GraphModule | None = None,
        backend: ExportBackend = ExportBackend.CoreAI,
        *,
        mmap_dir: str | PathLike[str] | None = None,
    ) -> torch.fx.GraphModule:
        """Convert fake quantization to real quantization.

        This method converts the prepared model with fake quantization modules to a
        final quantized model with actual quantized operations, ready for deployment
        to the target export backend. For ``backend=ExportBackend.Torch``, weight fake
        quantization is folded into dense weights and activation fake quantization
        is kept.

        Args:
            model: Optional model to finalize. If None, uses the internal prepared model.
            backend: Target backend for the quantized model.
                Supports CoreAI (default), CoreML and Torch.
            mmap_dir (str | None): If provided, each quantized weight is serialized to
                its own safetensors file under this directory and re-read mmap-backed.
                Only supported with the CoreAI backend.

        Returns:
            The finalized quantized GraphModule.

        """
        if mmap_dir is not None and backend != ExportBackend.CoreAI:
            raise ValueError(
                f"mmap_dir is only supported with backend=ExportBackend.CoreAI, "
                f"got backend={backend}."
            )
        if model is None:
            model = self._model
        elif not isinstance(model, torch.fx.GraphModule):
            raise TypeError("Provided model must be a torch.fx.GraphModule")

        if not self._is_model_prepared(model):
            raise RuntimeError("Model must be prepared before finalization. Call prepare() first.")

        # Retrieve preserved attributes before conversion
        preserved_attrs = model.meta.get(_USER_PRESERVED_ATTRIBUTES_KEY, {})
        # convert_pt2e rebuilds the GraphModule keeping only attributes referenced by the
        # graph, which drops compression metadata buffers registered by a prior finalize
        # (e.g. palettization for CoreML export), so save them to restore afterwards.
        metadata_buffers = {
            name: buffer
            for name, buffer in model.named_buffers()
            if STATE_DICT_METADATA_BUFFER_PREFIX in name
        }

        # Always first call convert_pt2e API.
        # We disable fold_quantize purely to save memory: torchao's constant_fold
        # runs a full-graph FX interpreter pass (ConstantFolder.run) that transiently
        # materializes weight-sized tensors. However, this folds nothing here because
        # our FakeQuantize.convert is a no-op, so no torch quantize_* nodes are emitted
        # for its quantize-node constraint to match.
        try:
            finalized_model = convert_pt2e(model, fold_quantize=False)
        except Exception as e:
            raise RuntimeError(f"Failed to convert model with convert_pt2e, with error: {e}") from e

        # Re-attach preserved attributes to finalized model
        self._attach_preserved_attrs_to_model(finalized_model, preserved_attrs)
        for name, buffer in metadata_buffers.items():
            module, buffer_name = get_parent_module_and_attr_name(finalized_model, name)
            module.register_buffer(buffer_name, buffer)
        # Post-conversion processing (conv+bn folding, etc.)
        finalized_model = self._post_conversion_process(finalized_model)

        # Backend-specific processing
        match backend:
            case ExportBackend.Torch:
                # KV-cache quantization is a no-op for the torch backend: the
                # fake-quant observers on the cache op input stay in the graph.
                # Cache-buffer retyping only happens on the CoreAI backend.
                finalized_model = prepare_for_torch_inference(finalized_model)

            case ExportBackend.CoreML:
                if self._config.kv_cache_quant_configs:
                    raise NotImplementedError(
                        "kv_cache_quant_configs is not supported with the CoreML "
                        "backend; the finalize-side cache-buffer retyping only "
                        "applies to the CoreAI backend."
                    )
                finalized_model = prepare_for_mil_export(finalized_model)

            case ExportBackend.CoreAI:
                finalized_model = prepare_for_mlir_export(finalized_model, mmap_dir=mmap_dir)
                # Relocate each cache-update op's input dq to its output edge so
                # the cache state stays in the quantized dtype.
                for op, configs in (self._config.kv_cache_quant_configs or {}).items():
                    finalized_model = _move_cache_dequant_to_output(
                        finalized_model,
                        op_type=op,
                        quant_input_idx=next(iter(configs.values())).quant_input_idx,
                    )

            case _:
                msg = f"Unsupported backend: {backend}"
                raise NotImplementedError(msg)

        # Re-enable model.train() / model.eval() on the finalized model.
        # convert_pt2e() re-applies _disallow_eval_train, so we must call
        # allow_exported_model_train_eval again on the converted model.
        allow_exported_model_train_eval(finalized_model)

        self._unmark_model_as_prepared(finalized_model)
        return finalized_model

    @contextmanager
    def calibration_mode(self, model: torch.fx.GraphModule | None = None):
        """
        Context manager for calibration-based post-training quantization.

        When entering this context, observers are enabled to collect statistics
        from calibration data. Weight fake quantization stays enabled, while
        activation fake quantization is disabled so that activation observers
        see the effect of quantized weights when computing activation ranges.
        When exiting, observers are disabled and fake quantization is
        re-enabled on both weights and activations for evaluation.

        **When to use:**
        - Required for activation quantization to achieve good accuracy
        - The prepared model from prepare() may have poor accuracy for activation
          quantization until calibrated with representative data
        - Not needed for weight-only PTQ (prepare() → finalize() is sufficient)

        Args:
            model: Optional model to setup for calibration.
                    If None, uses the internal prepared model.

        Example:
            >>> quantizer = GraphQuantizer(model, config)
            >>> prepared_model = quantizer.prepare(example_inputs)
            >>> # For activation quantization, calibrate to improve accuracy:
            >>> with quantizer.calibration_mode():
            ...     for batch in calibration_dataloader:
            ...         prepared_model(batch)
            >>> finalized_model = quantizer.finalize()

        Raises:
            RuntimeError: If the model has not been prepared.
        """
        if model is not None:
            if not isinstance(model, torch.fx.GraphModule):
                raise TypeError("Provided model must be a torch.fx.GraphModule")
            self._model = model

        if not self._is_model_prepared(self._model):
            raise RuntimeError(
                "Model must be prepared before entering calibration mode. Call prepare() first."
            )

        # Enable observers; keep weight FQ on, disable activation FQ so observers
        # see the effect of quantized weights on activation ranges.
        self._model.apply(enable_observer)
        self._model.apply(enable_weight_fake_quant)
        self._model.apply(disable_activation_fake_quant)

        # Move model to eval mode and save original state
        with move_model_to_eval(self._model):
            try:
                yield
            finally:
                # Restore the state: disable observers, enable fake quantization
                self._model.apply(disable_observer)
                self._model.apply(enable_fake_quant)

    @contextmanager
    def training_mode(self, model: torch.fx.GraphModule | None = None):
        """
        Context manager for quantization-aware training (QAT) workflow.

        When entering this context, the model is configured for training with both
        observers and fake quantization enabled. This allows the model to:
        1. Set the model in training mode (model.training is set to True)
        2. Enable the observers and activate the fake quantization
        3. Using the observers, simulate quantization during forward/backward passes

        When exiting the context, the model state is restored to what it was before
        entering the training mode context (whether it was in eval mode or train mode).
        Observers are disabled but fake quantization is enabled.

        **When to use:**
        - For quantization-aware training (QAT) to fine-tune a prepared model
        - The prepared model from prepare() may have poor accuracy for weight-only
          quantization. Fine-tuning the model with the quantization enabled will help
          the weights adapt to the effects of quantization.
        - Upon calibrating an activation-quantized model, there wasn't a enough
          improvement in model accuracy. Fine-tuning the weights to adapt to the effect
          of activation (and weight) quantization can help recover the lost accuracy.

        Args:
            model: Optional model to setup for training.
                   If None, uses the internal prepared model.

        Example:
            >>> quantizer = GraphQuantizer(model, config)
            >>> prepared_model = quantizer.prepare(example_inputs)
            >>> # Fine-tune with quantization-aware training:
            >>> with quantizer.training_mode():
            ...     # Model is put in training mode
            ...     for epoch in range(num_epochs):
            ...         for batch in train_dataloader:
            ...             # Perform training step
            ...             optimizer.zero_grad()
            ...             loss = loss_fn(prepared_model(batch), targets)
            ...             loss.backward()
            ...             optimizer.step()
            ...
            >>> finalized_model = quantizer.finalize()

        Raises:
            RuntimeError: If the model has not been prepared.
            TypeError: If the provided model is not a torch.fx.GraphModule.
        """
        if model is not None:
            if not isinstance(model, torch.fx.GraphModule):
                raise TypeError("Provided model must be a torch.fx.GraphModule")
            self._model = model

        if not self._is_model_prepared(self._model):
            raise RuntimeError(
                "Model must be prepared before entering training mode. Call prepare() first."
            )

        # Configure model for training: enable both observers and fake quant
        self._model.apply(enable_observer)
        self._model.apply(enable_fake_quant)

        with move_model_to_train(self._model):
            try:
                yield
            finally:
                # Disable observers
                self._model.apply(disable_observer)
                self._model.apply(enable_fake_quant)

    def _get_fake_quantize_modules(
        self,
    ) -> Mapping[str, list[FakeQuantizeImplBase]]:
        """Map original module names to their fake quantize modules.

        Walks the FX graph to find FQ ``call_module`` nodes and resolves
        each one back to the original (pre-``torch.export``) module name
        via the ``nn_module_stack`` metadata on the FQ node's neighbor
        (consumer or producer) nodes.

        When an FQ module is shared by several modules (a tied weight, or a
        shared activation observer), the neighbors are ranked by
        ``self._node_priorities`` — the same per-node priority that decided
        the shared tensor's DTYPE field during annotation (see
        ``_AnnotationHandler.annotate``) — so the resolved owner matches the
        module whose config actually won for that tensor, rather than
        whichever consumer happens to appear first in graph order.

        Returns:
            Dict mapping original module name to the list of FQ module
            instances that were inserted for that module.
        """
        model = self._model
        modules = dict(model.named_modules(remove_duplicate=False))
        mapping: dict[str, list[FakeQuantizeImplBase]] = defaultdict(list)
        node_priorities = self._node_priorities
        unranked = len(node_priorities)

        for node in model.graph.nodes:
            if node.op != "call_module":
                continue
            fq_mod = modules.get(node.target)
            if not isinstance(fq_mod, FakeQuantizeImplBase):
                continue
            # Rank neighbors by annotation priority (lower = higher precedence);
            # neighbors with no recorded priority sort last but are still tried,
            # preserving the original users-then-args fallback order among them.
            neighbors = list(node.users) + list(node.args)
            ranked_neighbors = sorted(
                neighbors,
                key=lambda n: (
                    node_priorities.get(n, unranked) if isinstance(n, torch.fx.Node) else unranked
                ),
            )
            source = None
            for neighbor in ranked_neighbors:
                source = get_source_module_name(neighbor)
                if source is not None:
                    break
            if source is not None:
                mapping[source].append(fq_mod)

        return dict(mapping)

    @staticmethod
    def _postprocess_prepared_model(model: torch.fx.GraphModule) -> None:
        """Apply post-processing fixes after prepare_qat_pt2e.

        This method applies necessary corrections to the prepared model that address
        issues or limitations in TorchAO's prepare_qat_pt2e implementation.

        Args:
            model (torch.fx.GraphModule): The graph module after
                prepare_qat_pt2e().
        """
        # Fix dtype in Conv+BN decomposition for non-float32 models
        remove_conv_bn_zeros_like_dtype(model)

        # Channel-altering ops (flatten, reshape, transpose, etc.) share observers
        # with their inputs but invalidate axis semantics, so per-channel/per-block
        # granularity is mathematically incorrect. Force per-tensor.
        force_per_tensor_for_channel_altering_ops(model)

        _record_tensor_fqns_graph(model)

        # Apply weight axis defaults for per channel and per block quantization
        _apply_weight_axis_defaults(model)

        validate_activation_axes(model)

    @staticmethod
    def _remove_disabled_fake_quant_nodes(model: torch.fx.GraphModule) -> None:
        """Remove FakeQuantize nodes that were disabled during the forward pass."""
        modules = dict(model.named_modules(remove_duplicate=False))
        disabled_fq_nodes = set()
        for node in model.graph.nodes:
            if node.op == "call_module":
                mod = modules.get(str(node.target))
                if isinstance(mod, FakeQuantizeImplBase) and mod.is_disabled():
                    disabled_fq_nodes.add(node)
        if disabled_fq_nodes:
            warn_unquantized_tensors(len({modules[str(node.target)] for node in disabled_fq_nodes}))
            remove_fake_quant_nodes(model, disabled_fq_nodes)

    @staticmethod
    def _attach_preserved_attrs_to_model(
        model: torch.fx.GraphModule,
        preserved_attrs: dict[str, Any],
    ) -> None:
        if not preserved_attrs:
            return
        # Store preserved attributes in model.meta so they survive deepcopy
        model.meta[_USER_PRESERVED_ATTRIBUTES_KEY] = copy.deepcopy(preserved_attrs)
        # Set the preserved attributes on the model so users can access them
        # as they did before calling quantizer.prepare
        for attr_name, attr in preserved_attrs.items():
            setattr(model, attr_name, attr)

    @staticmethod
    def _post_conversion_process(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        """Apply post-conversion transformations after convert_pt2e().

        This function handles graph transformations that need to happen after
        quantization conversion but are backend-agnostic, such as:
        - Conv+BN folding

        Args:
            model: The model after convert_pt2e()

        Returns:
            The transformed model

        """
        # Apply conv+bn folding
        return fold_conv_bn_weights(model)


def _insert_fake_quantizers_with_handler(
    exported_model: torch.fx.GraphModule,
    model: torch.nn.Module,
    config: QuantizerConfig,
    op_identity: Callable[[torch.fx.Node], tuple[str, str | None] | None] | None = None,
    module_level_specs: bool = True,
) -> tuple[torch.fx.GraphModule, _AnnotationHandler]:
    kv_cache_quant_configs = config.kv_cache_quant_configs or {}
    handler = _AnnotationHandler(
        config.build_module_config_dict(model),
        GraphQuantizer._get_module_name_to_state_names_map(model),
        _build_module_alias_map(model)[0],
        extra_patterns=[_make_kv_cache_update_pattern(op) for op in kv_cache_quant_configs],
        kv_cache_quant_configs=config.kv_cache_quant_configs,
        op_identity=op_identity,
        module_level_specs=module_level_specs,
    )

    # torchao < 0.16.0 asserts annotated nodes have empty kwargs, so strip metadata kwargs from
    # non-aten nodes before preparing and restore them after.
    torchao_requires_empty_kwargs = not version_ge(torchao, "0.16.0")
    if torchao_requires_empty_kwargs:
        saved_kwargs = strip_non_aten_metadata_kwargs(exported_model.graph)
    try:
        prepared_model = prepare_qat_pt2e(exported_model, handler)
    except Exception as e:
        # Not type(e)(msg): exceptions such as pydantic's ValidationError take
        # other constructor arguments, and rebuilding one raises a TypeError.
        e.add_note("prepare_qat_pt2e call failed")
        raise
    if torchao_requires_empty_kwargs:
        restore_kwargs(prepared_model.graph, saved_kwargs)
    return prepared_model, handler


def insert_fake_quantizers(
    exported_model: torch.fx.GraphModule,
    model: torch.nn.Module,
    config: QuantizerConfig,
    op_identity: Callable[[torch.fx.Node], tuple[str, str | None] | None] | None = None,
    module_level_specs: bool = True,
) -> torch.fx.GraphModule:
    """Annotate an exported model with the graph-mode patterns and insert fake quantizers.

    The returned model is not calibrated.

    Args:
        exported_model (torch.fx.GraphModule): ``model`` exported with ``export_model``.
        model (torch.nn.Module): The model that was exported, used to resolve module configs,
            state names and module aliases.
        config (QuantizerConfig): The quantization config to annotate with.
        op_identity (Callable[[torch.fx.Node], tuple[str, str | None] | None] | None): Optional
            callable returning the op name and op type that ``op_name_config`` and
            ``op_type_config`` keys are matched against for a node, or None to keep the node's
            graph name and type.
        module_level_specs (bool): Whether to annotate module-level input, output and state
            specs.

    Returns:
        torch.fx.GraphModule: The model with fake quantizers inserted.
    """
    prepared_model, _ = _insert_fake_quantizers_with_handler(
        exported_model, model, config, op_identity, module_level_specs
    )
    return prepared_model
