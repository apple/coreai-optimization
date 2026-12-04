# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Export preparation utilities for quantized models.

This module provides functions to prepare PT2E-quantized models for different
backends (CoreML, CoreAI, Torch) by converting fake quantization operations to
backend-specific representations.
"""

import logging
import operator
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import NamedTuple

import torch
from torch.fx import Node

from coreai_opt._utils.export_utils import (
    clear_dense_tensor,
    prepare_mmap_dir,
    validate_coreml_compatibility,
)
from coreai_opt._utils.fx_utils import get_node_type, is_empty_tensor
from coreai_opt._utils.import_utils import lazy_import_coreai_torch
from coreai_opt._utils.metadata_utils import CompressionType, MILCompressionMetadata
from coreai_opt._utils.torch_utils import (
    is_float4_dtype,
    mmap_named_tensors,
    sanitize_module_name,
)
from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization._export_utils import (
    CacheUpdateExportHandler,
    CacheUpdateRead,
    CacheUpdateWrite,
    convert_dtype_for_torch_quantize,
    create_mil_act_quant_seq,
    extract_export_qparams,
    extract_quantization_params,
    fp4_block_axis_last_inverse_perm,
    get_activation_export_handler,
    get_cache_update_export_handler,
    move_fp4_block_axis_last,
    pack_fp4_to_float4tensor,
    select_export_qparams_by_formulation,
    validate_activation_export_supported,
    validate_fp4_export,
    validate_qformulation_for_mil_export,
)
from coreai_opt.quantization._graph._utils import (
    remove_fake_quant_module,
    resolve_attr,
)
from coreai_opt.quantization.config.quantization_config import ExecutionMode
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase

logger = logging.getLogger(__name__)

# Module name prefix for MIL activation quantization modules
MIL_ACT_QUANT_MODULE_PREFIX = "_mil_act_quant_"


def _get_module_from_node(
    node: Node, named_modules: dict[str, torch.nn.Module]
) -> torch.nn.Module | None:
    """
    If `node` refers to a call_module node, return the module, else None.
    """
    if node.op == "call_module":
        return named_modules.get(str(node.target))
    else:
        return None


def _collect_fake_quantize_nodes(
    model: torch.fx.GraphModule,
    modules: Mapping[str, torch.nn.Module] | None = None,
) -> list[tuple[Node, FakeQuantizeImplBase]]:
    """Collect all fake quantization nodes and their corresponding modules.

    Args:
        model (torch.fx.GraphModule): The graph module to search for fake
            quantization nodes.
        modules (Mapping[str, torch.nn.Module] | None): Optional pre-computed
            mapping of module names to modules. If None, will be computed from
            model.

    Returns:
        list[tuple[Node, FakeQuantizeImplBase]]: A list of
            (node, fake_quantize_module) pairs.

    """
    if modules is None:
        modules = dict(model.named_modules(remove_duplicate=False))

    fake_quant_nodes_and_modules = []
    for node in list(model.graph.nodes):
        if node.op == "call_module":
            mod = _get_module_from_node(node, modules)
            if isinstance(mod, FakeQuantizeImplBase):
                fake_quant_nodes_and_modules.append((node, mod))

    return fake_quant_nodes_and_modules


def _is_weight_fake_quant(node: Node, module: FakeQuantizeImplBase) -> bool:
    """Determine if a fake quantization node is for weight quantization.

    Weight quantization nodes have get_attr as their input (accessing model parameters),
    while activation quantization nodes have other operations as input.

    Args:
        node: The fake quantization node to check
        module: The fake quantization module to check

    Returns:
        True if this is a weight quantization node, False otherwise

    """
    input_node = node.args[0]
    return (
        module.quantization_target == CompressionTargetTensor.WEIGHT and input_node.op == "get_attr"
    )


def _get_fake_quant_input(fake_quant_node: Node) -> Node:
    """Get the input node from a fake quantization node.

    For any fake quantization node (weight or activation), the input is
    always the first argument.

    Args:
        fake_quant_node: The fake quantization node

    Returns:
        The input node

    """
    return fake_quant_node.args[0]


def _get_weight_input_names(
    fake_quant_node: Node,
    module: FakeQuantizeImplBase,
) -> tuple[str, str]:
    """Extract module name and parameter name from a weight quantization node.

    Args:
        fake_quant_node: The fake quantization node (must be weight quantization)
        module: The fake quantization module

    Returns:
        Tuple of (module_name, param_name)
        - module_name: e.g., "conv", "layer1.0", or "" for a root-module parameter
        - param_name: e.g., "weight", "bias"

    Raises:
        ValueError: If node is not a weight quantization node

    """
    if not _is_weight_fake_quant(fake_quant_node, module):
        msg = f"Node {fake_quant_node.name} is not a weight quantization node"
        raise ValueError(msg)

    input_node = _get_fake_quant_input(fake_quant_node)

    # Extract module and parameter name from target path
    # e.g., "conv.weight" -> ("conv", "weight")
    # e.g., "layer1.0.weight" -> ("layer1.0", "weight")
    # e.g., "weight" -> ("", "weight") for a parameter on the root module
    target_path = str(input_node.target)
    last_dot_idx = target_path.rfind(".")
    module_name = target_path[:last_dot_idx] if last_dot_idx != -1 else ""
    param_name = target_path[last_dot_idx + 1 :]

    return module_name, param_name


def _get_weight_module(
    modules: Mapping[str, torch.nn.Module],
    module_name: str,
) -> torch.nn.Module:
    """Get a module by name from the modules mapping.

    Args:
        modules: Mapping of module names to modules
        module_name: Dot-separated module name (e.g., "conv", "layer1.0")

    Returns:
        The module with the given name

    Raises:
        ValueError: If module not found

    """
    weight_module = modules.get(module_name)
    if weight_module is None:
        msg = f"Module {module_name} not found in model"
        raise ValueError(msg)

    return weight_module


def _register_quantization_buffers(
    model: torch.fx.GraphModule,
    base_name: str,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None = None,
    quantized_data: torch.Tensor | None = None,
    minval: torch.Tensor | None = None,
) -> dict[str, str | None]:
    """
    Register quantization parameter buffers in the model and return buffer names.

    Args:
        model: The graph module to register buffers in
        base_name: Base name for the buffers (e.g., parameter name)
        scale: Scale tensor to register
        zero_point: Optional zero_point tensor
        quantized_data: Optional quantized data tensor
        minval: Optional minval tensor (used by the MINVAL formulation)

    Returns:
        Dictionary with the created buffer names
    """
    buffer_names = {
        "scale": f"{base_name}_scale",
        "quantized_data": f"{base_name}_quantized",
        "zero_point": f"{base_name}_zero_point",
        "minval": f"{base_name}_minval",
    }

    model.register_buffer(buffer_names["scale"], scale)

    if zero_point is not None:
        model.register_buffer(buffer_names["zero_point"], zero_point)

    if quantized_data is not None:
        model.register_buffer(buffer_names["quantized_data"], quantized_data)

    if minval is not None:
        model.register_buffer(buffer_names["minval"], minval)

    return buffer_names


def _mmap_quantized_buffers(
    model: torch.fx.GraphModule,
    param_name: str,
    buffer_names: Iterable[str],
    mmap_dir: str | PathLike[str] | None,
    mmapped_params: set[str],
) -> None:
    """Move the quantized weight, scales and offsets to their own safetensors file and
    read them back mmap-backed. No-op when ``mmap_dir is None``.

    Args:
        model: The graph module owning the buffers.
        param_name: Mangled name of the dense weight, used as the file stem.
        buffer_names: Names of the buffers on ``model`` to remap.
        mmap_dir: Directory to write the safetensors file into, or None to skip.
        mmapped_params: Names already written, mutated in place.
    """
    if mmap_dir is None or param_name in mmapped_params:
        return
    mmap_named_tensors(model, Path(mmap_dir) / f"{param_name}.safetensors", buffer_names)
    mmapped_params.add(param_name)


def _process_mlir_weight_quantization(
    model: torch.fx.GraphModule,
    node: Node,
    fake_quant_mod: FakeQuantizeImplBase,
    mmap_dir: str | PathLike[str] | None,
    mmapped_params: set[str],
) -> None:
    """
    Process weight quantization by replacing fake quantization with MLIR operations.

    Args:
        model: The graph module being modified
        node: The fake quantization node to replace
        fake_quant_mod: The fake quantization module
        mmap_dir: If provided, the quantized weight is written to a safetensors file
            under this directory and re-read mmap-backed before returning.
        mmapped_params: Names already written to ``mmap_dir``, mutated in place.
    """

    def _import_coreai_custom_ops():
        import coreai_torch._compression.custom_layers  # noqa: PLC0415, F401
        from torch.ops import coreai  # noqa: PLC0415

        return coreai

    coreai = lazy_import_coreai_torch(_import_coreai_custom_ops)

    if not node.args:
        raise ValueError(f"Node {node} has no input arguments")

    input_node = node.args[0]
    if input_node.op != "get_attr":
        raise ValueError(f"Expected get_attr node for weight quantization, got {input_node.op}")

    # Extract and prepare quantization parameters
    scale, zero_point, minval = extract_quantization_params(fake_quant_mod)
    # Cast scale and minval to appropriate dtype for MLIR backend inference
    _compute_dtype_for_export = fake_quant_mod.qparams_calculator._compute_dtype_for_export
    scale = scale.to(dtype=_compute_dtype_for_export)
    if minval is not None:
        minval = minval.to(dtype=_compute_dtype_for_export)

    # Construct quantized weights
    dense_weight = resolve_attr(model, input_node.target).data
    quantized_data = fake_quant_mod.quantize(dense_weight, scale, zero_point, minval)

    # Drop one of the offsets so that the export
    # module / runtime selects the right dequant path.
    zero_point, minval = select_export_qparams_by_formulation(fake_quant_mod, zero_point, minval)

    # Convert to export dtypes for MLIR ops
    fp4_conv_layout = False
    if is_float4_dtype(fake_quant_mod.dtype):
        # Conv-style weights are blocked along input channels, which must be packed last.
        fp4_conv_layout = validate_fp4_export(fake_quant_mod, quantized_data) == 1
        if fp4_conv_layout:
            quantized_data = move_fp4_block_axis_last(quantized_data)
            scale = move_fp4_block_axis_last(scale)
        quantized_data = pack_fp4_to_float4tensor(quantized_data)
    if fake_quant_mod.qparams_calculator.scale_dtype == torch.float8_e8m0fnu:
        scale = scale.to(torch.float8_e8m0fnu)

    # Register buffers and get buffer names
    param_name = str(input_node.target).replace(".", "_")
    buffer_names = _register_quantization_buffers(
        model, param_name, scale, zero_point, quantized_data, minval
    )

    # Create graph nodes and replace fake quantization
    with model.graph.inserting_before(node):
        quantized_data_node = model.graph.get_attr(buffer_names["quantized_data"])
        scale_node = model.graph.get_attr(buffer_names["scale"])

        if zero_point is not None:
            zp_node = model.graph.get_attr(buffer_names["zero_point"])
        else:
            zp_node = None

        if minval is not None:
            minval_node = model.graph.get_attr(buffer_names["minval"])
        else:
            minval_node = None

        # Pass input_dtype for integer quantization
        # needed for determining n_bits for subbyte (eg. int4) quantization
        input_dtype = fake_quant_mod.dtype if not fake_quant_mod.dtype.is_floating_point else None
        args = (quantized_data_node, scale_node, zp_node, minval_node, input_dtype)

        kwargs = {}
        if fake_quant_mod.qparams_calculator.scale_dtype == torch.float8_e8m0fnu:
            kwargs["output_dtype"] = _compute_dtype_for_export

        new_node = model.graph.call_function(coreai.constexpr_blockwise_shift_scale, args, kwargs)
        if fp4_conv_layout:
            new_node = model.graph.call_function(
                torch.ops.aten.permute.default,
                (new_node, fp4_block_axis_last_inverse_perm(dense_weight.ndim)),
            )
        node.replace_all_uses_with(new_node)

    model.graph.erase_node(node)
    remove_fake_quant_module(model, node)

    # mmap quantized weights, scales and offsets
    mmap_buffer_names = [buffer_names["quantized_data"], buffer_names["scale"]]
    if zero_point is not None:
        mmap_buffer_names.append(buffer_names["zero_point"])
    if minval is not None:
        mmap_buffer_names.append(buffer_names["minval"])
    _mmap_quantized_buffers(model, param_name, mmap_buffer_names, mmap_dir, mmapped_params)


def _process_mlir_activation_quantization(
    model: torch.fx.GraphModule,
    node: Node,
    fake_quant_mod: FakeQuantizeImplBase,
) -> None:
    """
    Process activation quantization by replacing fake quantization with MLIR operations.

    Args:
        model: The graph module being modified
        node: The fake quantization node to replace
        fake_quant_mod: The fake quantization module
    """
    # A registered handler owns this granularity end to end, including its own
    # dtype and shape validation.
    handler = get_activation_export_handler(fake_quant_mod.granularity, ExecutionMode.GRAPH)
    if handler is not None:
        handler(model, node, fake_quant_mod)  # type: ignore[call-arg]
        return

    validate_activation_export_supported(fake_quant_mod)

    def _import_coreai_custom_ops():
        import coreai_torch._compression.custom_layers  # noqa: PLC0415, F401
        from torch.ops import coreai  # noqa: PLC0415

        return coreai

    coreai = lazy_import_coreai_torch(_import_coreai_custom_ops)

    if not node.args:
        raise ValueError(f"Node {node} has no input arguments")

    scale, zero_point, minval = extract_export_qparams(fake_quant_mod)

    # Register buffers and get buffer names
    base_name = node.name.replace(".", "_")
    buffer_names = _register_quantization_buffers(
        model, base_name, scale, zero_point, minval=minval
    )

    # Use non-negative axis for export (None for per-tensor)
    axis = fake_quant_mod.qparams_calculator._resolved_axis
    output_dtype = fake_quant_mod.qparams_calculator._compute_dtype_for_export

    # Create graph nodes and replace fake quantization
    with model.graph.inserting_before(node):
        scale_node = model.graph.get_attr(buffer_names["scale"])

        zp_node = None
        if zero_point is not None:
            zp_node = model.graph.get_attr(buffer_names["zero_point"])

        minval_node = None
        if minval is not None:
            minval_node = model.graph.get_attr(buffer_names["minval"])

        # coreai.quantize(input, scale, output_dtype, zero_point=, minval=, axis=)
        quant_args = (node.args[0], scale_node, fake_quant_mod.dtype)
        quant_kwargs = {}
        if zp_node is not None:
            quant_kwargs["zero_point"] = zp_node
        if minval_node is not None:
            quant_kwargs["minval"] = minval_node
        if axis is not None:
            quant_kwargs["axis"] = axis
        quantize_node = model.graph.call_function(coreai.quantize, quant_args, quant_kwargs)

        # coreai.dequantize(input, scale, zero_point=, minval=, axis=, input_dtype=, output_dtype=)
        dequant_args = (quantize_node, scale_node)
        dequant_kwargs = {"output_dtype": output_dtype}
        if zp_node is not None:
            # output = scale * (input - zero_point)
            dequant_kwargs["zero_point"] = zp_node
        if minval_node is not None:
            # output = scale * (input - q_min) + minval
            dequant_kwargs["minval"] = minval_node

        # input_dtype is needed for determining n_bits for subbyte (e.g. int4) quantization
        # and for deriving q_min in the MINVAL formulation.
        if not fake_quant_mod.dtype.is_floating_point:
            dequant_kwargs["input_dtype"] = fake_quant_mod.dtype
        if axis is not None:
            dequant_kwargs["axis"] = axis
        dequantize_node = model.graph.call_function(coreai.dequantize, dequant_args, dequant_kwargs)

        node.replace_all_uses_with(dequantize_node)

    model.graph.erase_node(node)
    remove_fake_quant_module(model, node)


def _process_mil_weight_quantization(
    model: torch.fx.GraphModule,
    fake_quant_node: Node,
    fake_quant_mod: FakeQuantizeImplBase,
    modules: Mapping[str, torch.nn.Module],
) -> None:
    """Process a single weight quantization node for MIL export.

    Extracts quantization metadata, registers it as buffers, and removes the fake
    quantization node from the graph.

    Args:
        model: The graph module being modified
        fake_quant_node: The fake quantization node to process
        fake_quant_mod: The fake quantization module
        modules: Mapping of module names to modules

    """
    validate_qformulation_for_mil_export(fake_quant_mod)
    # Extract quantization parameters
    scale, zero_point, _ = extract_quantization_params(fake_quant_mod)
    module_name, param_name = _get_weight_input_names(fake_quant_node, fake_quant_mod)

    # Get the module that owns the weight parameter
    weight_module: torch.nn.Module = _get_weight_module(modules, module_name)

    # Create and register metadata
    metadata = MILCompressionMetadata(
        param_name=param_name,
        compression_type=CompressionType.QUANTIZATION,
        quantization_n_bits=fake_quant_mod.n_bits,
        quantization_scale=scale,
        zero_point=zero_point,
    )
    metadata.register(weight_module)

    # Replace weight data with fake-quantized version so the model produces
    # quantization-aware outputs when run as a PyTorch model.
    input_node = fake_quant_node.args[0]
    weight_param = resolve_attr(model, input_node.target)
    with torch.no_grad():
        weight_param.data = fake_quant_mod(weight_param.data)

    # Bypass FakeQuantize node — the get_attr now yields fake-quantized weights
    fake_quant_node.replace_all_uses_with(input_node)
    model.graph.erase_node(fake_quant_node)

    # Remove the FakeQuantize module from the model
    remove_fake_quant_module(model, fake_quant_node)


def _process_mil_activation_quantization(
    model: torch.fx.GraphModule,
    fake_quant_node: Node,
    fake_quant_mod: FakeQuantizeImplBase,
) -> None:
    """Process activation quantization node for MIL export.

    Converts activation FakeQuantize modules to Sequential modules containing
    quantize and dequantize operations that CoreMLTools can understand.
    Buffers are stored inside the modules. By the time this runs, CoreML
    export compatibility has already been validated, so only per-tensor
    activation granularity ever reaches here.

    Args:
        model: The graph module being modified
        fake_quant_node: The fake quantization node to process
        fake_quant_mod: The fake quantization module

    """
    validate_qformulation_for_mil_export(fake_quant_mod)

    scale, zero_point, _ = extract_quantization_params(fake_quant_mod)
    converted_dtype, converted_zero_point = convert_dtype_for_torch_quantize(
        fake_quant_mod.dtype,
        zero_point,
    )

    # Use non-negative axis for export (None for per-tensor)
    axis = fake_quant_mod.qparams_calculator._resolved_axis

    sequential_module = create_mil_act_quant_seq(
        scale=scale,
        zero_point=converted_zero_point,
        dtype=converted_dtype,
        axis=axis,
    )

    # Add Sequential module to the model
    module_name = f"{MIL_ACT_QUANT_MODULE_PREFIX}{sanitize_module_name(fake_quant_node.name)}"
    model.add_module(module_name, sequential_module)

    # Replace fake quant node with call_module to the Sequential
    input_node = _get_fake_quant_input(fake_quant_node)
    with model.graph.inserting_before(fake_quant_node):
        replacement_node = model.graph.call_module(module_name, args=(input_node,))

    fake_quant_node.replace_all_uses_with(replacement_node)
    model.graph.erase_node(fake_quant_node)
    remove_fake_quant_module(model, fake_quant_node)


def prepare_for_mil_export(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Register compression metadata as buffers for CoreML export.

    This function processes all fake quantization nodes in the model:
    - Weight quantization: Registers metadata as _COREML_/* buffers and removes nodes
    - Activation quantization: Replaces with Sequential(quantize, dequantize) modules

    Weight quantization metadata is registered in the module._COREML_/* format that
    CoreMLTools converter expects. The fake quantization nodes are removed since
    CoreMLTools reads metadata and performs quantization during conversion.

    Activation quantization is handled by creating Sequential modules containing
    separate quantize and dequantize operations. Quantization parameters (scale,
    zero_point) are stored as buffers inside the quantize module.

    IMPORTANT: This function modifies the model in place. The input model's graph
    and state_dict will be modified by adding metadata buffers, adding activation
    modules, and removing fake quantization nodes.

    Args:
        model: The quantized GraphModule containing fake quantization nodes.
            This model will be modified in place.

    Returns:
        The same GraphModule instance with compression metadata registered and
        fake quantization nodes replaced.

    Raises:
        TypeError: If model is not a torch.fx.GraphModule or metadata value
            cannot be converted to tensor
        ValueError: If model contains no fake quantization nodes or
            node processing fails

    """
    if not isinstance(model, torch.fx.GraphModule):
        msg = "Model must be a torch.fx.GraphModule"
        raise TypeError(msg)

    # Create modules dict once to avoid redundant computation
    modules: dict[str, torch.nn.Module] = dict(
        model.named_modules(remove_duplicate=False),
    )

    fake_quant_nodes = _collect_fake_quantize_nodes(model, modules)
    if not fake_quant_nodes:
        msg = "Model contains no fake quantization nodes"
        raise ValueError(msg)

    # Fail fast if model is not coreml-exportable
    for fake_quant_node, fake_quant_mod in fake_quant_nodes:
        node_id = str(fake_quant_node.target)
        if _is_weight_fake_quant(fake_quant_node, fake_quant_mod):
            validate_coreml_compatibility(
                CompressionTargetTensor.WEIGHT,
                fake_quant_mod.dtype,
                f"weight quantizer '{node_id}'",
            )
        else:
            validate_coreml_compatibility(
                CompressionTargetTensor.ACTIVATION,
                fake_quant_mod.dtype,
                f"activation quantizer '{node_id}'",
                fake_quant_mod.granularity,
            )

    # Process all fake quantization nodes
    for fake_quant_node, fake_quant_mod in fake_quant_nodes:
        if _is_weight_fake_quant(fake_quant_node, fake_quant_mod):
            # Process weight quantization - register metadata
            _process_mil_weight_quantization(
                model,
                fake_quant_node,
                fake_quant_mod,
                modules,
            )
        else:
            # Process activation quantization - convert to supported ops
            _process_mil_activation_quantization(
                model,
                fake_quant_node,
                fake_quant_mod,
            )

    # Register metadata version
    MILCompressionMetadata.register_version(model)

    model.graph.eliminate_dead_code()
    model.recompile()

    return model


def prepare_for_torch_inference(model: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Fold weight fake quantization into dense weights for fast torch inference.

    Each weight read through a fake quantization node is replaced by its
    fake-quantized value, and the node and its module are removed. Activation
    fake quantization is kept.

    Args:
        model (torch.fx.GraphModule): The quantized GraphModule. Modified in place.

    Returns:
        torch.fx.GraphModule: The same GraphModule with weight fake quantization folded.

    Raises:
        TypeError: If model is not a torch.fx.GraphModule.
    """
    if not isinstance(model, torch.fx.GraphModule):
        raise TypeError("Model must be a torch.fx.GraphModule")

    for node, fake_quant_mod in _collect_fake_quantize_nodes(model):
        if not _is_weight_fake_quant(node, fake_quant_mod):
            continue

        weight_node = _get_fake_quant_input(node)
        if len(weight_node.users) > 1:
            logger.warning(
                "Weight %r is also read directly by the graph; "
                "keeping its fake quantization instead of folding it.",
                weight_node.target,
            )
            continue

        dense_weight = resolve_attr(model, str(weight_node.target))
        with torch.no_grad():
            dense_weight.data = fake_quant_mod(dense_weight.data)

        node.replace_all_uses_with(weight_node)
        model.graph.erase_node(node)
        remove_fake_quant_module(model, node)

    model.graph.eliminate_dead_code()
    model.recompile()

    return model


def _release_unused_dense_weights(
    model: torch.fx.GraphModule,
    dense_weight_targets: Iterable[str],
) -> None:
    """Free the storage of dense weights the graph no longer reads.

    For each target in ``dense_weight_targets``, replace the tensor with an
    empty placeholder, if and only if, it is not used in the ``model`` graph anymore.

    Note: This must be called after :meth:`torch.fx.Graph.eliminate_dead_code`,
    otherwise the dense weight ``get_attr`` nodes are still live in the graph.

    Args:
        model: The graph module whose dense weights should be released.
        dense_weight_targets: ``get_attr`` targets of the dense weights that were
            quantized and collected before the nodes reading them were erased.
    """
    live_get_attr_node_target_names = {
        str(node.target) for node in model.graph.nodes if node.op == "get_attr"
    }
    for target in dense_weight_targets:
        if target in live_get_attr_node_target_names:
            continue
        clear_dense_tensor(model, target)


def prepare_for_mlir_export(
    model: torch.fx.GraphModule,
    mmap_dir: str | PathLike[str] | None = None,
) -> torch.fx.GraphModule:
    """
    Prepare a quantized PyTorch model for Core AI export by replacing fake quantization
    with quantization custom ops.

    This function processes all fake quantization nodes in the model and replaces them
    with appropriate quantization operations:
    - Weight quantization: Uses constexpr_blockwise_shift_scale op with
                           pre-quantized weights
    - Activation quantization: Uses quantize/dequantize operation pairs

    Args:
        model: The quantized GraphModule containing fake quantization nodes
        mmap_dir: If provided, each quantized weight and its scales/offsets are
            written to safetensor files under this directory and re-read mmap-backed
            as soon as it is produced.

    Returns:
        The modified GraphModule with quantization operations

    Raises:
        ImportError: If coreai-torch package is not installed (required for MLIR export)
        FileExistsError: If ``mmap_dir`` exists and is non-empty.
        NotADirectoryError: If ``mmap_dir`` exists and is not a directory.
    """
    prepare_mmap_dir(mmap_dir)

    # Lazy import: coreai_torch is required for MLIR export (registers torch.ops.coreai)
    def _import_coreai_torch():
        import coreai_torch._compression.custom_layers  # noqa: PLC0415, F401

    lazy_import_coreai_torch(_import_coreai_torch)

    if not isinstance(model, torch.fx.GraphModule):
        raise TypeError("Model must be a torch.fx.GraphModule")

    fake_quant_nodes = _collect_fake_quantize_nodes(model)
    if not fake_quant_nodes:
        raise ValueError("Model contains no fake quantization nodes to convert")

    mmapped_params: set[str] = set()
    dense_weight_targets: list[str] = []
    for node, fake_quant_mod in fake_quant_nodes:
        try:
            # Process based on quantization type
            if _is_weight_fake_quant(node, fake_quant_mod):
                # Record dense weight node names to be (potentially) cleared
                dense_weight_targets.append(str(_get_fake_quant_input(node).target))
                _process_mlir_weight_quantization(
                    model, node, fake_quant_mod, mmap_dir, mmapped_params
                )
            else:
                _process_mlir_activation_quantization(model, node, fake_quant_mod)
        except Exception as e:
            raise RuntimeError(f"Failed to process fake quantization node {node.name}: {e}") from e

    model.graph.eliminate_dead_code()
    _release_unused_dense_weights(model, dense_weight_targets)
    model.recompile()

    return model


class _SlotKey(NamedTuple):
    """The cache slot a cache op reads and writes."""

    cache: Node  # The cache-state placeholder.
    args: tuple[object, ...]  # The op's non-tensor args (e.g. ``layer_idx``); select the slot.


class _WriterDequant(NamedTuple):
    """How the op writing a slot dequantizes it, reused for read-only fetches of that slot."""

    args: tuple  # ``coreai.dequantize`` args after the input (the scale).
    kwargs: dict  # ``coreai.dequantize`` kwargs (zero point, dtypes).
    quantized_dtype: torch.dtype


class _Writer(NamedTuple):
    """A cache op writing a quantized update into its slot."""

    op: Node
    dequantize: Node  # The ``coreai.dequantize`` on the op's update input.
    params: _WriterDequant


class _Reader(NamedTuple):
    """A cache op reading its slot with an empty update (a read-only fetch)."""

    op: Node
    empty_update: Node
    slot: _SlotKey


class _HandledSlot(NamedTuple):
    """A slot whose write a cache-update export handler owns."""

    handler: CacheUpdateExportHandler
    write: CacheUpdateWrite
    reads: list[CacheUpdateRead]  # Its read-only fetches, filled in pass 2.


def _run_cache_update_export_handler(
    model: torch.fx.GraphModule, slot: _HandledSlot, quant_input_idx: int
) -> None:
    """Call ``slot``'s handler and check it rewrote the write and every read it was given.

    A handler stores the cache quantized, so each cache op it owns must stop consuming
    its original update: the write's quantize-dequantized update and each read's empty
    update. One left in place would mean a float cache, or an empty update whose dtype
    no longer matches the retyped cache.
    """
    name = getattr(slot.handler, "__qualname__", repr(slot.handler))
    try:
        slot.handler(model, slot.write, slot.reads, quant_input_idx)
    except Exception as e:
        # A note, not a wrapper: the handler's own exception type is part of its contract
        # (e.g. NotImplementedError for an unsupported configuration).
        e.add_note(f"Raised by cache-update export handler {name} on {slot.write.op.name}.")
        raise

    left = [
        op.name
        for op, update in [(slot.write.op, slot.write.update)]
        + [(read.op, read.empty_update) for read in slot.reads]
        if update in op.all_input_nodes
    ]
    if left:
        raise RuntimeError(
            f"Cache-update export handler {name} returned without rewriting {left}: each "
            "still consumes its original update, so the cache would not be stored quantized."
        )


def _move_cache_dequant_to_output(
    model: torch.fx.GraphModule,
    op_type: str,
    quant_input_idx: int,
) -> torch.fx.GraphModule:
    """Relocate the dequantize on a cache-update op's input edge to its output edge.

    Run after :func:`prepare_for_mlir_export`. The fake-quant graph

        update -> coreai.quantize -> coreai.dequantize -> cache_op(x, dq, ...) -> consumer

    is rewritten in-place to

        update -> coreai.quantize -> cache_op(x, q, ...) -> coreai.dequantize -> consumer

    The cache state's dtype (placeholder ``meta['val']`` and op ``meta['val']``) is
    also retyped to the quantized dtype.

    A cache op whose update input is empty (zero-size) is a read-only fetch, e.g. a
    KV-shared layer reading the slot another layer writes. Prepare leaves its empty
    update unquantized, so there is no quantize/dequantize to move; instead its empty
    update is replaced by one in the quantized dtype and its output gets a dequantize
    with the params of the op writing the same slot. A writer and its readers share
    their non-tensor args (e.g. ``layer_idx``), which identify the slot. The cache ops
    are classified before any is rewritten, so a reader may come before its writer.

    A writer whose update is produced by an op with a registered cache-update export
    handler (see :func:`register_cache_update_export_handler`) is not relocated here:
    the handler is called once per such slot, with its write and the read-only fetches
    of it, and rewrites them itself. This is the extension point for quantizations whose
    qparams vary per update and so must be stored alongside the cache.

    Precondition: the cache op must commute with quantize/dequantize — i.e.
    a pure data-movement op (slicing, narrowing, copy). Arithmetic on cached
    values would silently produce a numerically wrong model.

    Args:
        model: GraphModule already processed by :func:`prepare_for_mlir_export`.
        op_type: Short op-type name as returned by ``get_node_type``
        quant_input_idx: Index of the op input that the prepare-side spec annotated.

    Returns:
        The mutated GraphModule.

    Raises:
        NotImplementedError: If the op has ``getitem`` consumers (multi-output ops
            are not supported), or the cache state cannot be located as a single
            placeholder among the op's args.
        RuntimeError: If the expected ``coreai.quantize`` -> ``coreai.dequantize``
            chain is not present on a writing op's input edge, a read-only fetch's
            slot has no quantized writer, two quantized ops write the same slot, or a
            cache-update export handler fails or leaves an op it owns unrewritten.
    """

    def _import_coreai_custom_ops():
        import coreai_torch._compression.custom_layers  # noqa: PLC0415, F401
        from torch.ops import coreai  # noqa: PLC0415

        return coreai

    coreai = lazy_import_coreai_torch(_import_coreai_custom_ops)

    def _cache_placeholder(op_node: Node) -> Node:
        cache_placeholders = [
            a for a in op_node.args if isinstance(a, Node) and a.op == "placeholder"
        ]
        if len(cache_placeholders) != 1:
            raise NotImplementedError(
                f"Expected exactly one placeholder among {op_node.name}'s args; "
                f"found {len(cache_placeholders)}. Cannot determine which input "
                "is the cache state."
            )
        return cache_placeholders[0]

    def _slot_key(op_node: Node) -> _SlotKey:
        return _SlotKey(
            _cache_placeholder(op_node),
            tuple(a for a in op_node.args if not isinstance(a, Node)),
        )

    def _dequantize_output(op_node: Node, dequant: _WriterDequant) -> None:
        original_consumers = list(op_node.users)
        with model.graph.inserting_after(op_node):
            new_dq = model.graph.call_function(
                coreai.dequantize, (op_node, *dequant.args), dequant.kwargs
            )
        # new_dq outputs the original compute dtype — which is what
        # op_node.meta["val"] still holds at this point. Clone so any later
        # in-place mutation of one meta["val"] doesn't bleed into the other.
        if "val" in op_node.meta:
            new_dq.meta["val"] = op_node.meta["val"].clone()
            op_node.meta["val"] = op_node.meta["val"].to(dequant.quantized_dtype)
        for consumer in original_consumers:
            consumer.replace_input_with(op_node, new_dq)

    def _rewrite_writer(op_node: Node, dq_node: Node, dequant: _WriterDequant) -> None:
        op_node.replace_input_with(dq_node, dq_node.args[0])
        _dequantize_output(op_node, dequant)
        cache_placeholder = _cache_placeholder(op_node)
        if "val" in cache_placeholder.meta:
            cache_placeholder.meta["val"] = cache_placeholder.meta["val"].to(
                dequant.quantized_dtype
            )

    def _rewrite_read_only_fetch(
        op_node: Node, empty_update: Node, dequant: _WriterDequant
    ) -> None:
        # The cache is now in the quantized dtype; the empty update must match it.
        # Build it directly in that dtype (keeping its shape and device): casting or
        # reshaping a zero-size quantized tensor fails to lower. Contiguous, because the
        # default preserve_format decomposes to aten.empty_permuted, which does not lower.
        with model.graph.inserting_before(op_node):
            new_update = model.graph.call_function(
                torch.ops.aten.empty_like.default,
                (empty_update,),
                {"dtype": dequant.quantized_dtype, "memory_format": torch.contiguous_format},
            )
        new_update.meta["val"] = empty_update.meta["val"].to(dequant.quantized_dtype)
        op_node.replace_input_with(empty_update, new_update)
        _dequantize_output(op_node, _params_read_before(op_node, dequant))

    def _params_read_before(op_node: Node, dequant: _WriterDequant) -> _WriterDequant:
        """``dequant`` with its ``get_attr`` params read again ahead of ``op_node``.

        The writer's params are read next to the writer, which a reader may precede; a
        ``get_attr`` only reads a buffer, so reading it again is free of side effects.
        """

        def read_before(arg: object) -> object:
            if not (isinstance(arg, Node) and arg.op == "get_attr"):
                return arg
            with model.graph.inserting_before(op_node):
                node = model.graph.get_attr(arg.target)
            node.meta = dict(arg.meta)
            return node

        return dequant._replace(
            args=tuple(read_before(a) for a in dequant.args),
            kwargs={k: read_before(v) for k, v in dequant.kwargs.items()},
        )

    # Pass 1: classify every cache op as a writer or a read-only fetch, and record the
    # dequantize params of each slot's writer. A writer whose update comes from an op with
    # a registered cache-update export handler is set aside for that handler instead.
    writers: dict[_SlotKey, _Writer] = {}
    handled: dict[_SlotKey, _HandledSlot] = {}
    readers: list[_Reader] = []
    for op_node in model.graph.nodes:
        if op_node.op != "call_function":
            continue
        if get_node_type(op_node, warn_on_failure=False) != op_type:
            continue

        if len(op_node.all_input_nodes) <= quant_input_idx:
            raise RuntimeError(
                f"Op {op_node.name} has {len(op_node.all_input_nodes)} input nodes; "
                f"quant_input_idx={quant_input_idx} is out of range."
            )

        getitem_users = [
            u for u in op_node.users if u.op == "call_function" and u.target is operator.getitem
        ]
        if getitem_users:
            raise NotImplementedError(
                f"Op {op_node.name} has getitem consumers "
                f"({[u.name for u in getitem_users]}), indicating a multi-output op. "
                "Relocation for multi-output cache ops is not implemented yet."
            )

        dq_node = op_node.all_input_nodes[quant_input_idx]
        key = _slot_key(op_node)
        handler = get_cache_update_export_handler(dq_node)
        is_dequantize = dq_node.target is coreai.dequantize
        if handler is None and not is_dequantize and is_empty_tensor(dq_node):
            readers.append(_Reader(op_node, dq_node, key))
            continue
        if key in writers or key in handled:
            raise RuntimeError(
                f"Two quantized {op_type} ops write slot {key.args} of {key.cache.name}; "
                "cannot tell which one's params a read-only fetch of that slot should use."
            )
        if handler is not None:
            handled[key] = _HandledSlot(handler, CacheUpdateWrite(op_node, dq_node), [])
            continue
        if not is_dequantize:
            raise RuntimeError(
                f"Expected coreai.dequantize on input {quant_input_idx} of "
                f"{op_node.name}, found {dq_node!r} "
                f"(target={getattr(dq_node, 'target', None)!r}), and no cache-update "
                "export handler is registered for that op. Handlers are looked up by "
                "the op producing the update directly, not through ops in between "
                "(e.g. getitem or view)."
            )
        q_node = dq_node.args[0]
        if not (isinstance(q_node, Node) and q_node.target is coreai.quantize):
            raise RuntimeError(
                f"Expected coreai.quantize feeding {dq_node.name}, found {q_node!r}."
            )

        quantized_dtype = q_node.args[2]
        if not isinstance(quantized_dtype, torch.dtype):
            raise RuntimeError(
                f"Expected coreai.quantize's dtype arg (args[2]) to be a torch.dtype; "
                f"got {type(quantized_dtype).__name__}: {quantized_dtype!r}."
            )

        dequant = _WriterDequant(dq_node.args[1:], dict(dq_node.kwargs), quantized_dtype)
        writers[key] = _Writer(op_node, dq_node, dequant)

    # Pass 2: rewrite. Every writer is known by now, so a reader may precede its writer.
    for writer in writers.values():
        _rewrite_writer(writer.op, writer.dequantize, writer.params)
    for reader in readers:
        if reader.slot in handled:
            handled[reader.slot].reads.append(CacheUpdateRead(reader.op, reader.empty_update))
            continue
        if reader.slot not in writers:
            raise RuntimeError(
                f"{reader.op.name} is a read-only fetch of slot {reader.slot.args}, but no "
                f"quantized {op_type} op writes that slot; its output cannot be dequantized."
            )
        _rewrite_read_only_fetch(reader.op, reader.empty_update, writers[reader.slot].params)
    for slot in handled.values():
        _run_cache_update_export_handler(model, slot, quant_input_idx)

    if not writers and not handled and not readers:
        raise RuntimeError(
            f"_move_cache_dequant_to_output found no nodes matching {op_type!r}; "
            "the dequantize was not relocated to the cache-op output and the "
            "cache buffer was not retyped — the deployed model will not have "
            "stored cache quantization. The op was present at prepare time, so "
            "this likely indicates a graph mutation between prepare and finalize."
        )

    model.graph.eliminate_dead_code()
    model.recompile()
    return model
