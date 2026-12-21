# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Shared utilities for quantization export preparation.

This module provides common utilities used across different execution modes (graph, eager) and
export formats (MIL, MLIR).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import nn

from coreai_opt._utils.torch_utils import is_float4_dtype
from coreai_opt.common import ExportBackend
from coreai_opt.config.spec import CompressionTargetTensor
from coreai_opt.quantization.config.quantization_config import ExecutionMode
from coreai_opt.quantization.spec.fake_quantize import FakeQuantizeImplBase
from coreai_opt.quantization.spec.granularity import (
    PerBlockGranularity,
    PerTensorGranularity,
    QuantizationGranularity,
)

from .spec.qformulation import QuantizationFormulation

# Default zero point values for different dtypes
_DEFAULT_UINT8_ZERO_POINT = 128
_DEFAULT_INT8_ZERO_POINT = 0
_FP4_EXPORT_BLOCK_SIZE = 32


class _MILActivationQuantizeModule(nn.Module):
    """Activation quantize module for MIL export.

    Applies torch.quantize_per_tensor or torch.quantize_per_channel depending
    on whether axis is provided. Scale and zero_point are stored as
    non-trainable persistent buffers.

    Buffers:
        scale: Scale tensor for quantization (scalar for per-tensor, 1D for per-channel)
        zero_point: Zero point tensor for quantization

    Attributes:
        dtype: Quantized dtype (torch.qint8 or torch.quint8)
        axis: Channel axis for per-channel quantization, or None for per-tensor

    """

    scale: torch.Tensor
    zero_point: torch.Tensor
    dtype: torch.dtype
    axis: int | None

    def __init__(
        self,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
        dtype: torch.dtype,
        axis: int | None = None,
    ) -> None:
        super().__init__()
        # For per-channel, scale/zero_point must be 1D tensors
        # https://docs.pytorch.org/docs/stable/generated/torch.quantize_per_channel.html
        if axis is not None:
            # Squeeze to 1D for per-channel quantization
            scale = scale.flatten()
            zero_point = zero_point.flatten()
        self.register_buffer("scale", scale.detach().clone())
        self.register_buffer("zero_point", zero_point.detach().clone())
        self.dtype = dtype
        self.axis = axis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize input tensor.

        Args:
            x: Input tensor

        Returns:
            Quantized tensor

        """
        if self.axis is not None:
            return torch.quantize_per_channel(x, self.scale, self.zero_point, self.axis, self.dtype)
        return torch.quantize_per_tensor(x, self.scale, self.zero_point, self.dtype)


class _MILActivationDequantizeModule(nn.Module):
    """Activation dequantize module for MIL export.

    Applies .dequantize() to dequantize activations.

    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dequantize input tensor.

        Args:
            x: Quantized tensor

        Returns:
            Dequantized float tensor

        """
        return x.dequantize()


def create_mil_act_quant_seq(
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    dtype: torch.dtype,
    axis: int | None = None,
) -> nn.Sequential:
    """Create Sequential module with quantize and dequantize operations for MIL.

    Args:
        scale: Scale tensor for quantization
        zero_point: Zero point tensor for quantization
        dtype: Quantized dtype (torch.qint8 or torch.quint8)
        axis: Channel axis for per-channel quantization, or None for per-tensor

    Returns:
        Sequential module containing quantize and dequantize operations

    """
    return nn.Sequential(
        OrderedDict(
            [
                (
                    "quantize",
                    _MILActivationQuantizeModule(
                        scale=scale,
                        zero_point=zero_point,
                        dtype=dtype,
                        axis=axis,
                    ),
                ),
                ("dequantize", _MILActivationDequantizeModule()),
            ]
        )
    )


def canonicalize_qparam_shape(
    qparam: torch.Tensor, granularity: QuantizationGranularity
) -> torch.Tensor:
    """Canonicalize quantization parameter to 0-D (per-tensor) or 1-D (per-channel).

    MLIR custom ops accept scale/zero_point tensors that are 0-D, 1-D, or
    whose rank matches the input tensor rank. Shared observers may produce
    higher-rank scales (e.g. ``[1,1,1,1]`` for per-tensor on a 4-D tensor) that
    don't match the rank of the actual input after reshape/flatten ops. This function squeezes
    them to canonical 0-D or 1-D shapes that are valid regardless of input rank.

    Args:
        qparam (torch.Tensor): Scale or zero_point tensor.
        granularity (QuantizationGranularity): Quantization granularity.

    Returns:
        torch.Tensor: 0-D scalar if per-tensor, 1-D if per-channel.

    Raises:
        ValueError: If granularity is per-block (multi-dimensional scales
            cannot be canonicalized to 0-D or 1-D).

    """
    if isinstance(granularity, PerBlockGranularity):
        msg = "Per-block granularity cannot be canonicalized to 0-D or 1-D."
        raise ValueError(msg)

    if isinstance(granularity, PerTensorGranularity):
        return qparam.squeeze()
    return qparam.flatten()


def extract_quantization_params(
    fake_quant_mod: FakeQuantizeImplBase,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Extract and prepare quantization parameters from fake quantization module.

    Args:
        fake_quant_mod: The fake quantization module

    Returns:
        Tuple of (scale, zero_point, minval) tensors.

    """
    scale, zero_point, minval = fake_quant_mod.calculate_qparams()

    if zero_point is not None:
        zero_point = zero_point.to(fake_quant_mod.target_dtype)

    return scale, zero_point, minval


def select_export_qparams_by_formulation(
    fake_quant_mod: FakeQuantizeImplBase,
    zero_point: torch.Tensor | None,
    minval: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Pick which of ``(zero_point, minval)`` the export carries for the
    active formulation.

    - ZP: keeps ``zero_point``, drops ``minval``. The runtime infers
      ``float_offset = 0``.
    - MINVAL: keeps ``minval``, drops ``zero_point``. The runtime derives
      ``quant_min`` automatically.

    For floating-point dtypes both will already be ``None``
    """

    if fake_quant_mod.qformulation == QuantizationFormulation.ZP:
        return zero_point, None
    if fake_quant_mod.qformulation == QuantizationFormulation.MINVAL:
        return None, minval
    raise NotImplementedError(f"Unknown qformulation: {fake_quant_mod.qformulation}")


def extract_export_qparams(
    fake_quant_mod: FakeQuantizeImplBase,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Extract scale / zero_point / minval, cast and reshape them for Core AI export.

    Args:
        fake_quant_mod (FakeQuantizeImplBase): The fake quantization module.

    Returns:
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]: The
        ``(scale, zero_point, minval)`` triple, cast for export and canonicalized
        to 0-D (per-tensor) or 1-D (per-channel). At most one of ``zero_point``
        and ``minval`` is not None.

    Raises:
        ValueError: If the granularity is per-block, whose scale has no 0-D or 1-D
            form. An activation export handler for a per-block granularity should
            call ``extract_quantization_params`` and
            ``select_export_qparams_by_formulation`` instead, and keep the block shape.
    """
    scale, zero_point, minval = extract_quantization_params(fake_quant_mod)
    zero_point, minval = select_export_qparams_by_formulation(fake_quant_mod, zero_point, minval)

    compute_dtype = fake_quant_mod.qparams_calculator._compute_dtype_for_export
    if fake_quant_mod.qparams_calculator.scale_dtype == torch.float8_e8m0fnu:
        scale = scale.to(torch.float8_e8m0fnu)
    else:
        scale = scale.to(dtype=compute_dtype)
    if minval is not None:
        minval = minval.to(dtype=compute_dtype)

    granularity = fake_quant_mod.granularity
    scale = canonicalize_qparam_shape(scale, granularity)
    if zero_point is not None:
        zero_point = canonicalize_qparam_shape(zero_point, granularity)
    if minval is not None:
        minval = canonicalize_qparam_shape(minval, granularity)

    return scale, zero_point, minval


# ──────────────────────────────────────────────────────────────────────
# Activation export handlers
# ──────────────────────────────────────────────────────────────────────
#
# A per-block activation quantization is not supported by the built-in export path,
# but can be exported by registering a handler for that granularity. The handler runs
# when the fake quantizer's granularity is per-block, and owns everything the built-in
# path would have done for that activation, including its own dtype and shape
# validation.
#
# Register before calling ``Quantizer.finalize``. The registries are process-global.

# Graph mode: replace the fake-quant ``node`` with equivalent quantize/dequantize ops.
GraphActivationExportHandler = Callable[
    [torch.fx.GraphModule, torch.fx.Node, FakeQuantizeImplBase],
    None,
]

# Eager mode: return a quantize/dequantize module to replace the fake-quant module.
EagerActivationExportHandler = Callable[[FakeQuantizeImplBase], nn.Module]

_GRAPH_ACTIVATION_EXPORT_HANDLERS: dict[
    type[QuantizationGranularity],
    GraphActivationExportHandler,
] = {}
_EAGER_ACTIVATION_EXPORT_HANDLERS: dict[
    type[QuantizationGranularity],
    EagerActivationExportHandler,
] = {}


def register_graph_activation_export_handler(
    granularity_cls: type[QuantizationGranularity],
    handler: GraphActivationExportHandler,
) -> None:
    """Register a graph-mode activation export handler for a granularity.

    Args:
        granularity_cls (type[QuantizationGranularity]): Granularity type the
            handler applies to, matched exactly rather than by subclass.
        handler (GraphActivationExportHandler): Called with
            ``(model, node, fake_quant_mod)``; must replace ``node``.

    Example:
        >>> def export_per_block(model, node, fake_quant_mod):
        ...     scale, zero_point, minval = extract_quantization_params(fake_quant_mod)
        ...     zero_point, minval = select_export_qparams_by_formulation(
        ...         fake_quant_mod, zero_point, minval
        ...     )
        ...     model.register_buffer(f"{node.name}_scale", scale)
        ...     with model.graph.inserting_before(node):
        ...         # ...
        ...     node.replace_all_uses_with(dequantized)
        >>> register_graph_activation_export_handler(PerBlockGranularity, export_per_block)

    """
    _GRAPH_ACTIVATION_EXPORT_HANDLERS[granularity_cls] = handler


def register_eager_activation_export_handler(
    granularity_cls: type[QuantizationGranularity],
    handler: EagerActivationExportHandler,
) -> None:
    """Register an eager-mode activation export handler for a granularity.

    Args:
        granularity_cls (type[QuantizationGranularity]): Granularity type the
            handler applies to, matched exactly rather than by subclass.
        handler (EagerActivationExportHandler): Called with
            ``(fake_quant_mod)``; must return the replacement module.

    Example:
        >>> def build_per_block_module(fake_quant_mod):
        ...     scale, zero_point, minval = extract_quantization_params(fake_quant_mod)
        ...     zero_point, minval = select_export_qparams_by_formulation(
        ...         fake_quant_mod, zero_point, minval
        ...     )
        ...     return nn.Sequential(
        ...         # ...
        ...     )
        >>> register_eager_activation_export_handler(
        ...     PerBlockGranularity, build_per_block_module
        ... )

    """
    _EAGER_ACTIVATION_EXPORT_HANDLERS[granularity_cls] = handler


def get_activation_export_handler(
    granularity: QuantizationGranularity,
    execution_mode: ExecutionMode,
) -> GraphActivationExportHandler | EagerActivationExportHandler | None:
    """Return the handler registered for a granularity in ``execution_mode``, if any.

    Args:
        granularity (QuantizationGranularity): The activation's granularity.
        execution_mode (ExecutionMode): Which registry to look in.

    Returns:
        GraphActivationExportHandler | EagerActivationExportHandler | None: The
        registered handler, or None when the built-in export path applies.
    """
    if execution_mode == ExecutionMode.EAGER:
        return _EAGER_ACTIVATION_EXPORT_HANDLERS.get(type(granularity))
    return _GRAPH_ACTIVATION_EXPORT_HANDLERS.get(type(granularity))


def has_activation_export_handler(
    fake_quant_mod: FakeQuantizeImplBase,
    backend: ExportBackend,
    execution_mode: ExecutionMode,
) -> bool:
    """Return whether a registered activation handler will export this module.

    A handler emits its own ops, so callers use this to lift restrictions of the
    built-in export paths.

    Args:
        fake_quant_mod (FakeQuantizeImplBase): The module to export.
        backend (ExportBackend): The export target.
        execution_mode (ExecutionMode): The quantizer's execution mode.

    Returns:
        bool: True if a registered handler covers this module.
    """
    return (
        backend == ExportBackend.CoreAI
        and fake_quant_mod.quantization_target == CompressionTargetTensor.ACTIVATION
        and get_activation_export_handler(fake_quant_mod.granularity, execution_mode) is not None
    )


class CacheUpdateWrite(NamedTuple):
    """A KV-cache op writing an update its export handler owns.

    Attributes:
        op (torch.fx.Node): The cache-update op.
        update (torch.fx.Node): The node producing the op's quantized update input, whose
            target selected the handler.
    """

    op: torch.fx.Node
    update: torch.fx.Node


class CacheUpdateRead(NamedTuple):
    """A read-only fetch (empty update) of a slot whose write a handler owns.

    Attributes:
        op (torch.fx.Node): The cache-update op doing the read.
        empty_update (torch.fx.Node): Its zero-size update input.
    """

    op: torch.fx.Node
    empty_update: torch.fx.Node


# Finalize (CoreAI backend): rewrite one cache slot's write and the read-only fetches of it.
CacheUpdateExportHandler = Callable[
    [torch.fx.GraphModule, CacheUpdateWrite, list[CacheUpdateRead], int],
    None,
]

_CACHE_UPDATE_EXPORT_HANDLERS: dict[str, CacheUpdateExportHandler] = {}


def register_cache_update_export_handler(update_op: str, handler: CacheUpdateExportHandler) -> None:
    """Register how finalize exports a KV-cache update produced by ``update_op``.

    The built-in KV-cache export relocates a static ``coreai.dequantize`` from a cache
    op's update input to its output, so the cache is stored quantized. An update produced
    by any other op raises, unless a handler is registered for that op: finalize then
    calls it once per cache slot such an update writes, with that write and the
    read-only fetches of the slot, and the handler rewrites them. This is how a
    quantization whose qparams vary per update (and so must be stored next to the cache)
    can be exported without the built-in pass knowing about it.

    Args:
        update_op (str): Qualified name of the op producing the update, as
            ``torch.fx.Node.target.name()`` reports it (e.g. ``"namespace::op_name"``).
        handler (CacheUpdateExportHandler): Called with ``(model, write, reads,
            quant_input_idx)``. Must rewrite the write and every read it is given, so
            none still consumes its original update (finalize raises otherwise);
            ``quant_input_idx`` is the update's index among each op's input nodes.
    """
    _CACHE_UPDATE_EXPORT_HANDLERS[update_op] = handler


def get_cache_update_export_handler(update: torch.fx.Node) -> CacheUpdateExportHandler | None:
    """Return the handler registered for the op producing ``update``, if any.

    Args:
        update (torch.fx.Node): The node feeding a cache op's quantized update input.

    Returns:
        CacheUpdateExportHandler | None: The handler, or None for the built-in export.
    """
    if update.op != "call_function" or not hasattr(update.target, "name"):
        return None
    return _CACHE_UPDATE_EXPORT_HANDLERS.get(update.target.name())


def validate_activation_export_supported(fake_quant_mod: FakeQuantizeImplBase) -> None:
    """Reject activation configurations the built-in Core AI export path cannot express.

    Only called once no registered handler claimed the granularity, so both
    messages can point at the extension hook as an alternative.

    Args:
        fake_quant_mod (FakeQuantizeImplBase): The activation fake quantization module.

    Raises:
        ValueError: If the dtype is FP4, or the granularity is per-block.
    """
    if is_float4_dtype(fake_quant_mod.dtype):
        raise ValueError("Core AI export does not support FP4 activation quantization.")

    if isinstance(fake_quant_mod.granularity, PerBlockGranularity):
        raise ValueError(
            "Core AI export does not support PerBlockGranularity on activations: a "
            "per-block scale cannot be canonicalized to 0-D or 1-D. Use "
            "PerTensorGranularity or PerChannelGranularity, export with "
            "backend=ExportBackend.Torch, or install and activate an extension "
            "package that registers an activation export handler for this granularity."
        )


def validate_qformulation_for_mil_export(fake_quant_mod: FakeQuantizeImplBase) -> None:
    """Reject CoreML export for non-ZP quantization formulations.

    CoreML only supports the zero-point formulation. Other
    formulations (e.g. MINVAL) must be exported through the CoreAI path.
    """

    if fake_quant_mod.qformulation != QuantizationFormulation.ZP:
        raise ValueError(
            f"CoreML export does not support qformulation="
            f"{fake_quant_mod.qformulation}. Set qformulation="
            f"QuantizationFormulation.ZP in the QuantizationSpec, or use the "
            f"CoreAI export path."
        )


def convert_dtype_for_torch_quantize(
    dtype: torch.dtype,
    zero_point: torch.Tensor | None,
) -> tuple[torch.dtype, torch.Tensor]:
    """Convert coreai-opt dtype to PyTorch quantized dtype and handle zero point.

    Args:
        dtype: The dtype from FakeQuantizeImplBase
        zero_point: The zero point tensor (may be None)

    Returns:
        Tuple of (converted_dtype, zero_point_tensor)

    Raises:
        ValueError: If dtype is not supported for MIL activation quantization

    """
    converted_zero_point = zero_point
    if dtype == torch.uint8:
        converted_dtype = torch.quint8
        if converted_zero_point is None:
            converted_zero_point = torch.tensor(_DEFAULT_UINT8_ZERO_POINT)
    elif dtype == torch.int8:
        converted_dtype = torch.qint8
        if converted_zero_point is None:
            converted_zero_point = torch.tensor(_DEFAULT_INT8_ZERO_POINT)
    else:
        msg = (
            f"Unsupported dtype {dtype} for MIL activation quantization. "
            f"Only torch.uint8 and torch.int8 are supported."
        )
        raise ValueError(msg)

    return converted_dtype, converted_zero_point


def is_module_fake_quant_target(
    module: nn.Module,
    target: CompressionTargetTensor,
) -> bool:
    """Check if a module is a fake quantization module targeting a specific tensor type.

    Args:
        module: The module to check
        target: The target tensor type (WEIGHT or ACTIVATION)

    Returns:
        True if module is a FakeQuantizeImplBase targeting the specified tensor type

    """
    return isinstance(module, FakeQuantizeImplBase) and module.quantization_target == target


def pack_fp4_to_float4tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Pack FP4-quantized values into Float4Tensor (uint8-backed, two values per byte).

    Args:
        tensor (torch.Tensor): Tensor whose values are representable in FP4.
            The last dimension must be even.

    Returns:
        Float4Tensor: Float4Tensor wrapping packed uint8 data.
    """
    from coreai_torch._compression._floatx import Float4Tensor  # noqa: PLC0415
    from torchao.prototype.mx_formats.kernels import f32_to_f4_unpacked  # noqa: PLC0415

    unpacked = f32_to_f4_unpacked(tensor.to(torch.float32))
    low = unpacked[..., 0::2]
    high = unpacked[..., 1::2]
    return Float4Tensor((high << 4) | low)


def validate_fp4_export(
    fake_quant_mod: FakeQuantizeImplBase,
    quantized_data: torch.Tensor | None = None,
) -> bool:
    """Validate that FP4 quantization config is supported for MLIR export.

    FP4 export requires weight-only quantization with ``PerBlockGranularity``
    whose resolved per-axis block sizes put blocks of 32 on exactly one axis:

    - the last axis, i.e. ``(1, ..., 1, 32)``. This covers 2D Linear weights
      (``(1, 32)``) and higher-rank weights such as MoE experts.
    - the input-channel axis (axis 1) of a Conv2d weight (rank 4), i.e.
      ``(1, 32, 1, 1)``. Such weights are packed along input channels at
      export (see :func:`move_fp4_block_axis_last`), because a conv kernel's
      trailing axes (e.g. 3) are generally odd and cannot be packed two values
      per byte. Use ``PerBlockGranularity(axis=None, block_size=(1, 32, 1, 1))``.

    Args:
        fake_quant_mod (FakeQuantizeImplBase): The fake quantization module to validate.
        quantized_data (torch.Tensor | None): The quantized weight tensor used
            to resolve per-axis block sizes against the actual weight shape.

    Returns:
        bool: True if the weight must be relaid out for export (blocks along the
        input-channel axis of a Conv2d weight), False otherwise, including when
        ``quantized_data`` is None.

    Raises:
        ValueError: If the FP4 configuration is not supported for export.
    """
    if fake_quant_mod.quantization_target != CompressionTargetTensor.WEIGHT:
        raise ValueError(
            "FP4 quantization is only supported for weights during MLIR export. "
            f"Got quantization_target={fake_quant_mod.quantization_target}."
        )

    granularity = fake_quant_mod._granularity
    if not isinstance(granularity, PerBlockGranularity):
        raise ValueError(
            f"FP4 quantization requires PerBlockGranularity. Got {type(granularity).__name__}."
        )

    if quantized_data is None:
        return False

    ndim = quantized_data.ndim
    resolved_block_size = granularity.get_block_size(quantized_data.shape)
    last_axis_blocks = (1,) * (ndim - 1) + (_FP4_EXPORT_BLOCK_SIZE,)
    if resolved_block_size == last_axis_blocks:
        return False
    expected = str(last_axis_blocks)
    if ndim == 4:
        in_channel_blocks = (1, _FP4_EXPORT_BLOCK_SIZE, 1, 1)
        if resolved_block_size == in_channel_blocks:
            return True
        expected += f" or {in_channel_blocks}"
    raise ValueError(
        f"FP4 export requires per-axis block sizes {expected} for a "
        f"{ndim}D weight (blocks of {_FP4_EXPORT_BLOCK_SIZE} along the last axis or, for "
        f"4D conv weights, along the input-channel axis, no blocking elsewhere). Got "
        f"resolved block sizes {resolved_block_size} from granularity={granularity!r}."
    )


def move_fp4_block_axis_last(tensor: torch.Tensor) -> torch.Tensor:
    """Move axis 1 to the last position (``[O, I, *K]`` -> ``[O, *K, I]``).

    Args:
        tensor (torch.Tensor): A weight or scale tensor of rank >= 3.

    Returns:
        torch.Tensor: The contiguous permuted tensor.
    """
    return tensor.permute(0, *range(2, tensor.ndim), 1).contiguous()


def fp4_block_axis_last_inverse_perm(ndim: int) -> list[int]:
    """Return the permutation undoing :func:`move_fp4_block_axis_last`."""
    return [0, ndim - 1, *range(1, ndim - 1)]


class PermuteModule(nn.Module):
    """Permute a tensor's axes; used to restore a relaid-out FP4 weight after dequantization."""

    perm: list[int]

    def __init__(self, perm: list[int]) -> None:
        super().__init__()
        self.perm = perm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(self.perm)
