# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

from enum import Enum

import torch

_ITERATIONS = 20  # alternating least squares rounds
_MAX_CHUNK_ELEMENTS = 2**21  # caps chunk_rows * num_levels to bound peak memory


class OffsetMode(Enum):
    """How the grid offset relates to the step in ``offset + step * j`` (j = 0..L-1)."""

    FREE = "free"  # offset is free; the range is kept to include 0
    INTEGER = "integer"  # offset = c * step with integer c in [-(L-1), 0]
    FIXED = "fixed"  # offset = c * step with a given constant c


def fit_mse_grid(
    x: torch.Tensor,
    num_levels: int,
    offset_mode: OffsetMode,
    fixed_offset_in_steps: float | None = None,
    init_half_range: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares fit of the grid ``offset + step * j`` (j = 0..num_levels-1) to each
    row of ``x`` ([N, K]); returns ``(step, offset)`` per row in float32.

    The starting grid is the min/max grid (FREE, INTEGER) or the max-abs grid
    ``step = max_abs / init_half_range`` (FIXED). For ``_ITERATIONS`` rounds of alternating
    least squares, each element is assigned to its nearest level and the grid is refit in
    closed form under ``offset_mode``. The lowest-error grid seen is returned. Rows are
    sorted and prefix-summed, so each iteration needs only the ``L - 1`` cut positions (via
    ``searchsorted``) and closed-form statistics.

    Args:
        fixed_offset_in_steps: ``c`` in ``offset = c * step``; used by FIXED only.
        init_half_range: Max-abs divisor for the initial step; used by FIXED only.
    """
    if offset_mode == OffsetMode.FIXED and (
        fixed_offset_in_steps is None or init_half_range is None
    ):
        raise ValueError("FIXED mode requires fixed_offset_in_steps and init_half_range.")
    chunk_rows = max(1, _MAX_CHUNK_ELEMENTS // num_levels)
    if x.shape[0] <= chunk_rows:
        return _fit_mse_grid_chunk(
            x, num_levels, offset_mode, fixed_offset_in_steps, init_half_range
        )
    steps, offsets = [], []
    for start in range(0, x.shape[0], chunk_rows):
        s, o = _fit_mse_grid_chunk(
            x[start : start + chunk_rows],
            num_levels,
            offset_mode,
            fixed_offset_in_steps,
            init_half_range,
        )
        steps.append(s)
        offsets.append(o)
    return torch.cat(steps), torch.cat(offsets)


def _fit_mse_grid_chunk(
    x: torch.Tensor,
    num_levels: int,
    offset_mode: OffsetMode,
    fixed_offset_in_steps: float | None,
    init_half_range: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = x.shape  # n rows (blocks), k weights per row
    acc_dtype = torch.float32 if x.device.type == "mps" else torch.float64

    # Sort each row once. For a fixed grid, each level then owns a contiguous run of weights.
    sorted_x, _ = torch.sort(x.float().contiguous(), dim=1)
    # prefix_sum[:, i] = sum of the i smallest weights in the row (prefix_sum[:, 0] = 0).
    prefix_sum = torch.cat(
        [
            sorted_x.new_zeros(n, 1, dtype=acc_dtype),
            torch.cumsum(sorted_x, dim=1, dtype=acc_dtype),
        ],
        dim=1,
    )

    # Per-row constants used by the error and refit formulas.
    sum_w = prefix_sum[:, k]  # sum of weights
    sum_w_sq = (sorted_x * sorted_x).sum(dim=1, dtype=acc_dtype)  # sum of squared weights
    k_f = float(k)  # k as a float

    # Grid levels are indices 0..max_level; grid value of level j is offset + step * j.
    max_level = num_levels - 1
    levels = torch.arange(num_levels, device=x.device, dtype=acc_dtype)
    # Weights between level j and j + 1 switch levels at j + 0.5 (in level units).
    midpoints = levels[:-1] + 0.5

    # Smallest positive float32; clamps denominators away from zero.
    tiny = torch.finfo(torch.float32).tiny
    # Index range [0, k) of sorted weights; segment boundaries are inserted between these.
    start_edge = torch.zeros(n, 1, dtype=torch.long, device=x.device)
    end_edge = torch.full_like(start_edge, k)

    def step_for_offset(c, sum_level, sum_level_sq, sum_w_level):
        # Least-squares step for offset = c * step: minimizes sum (w - step * (j + c))^2.
        return (sum_w_level + c * sum_w) / (
            sum_level_sq + 2.0 * c * sum_level + c * c * k_f
        ).clamp_min(tiny)

    # Row range extended to include 0.
    lo = torch.clamp(sorted_x[:, 0], max=0.0).to(acc_dtype)
    hi = torch.clamp(sorted_x[:, -1], min=0.0).to(acc_dtype)
    if offset_mode == OffsetMode.FIXED:
        assert fixed_offset_in_steps is not None and init_half_range is not None
        offset_in_steps = torch.full_like(sum_w, fixed_offset_in_steps)
        step = (
            torch.maximum(-sorted_x[:, 0], sorted_x[:, -1]).clamp_min(0.0).to(acc_dtype)
            / init_half_range
        )
        offset = offset_in_steps * step
    else:
        step = (hi - lo) / max_level
        if offset_mode == OffsetMode.INTEGER:
            offset_in_steps = torch.round(lo / step.clamp_min(tiny)).clamp(-max_level, 0)
            offset = offset_in_steps * step
        else:
            offset = lo

    def assign(offset, step):
        """Statistics and squared error of the grid under its own nearest-level assignment."""
        # Weight values at which the nearest level changes.
        thresholds = (offset[:, None] + step[:, None] * midpoints[None, :]).to(sorted_x.dtype)
        # Position of each threshold in the sorted row; segment j holds the weights of level j.
        cuts = torch.searchsorted(sorted_x, thresholds.contiguous())
        edges = torch.cat([start_edge, cuts, end_edge], dim=1)
        prefix_at_edges = prefix_sum.gather(1, edges)
        count_per_level = (edges[:, 1:] - edges[:, :-1]).to(acc_dtype)  # weights per level
        sum_w_per_level = (
            prefix_at_edges[:, 1:] - prefix_at_edges[:, :-1]
        )  # sum of weights per level
        sum_level = (count_per_level * levels).sum(1)  # sum of assigned level indices
        sum_level_sq = (count_per_level * levels * levels).sum(1)  # sum of squared level indices
        sum_w_level = (sum_w_per_level * levels).sum(1)  # sum of weight * level index
        err = (
            sum_w_sq
            - 2.0 * (offset * sum_w + step * sum_w_level)
            + (k_f * offset * offset + 2.0 * offset * step * sum_level + step * step * sum_level_sq)
        )
        return sum_level, sum_level_sq, sum_w_level, err

    best_err = torch.full((n,), float("inf"), device=x.device, dtype=acc_dtype)
    best_offset, best_step = offset.clone(), step.clone()

    for _ in range(_ITERATIONS):
        sum_level, sum_level_sq, sum_w_level, err = assign(offset, step)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_offset = torch.where(better, offset, best_offset)
        best_step = torch.where(better, step, best_step)

        if offset_mode == OffsetMode.FIXED:
            new_step = step_for_offset(offset_in_steps, sum_level, sum_level_sq, sum_w_level)
            step = torch.where(new_step > 0, new_step, step)
            offset = offset_in_steps * step
            continue

        den = k_f * sum_level_sq - sum_level * sum_level
        valid = den > 1e-12 * k_f * k_f
        free_step = (k_f * sum_w_level - sum_level * sum_w) / den.clamp_min(tiny)
        free_offset = (sum_w - free_step * sum_level) / k_f
        if offset_mode == OffsetMode.FREE:
            new_lo = torch.clamp(free_offset, max=0.0)
            new_hi = torch.clamp(free_offset + max_level * free_step, min=0.0)
            keep = valid & (new_hi > new_lo)
            offset = torch.where(keep, new_lo, offset)
            step = torch.where(keep, (new_hi - new_lo) / max_level, step)
        else:
            new_offset_in_steps = torch.round(free_offset / free_step.clamp_min(tiny)).clamp(
                -max_level, 0
            )
            new_step = step_for_offset(new_offset_in_steps, sum_level, sum_level_sq, sum_w_level)
            keep = valid & (new_step > 0)
            offset_in_steps = torch.where(keep, new_offset_in_steps, offset_in_steps)
            step = torch.where(keep, new_step, step)
            offset = offset_in_steps * step
    # Score the grid produced by the last refit.
    _, _, _, err = assign(offset, step)
    better = err < best_err
    best_offset = torch.where(better, offset, best_offset)
    best_step = torch.where(better, step, best_step)
    return best_step.float(), best_offset.float()
