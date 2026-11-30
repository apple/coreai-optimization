# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""
KV-cache update export handler tests

``register_cache_update_export_handler`` lets a quantization whose cache update is not a
static ``coreai.quantize -> coreai.dequantize`` pair (e.g. one whose qparams vary per update
and must be stored next to the cache) own its export. These tests check that finalize's
cache pass hands such writes, and the read-only fetches of their slots, to the handler,
and leaves everything else to the built-in relocation.
"""

import pytest
import torch

import coreai_opt.quantization._export_utils as export_utils
from coreai_opt.quantization._export_utils import (
    CacheUpdateRead,
    CacheUpdateWrite,
    get_cache_update_export_handler,
    register_cache_update_export_handler,
)
from coreai_opt.quantization._graph._prepare_for_export import _move_cache_dequant_to_output

# Finalize's cache pass imports coreai-torch for its built-in relocation.
pytestmark = pytest.mark.requires_coreai

# The ``coreai_opt_test_cache_export`` namespace is reserved for this file
# (``torch.library`` registrations are process-global and cannot be removed).
_NS = "coreai_opt_test_cache_export"


@torch.library.custom_op(f"{_NS}::produce_update", mutates_args=())
def _produce_update(x: torch.Tensor) -> torch.Tensor:
    return x.clone()


@_produce_update.register_fake
def _(x):
    return torch.empty_like(x)


@torch.library.custom_op(f"{_NS}::cache_update", mutates_args=["cache"])
def _cache_update(
    cache: torch.Tensor, update: torch.Tensor, begin: torch.Tensor, end: torch.Tensor, slot: int
) -> torch.Tensor:
    return cache[slot].clone()


@_cache_update.register_fake
def _(cache, update, begin, end, slot):
    return torch.empty_like(cache[slot])


def _graph(
    slots_written: tuple[int, ...],
    slots_read: tuple[int, ...],
    dequantized_slots: tuple[int, ...] = (),
    reads_first: bool = False,
) -> torch.fx.GraphModule:
    """A cache written through ``produce_update`` and read through empty updates.

    ``dequantized_slots`` are written through a static ``coreai.quantize -> coreai.dequantize``
    pair instead, the update the built-in relocation handles. ``reads_first`` puts the
    read-only fetches ahead of the writes.
    """
    graph = torch.fx.Graph()

    def placeholder(name: str, val: torch.Tensor) -> torch.fx.Node:
        node = graph.placeholder(name)
        node.meta["val"] = val
        return node

    cache = placeholder("cache", torch.empty(4, 8, 2))
    x = placeholder("x", torch.empty(8, 2))
    # Computed, as in a real graph: the cache must be the op's only placeholder argument.
    index = graph.call_function(torch.ops.aten.zeros.default, ([3],), {"dtype": torch.int32})
    index.meta["val"] = torch.empty(3, dtype=torch.int32)

    def cache_op(update: torch.fx.Node, slot: int) -> torch.fx.Node:
        node = graph.call_function(
            torch.ops.coreai_opt_test_cache_export.cache_update.default,
            (cache, update, index, index, slot),
        )
        node.meta["torch_fn"] = ("cache_update", f"{_NS}.cache_update")
        node.meta["val"] = torch.empty(8, 2)
        return node

    def write(slot: int) -> torch.fx.Node:
        update = graph.call_function(
            torch.ops.coreai_opt_test_cache_export.produce_update.default, (x,)
        )
        update.meta["val"] = torch.empty(8, 2)
        return cache_op(update, slot)

    def write_dequantized(slot: int) -> torch.fx.Node:
        coreai = _coreai_ops()
        scale = graph.call_function(torch.ops.aten.ones.default, ([1],))
        scale.meta["val"] = torch.empty(1)
        q = graph.call_function(coreai.quantize, (x, scale, torch.float8_e4m3fn))
        q.meta["val"] = torch.empty(8, 2, dtype=torch.float8_e4m3fn)
        dq = graph.call_function(coreai.dequantize, (q, scale))
        dq.meta["val"] = torch.empty(8, 2)
        return cache_op(dq, slot)

    def read(slot: int) -> torch.fx.Node:
        empty = graph.call_function(torch.ops.aten.empty.memory_format, ([8, 0],))
        empty.meta["val"] = torch.empty(8, 0)
        return cache_op(empty, slot)

    writes = [lambda s=s: write(s) for s in slots_written]
    writes += [lambda s=s: write_dequantized(s) for s in dequantized_slots]
    reads = [lambda s=s: read(s) for s in slots_read]
    graph.output(tuple(build() for build in (reads + writes if reads_first else writes + reads)))
    return torch.fx.GraphModule(torch.nn.Module(), graph)


def _coreai_ops():
    """The ``coreai::`` quantize ops, which ``coreai-torch`` registers on import."""
    import coreai_torch._compression.custom_layers  # noqa: PLC0415, F401

    return torch.ops.coreai


def _store_as_fp8(model, write, reads, quant_input_idx):
    """A minimal handler rewrite: each op it owns stops consuming its original update."""
    graph = model.graph
    for op, update in [(write.op, write.update)] + [(r.op, r.empty_update) for r in reads]:
        with graph.inserting_before(op):
            stored = graph.call_function(
                torch.ops.aten._to_copy.default, (update,), {"dtype": torch.float8_e4m3fn}
            )
        op.replace_input_with(update, stored)


def _register(monkeypatch, handler) -> None:
    monkeypatch.setattr(export_utils, "_CACHE_UPDATE_EXPORT_HANDLERS", {})
    register_cache_update_export_handler(f"{_NS}::produce_update", handler)


@pytest.fixture
def recording_handler(monkeypatch):
    """Register a handler for ``produce_update`` that records what it is given."""
    calls: list[tuple[CacheUpdateWrite, list[CacheUpdateRead], int]] = []

    def handler(model, write, reads, quant_input_idx):
        calls.append((write, list(reads), quant_input_idx))
        _store_as_fp8(model, write, reads, quant_input_idx)

    _register(monkeypatch, handler)
    return calls


class TestCacheUpdateExportHandler:
    def test_lookup_is_by_the_producing_op(self, recording_handler):
        model = _graph(slots_written=(0,), slots_read=())
        update = next(n for n in model.graph.nodes if "produce_update" in str(n.target))
        placeholder = next(n for n in model.graph.nodes if n.op == "placeholder")

        assert get_cache_update_export_handler(update) is not None
        assert get_cache_update_export_handler(placeholder) is None

    def test_each_handled_slot_is_one_call_with_its_reads(self, recording_handler):
        """One call per written slot, carrying that slot's read-only fetches only."""
        model = _graph(slots_written=(0, 1), slots_read=(1,))

        _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)

        assert [(w.op.args[4], len(reads), idx) for w, reads, idx in recording_handler] == [
            (0, 0, 1),
            (1, 1, 1),
        ]
        write, (read,), _ = recording_handler[1]
        assert "produce_update" in str(write.update.target)
        assert read.op.args[4] == 1
        assert read.empty_update.target is torch.ops.aten.empty.memory_format

    def test_without_a_handler_an_unknown_update_still_raises(self, monkeypatch):
        monkeypatch.setattr(export_utils, "_CACHE_UPDATE_EXPORT_HANDLERS", {})
        model = _graph(slots_written=(0,), slots_read=())

        with pytest.raises(RuntimeError, match="Expected coreai.dequantize"):
            _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)

    def test_a_handled_update_behind_a_view_is_not_handled(self, recording_handler):
        """Handlers are found by the op feeding the cache op directly, so an op in between
        hides the producer: the built-in path raises instead of exporting it wrongly."""
        model = _graph(slots_written=(0,), slots_read=())
        update = next(n for n in model.graph.nodes if "produce_update" in str(n.target))
        (cache_op,) = update.users
        with model.graph.inserting_after(update):
            view = model.graph.call_function(torch.ops.aten.view.default, (update, [8, 2]))
        view.meta["val"] = update.meta["val"]
        cache_op.replace_input_with(update, view)

        with pytest.raises(RuntimeError, match="looked up by the op producing the update"):
            _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)
        assert not recording_handler

    def test_two_writes_of_a_handled_slot_raise(self, recording_handler):
        model = _graph(slots_written=(0, 0), slots_read=())

        with pytest.raises(RuntimeError, match="Two quantized cache_update ops write slot"):
            _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)
        assert not recording_handler

    def test_a_read_before_its_handled_write_is_given_to_the_handler(self, recording_handler):
        """Reads are attached after every op is classified, so graph order does not matter."""
        model = _graph(slots_written=(0,), slots_read=(0,), reads_first=True)

        _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)

        ((write, (read,), _),) = recording_handler
        assert list(model.graph.nodes).index(read.op) < list(model.graph.nodes).index(write.op)
        assert read.op.args[4] == write.op.args[4] == 0

    def test_handled_and_built_in_slots_in_one_model(self, recording_handler):
        """Each slot is exported by whatever produces its update: the handler's slot and its
        read go to the handler, the dequantized slot and its read are relocated built-in."""
        coreai = _coreai_ops()
        model = _graph(slots_written=(0,), slots_read=(0, 1), dequantized_slots=(1,))

        _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)

        ((write, (read,), _),) = recording_handler
        assert write.op.args[4] == read.op.args[4] == 0
        built_in = [
            n for n in model.graph.nodes if "cache_update" in str(n.target) and n.args[4] == 1
        ]
        assert len(built_in) == 2
        for op in built_in:
            assert [u.target for u in op.users] == [coreai.dequantize], op.name
        model.graph.lint()

    def test_a_failing_handler_keeps_its_exception_and_names_the_cache_op(self, monkeypatch):
        """The handler's exception type is its contract, so it is not wrapped; a note names
        the cache op it failed on."""

        def handler(model, write, reads, quant_input_idx):
            raise NotImplementedError("unsupported layout")

        _register(monkeypatch, handler)
        model = _graph(slots_written=(0,), slots_read=())
        write_op = next(n for n in model.graph.nodes if "cache_update" in str(n.target))

        with pytest.raises(NotImplementedError, match="unsupported layout") as excinfo:
            _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)
        (note,) = excinfo.value.__notes__
        assert f"handler {handler.__qualname__} on {write_op.name}" in note

    @pytest.mark.parametrize("skip", ["write", "read"])
    def test_a_handler_that_leaves_an_op_unrewritten_raises(self, monkeypatch, skip):
        def handler(model, write, reads, quant_input_idx):
            if skip == "read":
                _store_as_fp8(model, write, [], quant_input_idx)

        _register(monkeypatch, handler)
        model = _graph(slots_written=(0,), slots_read=(0,))

        with pytest.raises(RuntimeError, match="returned without rewriting"):
            _move_cache_dequant_to_output(model, op_type="cache_update", quant_input_idx=1)
