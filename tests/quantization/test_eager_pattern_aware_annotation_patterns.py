# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.nn.utils.parametrize import is_parametrized

from coreai_opt.quantization import ModuleQuantizerConfig
from coreai_opt.quantization._graph._annotation_pattern_registry import (
    NAryActPattern,
    _AnnotationPatternRegistry,
)
from coreai_opt.quantization._graph._annotation_utils import OpsListPattern as _OpsListPattern
from coreai_opt.quantization.config import OpQuantizerConfig
from coreai_opt.quantization.spec import (
    PerChannelGranularity,
    PerTensorGranularity,
    QuantizationScheme,
    QuantizationSpec,
    default_activation_quantization_spec,
    default_weight_quantization_spec,
)
from tests.quantization.eager_pattern_aware_utils import (
    activation_fqs,
    coreai_opt_warnings,
    distinct_activation_fqs,
    prepare,
    prepare_and_calibrate_both_modes,
    random_inputs,
)
from tests.quantization.test_quantization_spec import (
    expanded_dtype_allowlist,  # noqa: F401
)


def _qspec(dtype: torch.dtype) -> QuantizationSpec:
    return QuantizationSpec(
        dtype=dtype,
        qscheme=QuantizationScheme.SYMMETRIC,
        granularity=PerTensorGranularity(),
        fake_quantize_cls="default",
        qparam_calculator_cls="default",
        range_calculator_cls="minmax",
    )


_INT4 = _qspec(torch.int4)
_INT8 = _qspec(torch.int8)


def _assert_matches_graph_mode(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, ...]],
    caplog: pytest.LogCaptureFixture | None = None,
    **config_kwargs,
) -> tuple[nn.Module, nn.Module]:
    results = prepare_and_calibrate_both_modes(
        copy.deepcopy(model).eval(), batches, **config_kwargs
    )
    (eager, eager_out), (graph, graph_out) = results["eager"], results["graph"]
    if caplog is not None:
        assert not coreai_opt_warnings(caplog)
    assert len(distinct_activation_fqs(eager)) == len(distinct_activation_fqs(graph))
    torch.testing.assert_close(
        eager_out[0] if isinstance(eager_out, tuple) else eager_out,
        graph_out[0] if isinstance(graph_out, tuple) else graph_out,
        rtol=0,
        atol=1e-6,
    )
    return eager, graph


class SimpleLinearBNAct(nn.Module):
    def __init__(self, use_act: bool = False):
        super().__init__()
        self.linear = nn.Linear(8, 12)
        self.bn = nn.BatchNorm1d(12)
        self.relu = nn.ReLU()
        self.use_act = use_act

    def forward(self, x):
        x = self.bn(self.linear(x))
        return self.relu(x) if self.use_act else x


class SimpleConvND(nn.Module):
    def __init__(self, dim: int, transpose: bool, use_bn: bool, use_act: bool):
        super().__init__()
        conv_map = (
            {1: nn.ConvTranspose1d, 2: nn.ConvTranspose2d, 3: nn.ConvTranspose3d}
            if transpose
            else {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
        )
        bn_map = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d, 3: nn.BatchNorm3d}
        self.conv = conv_map[dim](3, 4, 3, padding=1)
        self.bn = bn_map[dim](4) if use_bn else None
        self.act = nn.ReLU() if use_act else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


class MulActModel(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.relu = nn.ReLU()

    def forward(self, x1, x2):
        if self.mode == "fn":
            out = torch.mul(x1, x2)
        elif self.mode == "operator":
            out = x1 * x2
        else:
            out = x1.clone()
            out *= x2
        return self.relu(out)


class SubToLinearModel(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.fc = nn.Linear(6, 4)

    def forward(self, x1, x2):
        if self.mode == "fn":
            out = torch.sub(x1, x2)
        elif self.mode == "operator":
            out = x1 - x2
        else:
            out = x1.clone()
            out -= x2
        return self.fc(out)


class SubgraphBranchingModel(nn.Module):
    def __init__(self, branch_op: nn.Module | None):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.relu = nn.ReLU()
        self.branch_op = branch_op

    def forward(self, inp):
        x = self.linear(inp)
        x1 = self.relu(x)
        if self.branch_op is not None:
            return x1, self.branch_op(x)
        return x1


class SequentialBranchingModel(nn.Module):
    def __init__(self, branch_op: nn.Module | None):
        super().__init__()
        self.relu = nn.ReLU()
        self.branch_op = branch_op

    def forward(self, inp1, inp2):
        x = inp1 + inp2
        x1 = self.relu(x)
        if self.branch_op is not None:
            return x1, self.branch_op(x)
        return x1


class SimpleFlattenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, (1, 1), bias=False)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(12, 2, bias=False)

    def forward(self, x):
        return self.linear(self.flatten(self.conv(x)))


class SimpleConcatModel(nn.Module):
    def __init__(self, concat_fn):
        super().__init__()
        self.concat_fn = concat_fn
        self.linear1 = nn.Linear(4, 4, bias=False)
        self.linear2 = nn.Linear(4, 4, bias=False)
        self.linear3 = nn.Linear(4, 4, bias=False)

    def forward(self, x1, x2):
        return self.linear3(self.concat_fn([self.linear1(x1), self.linear2(x2)]))


class PoolChainModel(nn.Module):
    def __init__(self, dim: int, pool_fn):
        super().__init__()
        conv_cls = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[dim]
        self.conv = conv_cls(3, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool_fn = pool_fn
        self.conv2 = conv_cls(4, 4, 1)

    def forward(self, x):
        return self.conv2(self.pool_fn(self.relu(self.conv(x))))


class SimpleMulOpModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x1, x2):
        return self.relu(x1 * x2)


class AddLinearMulModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.simple_mul_model = SimpleMulOpModel()

    def forward(self, inp1, inp2):
        return self.simple_mul_model(self.linear(inp1 + inp2), inp2)


@pytest.fixture
def relu_pattern():
    already_registered = "relu" in _AnnotationPatternRegistry.REGISTRY
    if not already_registered:

        @_AnnotationPatternRegistry.register("relu")
        class ReluPattern(NAryActPattern):
            @classmethod
            def generate_patterns(cls) -> list[_OpsListPattern]:
                return [_OpsListPattern(["relu"])]

    yield
    if not already_registered:
        del _AnnotationPatternRegistry.REGISTRY["relu"]


@pytest.mark.parametrize(
    "use_act, expected_tail",
    [
        pytest.param(False, "bn.batch_norm_quantize_output_0", id="linear_bn"),
        pytest.param(True, "relu.relu_quantize_output_0", id="linear_bn_act"),
    ],
)
def test_linear_bn_and_act_patterns(use_act, expected_tail, caplog):
    torch.manual_seed(0)
    batches = [random_inputs((2, 8)) for _ in range(4)]
    full_module_cfg = ModuleQuantizerConfig(
        op_state_spec={"weight": default_weight_quantization_spec()},
        op_input_spec={"*": default_activation_quantization_spec()},
        op_output_spec={"*": default_activation_quantization_spec()},
    )
    configs = [
        {"global_config": full_module_cfg},
        {"global_config": None, "module_type_configs": {nn.Linear: full_module_cfg}},
        {"global_config": None, "module_name_configs": {"linear": full_module_cfg}},
    ]

    for config_kwargs in configs:
        for is_training in (False, True):
            caplog.clear()
            model = SimpleLinearBNAct(use_act=use_act)
            _, prepared = prepare(
                copy.deepcopy(model).train(is_training), batches[0], **config_kwargs
            )
            assert prepared.training is is_training
            assert is_parametrized(prepared.linear, "weight")
            assert set(activation_fqs(prepared)) == {
                "linear.linear_quantize_input",
                expected_tail,
            }
        # Graph mode does not fold Linear+BN, so eval numerics match directly.
        _assert_matches_graph_mode(
            SimpleLinearBNAct(use_act=use_act), batches, caplog, **config_kwargs
        )


@pytest.mark.parametrize(
    "dim, transpose, shape, op_name",
    [
        pytest.param(1, False, (2, 3, 8), "conv1d", id="conv1d"),
        pytest.param(3, False, (2, 3, 4, 4, 4), "conv3d", id="conv3d"),
        pytest.param(1, True, (2, 3, 8), "conv_transpose1d", id="conv_transpose1d"),
        pytest.param(2, True, (2, 3, 6, 6), "conv_transpose2d", id="conv_transpose2d"),
        pytest.param(3, True, (2, 3, 4, 4, 4), "conv_transpose3d", id="conv_transpose3d"),
    ],
)
@pytest.mark.parametrize(
    "use_bn, use_act, expected_tail",
    [
        pytest.param(True, False, "bn.batch_norm_quantize_output_0", id="bn"),
        pytest.param(False, True, "act.relu_quantize_output_0", id="act"),
        pytest.param(True, True, "act.relu_quantize_output_0", id="bn_act"),
    ],
)
def test_conv_nd_and_conv_transpose_patterns(
    dim, transpose, shape, op_name, use_bn, use_act, expected_tail, caplog
):
    torch.manual_seed(0)
    batches = [random_inputs(shape) for _ in range(3)]
    model = SimpleConvND(dim=dim, transpose=transpose, use_bn=use_bn, use_act=use_act).eval()

    _, prepared = prepare(copy.deepcopy(model), batches[0])
    assert is_parametrized(prepared.conv, "weight")
    assert set(activation_fqs(prepared)) == {
        f"conv.{op_name}_quantize_input",
        expected_tail,
    }

    # Graph mode folds Conv/ConvTranspose + BN during prepare; pre-fold so numerics match.
    folded = copy.deepcopy(model).eval()
    if folded.bn is not None:
        folded.conv = fuse_conv_bn_eval(
            folded.conv,
            folded.bn,
            transpose=transpose,
        )
        folded.bn = nn.Identity()
    _assert_matches_graph_mode(folded, batches, caplog)


@pytest.mark.parametrize(
    "model_cls, mode, expected",
    [
        pytest.param(
            MulActModel,
            "fn",
            {"mul_quantize_input", "mul_quantize_other", "relu.relu_quantize_output_0"},
            id="mul_fn_act",
        ),
        pytest.param(
            MulActModel,
            "operator",
            {"mul_quantize_input", "mul_quantize_other", "relu.relu_quantize_output_0"},
            id="mul_operator_act",
        ),
        pytest.param(
            MulActModel,
            "inplace",
            {
                "clone_quantize_input",
                "clone_quantize_output_0",
                "mul__quantize_other",
                "relu.relu_quantize_output_0",
            },
            id="mul_inplace_act",
        ),
        pytest.param(
            SubToLinearModel,
            "fn",
            {
                "sub_quantize_input",
                "sub_quantize_other",
                "sub_quantize_output_0",
                "fc.linear_quantize_output_0",
            },
            id="sub_fn_dedup",
        ),
        pytest.param(
            SubToLinearModel,
            "operator",
            {
                "sub_quantize_input",
                "sub_quantize_other",
                "sub_quantize_output_0",
                "fc.linear_quantize_output_0",
            },
            id="sub_operator_dedup",
        ),
        pytest.param(
            SubToLinearModel,
            "inplace",
            {
                "clone_quantize_input",
                "clone_quantize_output_0",
                "sub__quantize_other",
                "sub__quantize_output_0",
                "fc.linear_quantize_output_0",
            },
            id="sub_inplace_dedup",
        ),
    ],
)
def test_mul_act_and_sub_patterns(model_cls, mode, expected, caplog):
    torch.manual_seed(0)
    batches = [random_inputs((2, 6), (2, 6)) for _ in range(4)]
    model = model_cls(mode).eval()
    eager_prepared, _ = _assert_matches_graph_mode(model, batches, caplog)
    assert set(activation_fqs(eager_prepared)) == expected


@pytest.mark.parametrize(
    "is_subgraph",
    [pytest.param(True, id="subgraph_linear_relu"), pytest.param(False, id="sequential_add_relu")],
)
def test_pattern_branching_matrix(is_subgraph, caplog):
    torch.manual_seed(0)
    if is_subgraph:
        batches = [random_inputs((2, 4)) for _ in range(4)]
        cases = [
            (None, {"linear.linear_quantize_input", "relu.relu_quantize_output_0"}),
            (
                nn.Linear(4, 4, bias=False),
                {
                    "linear.linear_quantize_input",
                    "linear.linear_quantize_output_0",
                    "branch_op.linear_quantize_output_0",
                },
            ),
            (
                nn.Hardtanh(),
                {"linear.linear_quantize_input", "linear.linear_quantize_output_0"},
            ),
        ]
        build = SubgraphBranchingModel
    else:
        batches = [random_inputs((2, 4), (2, 4)) for _ in range(4)]
        cases = [
            (None, {"add_quantize_input", "add_quantize_other", "relu.relu_quantize_output_0"}),
            (
                nn.Linear(4, 4, bias=False),
                {
                    "add_quantize_input",
                    "add_quantize_other",
                    "add_quantize_output_0",
                    "branch_op.linear_quantize_output_0",
                },
            ),
            (
                nn.Hardtanh(),
                {"add_quantize_input", "add_quantize_other", "add_quantize_output_0"},
            ),
        ]
        build = SequentialBranchingModel

    for branch_op, expected_names in cases:
        caplog.clear()
        model = build(branch_op).eval()
        eager_prepared, graph_prepared = _assert_matches_graph_mode(model, batches, caplog)
        assert set(activation_fqs(eager_prepared)) == expected_names
        with torch.no_grad():
            eager_out = eager_prepared(*batches[1])
            graph_out = graph_prepared(*batches[1])
        if isinstance(eager_out, tuple):
            for e_tensor, g_tensor in zip(eager_out, graph_out, strict=True):
                torch.testing.assert_close(e_tensor, g_tensor, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "case_id",
    [
        "flatten_output_qspec_set",
        "flatten_output_qspec_none",
        "flatten_qspec_propagation",
        "flatten_standard_output_qspec",
        "flatten_forces_per_tensor",
        "cat_shared_observer",
        "concat_shared_observer",
        "pool_1d_2d_3d_shared_observer",
    ],
)
def test_shared_observer_propagation_and_pooling_patterns(case_id, caplog):
    torch.manual_seed(0)
    if case_id.startswith("flatten_"):
        batches = [random_inputs((2, 3, 2, 2)) for _ in range(4)]
        model = SimpleFlattenModel().eval()
        if case_id == "flatten_output_qspec_set":
            cfg = {"global_config": ModuleQuantizerConfig(op_state_spec=None)}
            expected = {
                "conv.conv2d_quantize_input",
                "conv.conv2d_quantize_output_0",
                "flatten.flatten_quantize_output_0",
                "linear.linear_quantize_output_0",
            }
            shared = ("conv.conv2d_quantize_output_0", "flatten.flatten_quantize_output_0")
        elif case_id == "flatten_output_qspec_none":
            cfg = {"global_config": ModuleQuantizerConfig(op_state_spec=None, op_output_spec=None)}
            expected = {
                "conv.conv2d_quantize_input",
                "flatten.flatten_quantize_input",
                "flatten.flatten_quantize_output_0",
            }
            shared = ("flatten.flatten_quantize_input", "flatten.flatten_quantize_output_0")
        elif case_id == "flatten_qspec_propagation":
            cfg = {
                "module_type_configs": {
                    nn.Conv2d: ModuleQuantizerConfig(op_state_spec=None, op_input_spec=None),
                    nn.Linear: ModuleQuantizerConfig(op_state_spec=None, op_output_spec=None),
                }
            }
            expected = {"conv.conv2d_quantize_output_0", "flatten.flatten_quantize_output_0"}
            shared = ("conv.conv2d_quantize_output_0", "flatten.flatten_quantize_output_0")
        elif case_id == "flatten_standard_output_qspec":
            cfg = {
                "global_config": None,
                "module_name_configs": {
                    "flatten": ModuleQuantizerConfig(op_state_spec=None, op_input_spec=None)
                },
            }
            expected = {"flatten.flatten_quantize_input", "flatten.flatten_quantize_output_0"}
            shared = ("flatten.flatten_quantize_input", "flatten.flatten_quantize_output_0")
        else:
            per_chan = QuantizationSpec(
                dtype=torch.int8,
                qscheme=QuantizationScheme.SYMMETRIC,
                granularity=PerChannelGranularity(axis=0),
                fake_quantize_cls="default",
                qparam_calculator_cls="default",
                range_calculator_cls="minmax",
            )
            cfg = {
                "global_config": ModuleQuantizerConfig(
                    op_state_spec=None,
                    op_input_spec={"*": per_chan},
                    op_output_spec={"*": per_chan},
                )
            }
            expected = {
                "conv.conv2d_quantize_input",
                "conv.conv2d_quantize_output_0",
                "flatten.flatten_quantize_output_0",
                "linear.linear_quantize_output_0",
            }
            shared = ("conv.conv2d_quantize_output_0", "flatten.flatten_quantize_output_0")

        eager_prepared, _ = _assert_matches_graph_mode(
            model, batches, None if case_id == "flatten_forces_per_tensor" else caplog, **cfg
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == expected
        if shared:
            assert fqs[shared[0]] is fqs[shared[1]]
        if case_id == "flatten_forces_per_tensor":
            warnings = coreai_opt_warnings(caplog)
            assert warnings
            assert all("Forcing per-tensor granularity" in r.getMessage() for r in warnings)
            shared_fq = fqs["flatten.flatten_quantize_output_0"]
            assert isinstance(shared_fq.granularity, PerTensorGranularity)
            assert shared_fq.qparams_calculator.scale.numel() == 1
            assert isinstance(fqs["conv.conv2d_quantize_input"].granularity, PerChannelGranularity)
            assert fqs["conv.conv2d_quantize_input"].qparams_calculator.scale.numel() > 1
            assert isinstance(
                fqs["linear.linear_quantize_output_0"].granularity, PerChannelGranularity
            )
            assert fqs["linear.linear_quantize_output_0"].qparams_calculator.scale.numel() > 1
        return

    if case_id in ("cat_shared_observer", "concat_shared_observer"):
        is_cat = case_id == "cat_shared_observer"
        fn = torch.cat if is_cat else torch.concat
        op_out_name = "cat_quantize_output_0" if is_cat else "concat_quantize_output_0"
        batches = [random_inputs((2, 4), (2, 4)) for _ in range(4)]
        cfg = {"global_config": ModuleQuantizerConfig(op_state_spec=None, op_input_spec=None)}
        eager_prepared, _ = _assert_matches_graph_mode(
            SimpleConcatModel(fn).eval(), batches, caplog, **cfg
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == {
            "linear1.linear_quantize_output_0",
            "linear2.linear_quantize_output_0",
            op_out_name,
            "linear3.linear_quantize_output_0",
        }
        assert fqs["linear1.linear_quantize_output_0"] is fqs["linear2.linear_quantize_output_0"]
        assert fqs["linear1.linear_quantize_output_0"] is fqs[op_out_name]
        assert (
            fqs["linear1.linear_quantize_output_0"] is not fqs["linear3.linear_quantize_output_0"]
        )
        return

    pool_specs = [
        ("max_pool1d", 1, (1, 3, 8), lambda y: F.max_pool1d(y, 2)),
        ("max_pool3d", 3, (1, 3, 4, 4, 4), lambda y: F.max_pool3d(y, 2)),
        ("avg_pool1d", 1, (1, 3, 8), lambda y: F.avg_pool1d(y, 2)),
        ("avg_pool3d", 3, (1, 3, 4, 4, 4), lambda y: F.avg_pool3d(y, 2)),
        ("adaptive_avg_pool1d", 1, (1, 3, 8), lambda y: F.adaptive_avg_pool1d(y, 2)),
        ("adaptive_avg_pool2d", 2, (1, 3, 6, 6), lambda y: F.adaptive_avg_pool2d(y, 2)),
        ("adaptive_avg_pool3d", 3, (1, 3, 4, 4, 4), lambda y: F.adaptive_avg_pool3d(y, 2)),
    ]
    for pool_name, dim, shape, pool_fn in pool_specs:
        caplog.clear()
        batches = [random_inputs(shape) for _ in range(3)]
        eager_prepared, _ = _assert_matches_graph_mode(
            PoolChainModel(dim, pool_fn).eval(), batches, caplog
        )
        fqs = activation_fqs(eager_prepared)
        assert fqs["relu.relu_quantize_output_0"] is fqs[f"{pool_name}_quantize_output_0"]


@pytest.mark.parametrize(
    "case_id",
    [
        "consumer_input_wins_at_relu_boundary",
        "overlapping_linear_edge_precedence",
        "selective_nested_leaf_fuses_with_relu",
        "module_config_on_relu_breaks_conv_relu_pattern",
        "specific_index_and_op_name_on_mul_relu",
        "op_name_overrides_op_type_with_dedup",
        "full_hierarchy_over_fused_patterns",
    ],
)
def test_hierarchical_config_precedence_over_patterns(
    case_id,
    relu_pattern,
    expanded_dtype_allowlist,  # noqa: F811
    caplog,
):
    torch.manual_seed(0)

    if case_id == "consumer_input_wins_at_relu_boundary":

        class TwoLinearRelu(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(4, 4, bias=False)
                self.relu1 = nn.ReLU()
                self.linear2 = nn.Linear(4, 4, bias=False)
                self.relu2 = nn.ReLU()

            def forward(self, x):
                return self.relu2(self.linear2(self.relu1(self.linear1(x))))

        batches = [random_inputs((2, 4)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            TwoLinearRelu().eval(),
            batches,
            caplog,
            global_config=None,
            module_name_configs={
                "linear2": ModuleQuantizerConfig(
                    op_input_spec={"*": _INT4}, op_output_spec=None, op_state_spec=None
                )
            },
            module_type_configs={
                nn.Linear: ModuleQuantizerConfig(
                    op_input_spec=None, op_output_spec={"*": _INT8}, op_state_spec=None
                )
            },
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == {"relu1.relu_quantize_output_0"}
        assert fqs["relu1.relu_quantize_output_0"].dtype == torch.int4
        return

    if case_id == "overlapping_linear_edge_precedence":

        class TwoLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(4, 6)
                self.linear2 = nn.Linear(6, 4)

            def forward(self, x):
                return self.linear2(self.linear1(x))

        batches = [random_inputs((2, 4)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            TwoLinear().eval(),
            batches,
            caplog,
            global_config=None,
            module_name_configs={
                "linear1": ModuleQuantizerConfig(
                    op_state_spec={"weight": default_weight_quantization_spec()},
                    op_input_spec=None,
                    op_output_spec={"*": _INT8},
                ),
                "linear2": ModuleQuantizerConfig(
                    op_state_spec={"weight": default_weight_quantization_spec()},
                    op_input_spec={"*": _INT4},
                    op_output_spec=None,
                ),
            },
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == {"linear1.linear_quantize_output_0"}
        assert fqs["linear1.linear_quantize_output_0"].dtype == torch.int4
        return

    if case_id == "selective_nested_leaf_fuses_with_relu":

        class NestedBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(4, 4)
                self.relu = nn.ReLU()
                self.linear2 = nn.Linear(4, 4)

            def forward(self, x):
                return self.linear2(self.relu(self.linear1(x)))

        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.block1 = NestedBlock()
                self.block2 = NestedBlock()

            def forward(self, x):
                return self.block2(self.block1(x))

        batches = [random_inputs((2, 4)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            NestedModel().eval(),
            batches,
            caplog,
            global_config=None,
            module_name_configs={
                "block1.linear1": ModuleQuantizerConfig(
                    op_state_spec={"weight": default_weight_quantization_spec()},
                    op_input_spec={"*": _INT8},
                    op_output_spec={"*": _INT8},
                )
            },
        )
        assert set(activation_fqs(eager_prepared)) == {
            "block1.linear1.linear_quantize_input",
            "block1.relu.relu_quantize_output_0",
        }
        return

    if case_id == "module_config_on_relu_breaks_conv_relu_pattern":

        class ConvReLU(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 3, padding=1)
                self.relu = nn.ReLU()

            def forward(self, x):
                return self.relu(self.conv(x))

        batches = [random_inputs((1, 3, 6, 6)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            ConvReLU().eval(),
            batches,
            caplog,
            global_config=ModuleQuantizerConfig(
                op_state_spec=None, op_input_spec={"*": _INT8}, op_output_spec=None
            ),
            module_type_configs={
                nn.ReLU: ModuleQuantizerConfig(
                    op_state_spec=None, op_input_spec={"*": _INT4}, op_output_spec=None
                )
            },
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == {"conv.conv2d_quantize_input", "conv.conv2d_quantize_output_0"}
        assert fqs["conv.conv2d_quantize_input"].dtype == torch.int8
        assert fqs["conv.conv2d_quantize_output_0"].dtype == torch.int4
        return

    if case_id == "specific_index_and_op_name_on_mul_relu":
        batches = [random_inputs((2, 4), (2, 4)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            AddLinearMulModel().eval(),
            batches,
            caplog,
            global_config=ModuleQuantizerConfig(
                op_input_spec=None,
                op_output_spec=None,
                op_state_spec=None,
                op_type_config={
                    "add": OpQuantizerConfig(
                        op_input_spec={1: default_activation_quantization_spec()},
                        op_output_spec=None,
                    ),
                    "linear": OpQuantizerConfig(
                        op_input_spec={0: default_activation_quantization_spec()},
                        op_output_spec=None,
                        op_state_spec=None,
                    ),
                    "mul": OpQuantizerConfig(op_input_spec=None),
                },
            ),
        )
        assert set(activation_fqs(eager_prepared)) == {
            "add_quantize_other",
            "linear.linear_quantize_input",
            "simple_mul_model.relu.relu_quantize_output_0",
        }

        caplog.clear()
        eager_op_name, _ = _assert_matches_graph_mode(
            AddLinearMulModel().eval(),
            batches,
            caplog,
            global_config=None,
            module_type_configs={
                SimpleMulOpModel: ModuleQuantizerConfig(
                    op_input_spec=None,
                    op_output_spec=None,
                    op_state_spec=None,
                    op_name_config={r".*mul": OpQuantizerConfig()},
                )
            },
        )
        assert set(activation_fqs(eager_op_name)) == {
            "simple_mul_model.mul_quantize_input",
            "simple_mul_model.mul_quantize_other",
            "simple_mul_model.relu.relu_quantize_output_0",
        }
        return

    if case_id == "op_name_overrides_op_type_with_dedup":

        class TwoFunctionalLinears(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.randn(4, 4))
                self.w2 = nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                return F.linear(F.linear(x, self.w1), self.w2)

        batches = [random_inputs((2, 4)) for _ in range(4)]
        eager_prepared, _ = _assert_matches_graph_mode(
            TwoFunctionalLinears().eval(),
            batches,
            caplog,
            global_config=ModuleQuantizerConfig(
                op_input_spec=None,
                op_output_spec=None,
                op_state_spec=None,
                op_type_config={
                    "linear": OpQuantizerConfig(
                        op_input_spec={"*": _INT4},
                        op_output_spec={"*": _INT4},
                        op_state_spec=None,
                    )
                },
                op_name_config={
                    "linear_1": OpQuantizerConfig(
                        op_input_spec={"*": _INT8},
                        op_output_spec={"*": _INT8},
                        op_state_spec=None,
                    )
                },
            ),
        )
        fqs = activation_fqs(eager_prepared)
        assert set(fqs) == {
            "linear_quantize_input",
            "linear_quantize_output_0",
            "linear_1_quantize_output_0",
        }
        assert fqs["linear_quantize_input"].dtype == torch.int4
        assert fqs["linear_quantize_output_0"].dtype == torch.int8
        assert fqs["linear_1_quantize_output_0"].dtype == torch.int8
        return

    # Full hierarchy across fused patterns:
    # global (int8) < module_type (int4) < parent module_name (int6) < later regex overwrite (int5)
    # < child module_name (int2) < op_type_config (int3) < op_name_config (int7).
    class ComplexPatternModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(16, 16))
            self.w2 = nn.Parameter(torch.randn(48, 16))
            self.add_relu = nn.ReLU()
            self.type_conv = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
            self.backbone = nn.Sequential(
                nn.Conv2d(4, 4, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(4, 4, 3, padding=1),
                nn.ReLU(),
            )
            self.features = nn.Module()
            self.features.decoder = nn.Sequential(nn.Linear(64, 4), nn.ReLU())

        def forward(self, x):
            # Placed first so root Eager op names ("linear", "linear_1") match FX node names.
            x = F.relu(F.linear(x, self.w1))
            x = F.relu(F.linear(x, self.w2)).reshape(-1, 3, 4, 4)
            x = self.add_relu(x + x)
            x = self.type_conv(x)
            x = self.backbone(x)
            return self.features.decoder(x.flatten(1))

    batches = [random_inputs((2, 16)) for _ in range(3)]
    cfg = {
        "global_config": ModuleQuantizerConfig(
            op_state_spec=None,
            op_input_spec=None,
            op_output_spec={"*": _qspec(torch.int8)},
            op_type_config={
                "linear": OpQuantizerConfig(
                    op_input_spec=None,
                    op_output_spec={"*": _qspec(torch.int3)},
                    op_state_spec=None,
                )
            },
            op_name_config={
                "linear_1": OpQuantizerConfig(
                    op_input_spec=None,
                    op_output_spec={"*": _qspec(torch.int7)},
                    op_state_spec=None,
                )
            },
        ),
        "module_type_configs": {
            nn.Conv2d: ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int4)},
            ),
            nn.Linear: ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int16)},
            ),
        },
        "module_name_configs": {
            r"features\.decoder\..*": ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int16)},
            ),
            "backbone": ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int6)},
            ),
            # Later matching regex overwrites the earlier features.decoder.* config.
            r"features\..*": ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int5)},
            ),
            "backbone.2": ModuleQuantizerConfig(
                op_state_spec=None,
                op_input_spec=None,
                op_output_spec={"*": _qspec(torch.int2)},
            ),
        },
    }
    eager_prepared, _ = _assert_matches_graph_mode(
        ComplexPatternModel().eval(), batches, caplog, **cfg
    )
    fqs = activation_fqs(eager_prepared)
    expected_dtypes = {
        "add_relu.relu_quantize_output_0": torch.int8,
        "type_conv.1.relu_quantize_output_0": torch.int4,
        "backbone.1.relu_quantize_output_0": torch.int6,
        "backbone.3.relu_quantize_output_0": torch.int2,
        "flatten_quantize_output_0": torch.int2,
        "features.decoder.1.relu_quantize_output_0": torch.int5,
        "relu_quantize_output_0": torch.int3,
        "relu_1_quantize_output_0": torch.int7,
    }
    assert {name: fq.dtype for name, fq in fqs.items()} == expected_dtypes
    assert fqs["backbone.3.relu_quantize_output_0"] is fqs["flatten_quantize_output_0"]
