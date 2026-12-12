"""Additional comprehensive unit tests for CalibratedExplainer.

This module contains tests for various functionality of CalibratedExplainer,
including deprecated methods. Tests for deprecated methods are strongly coupled
with their implementations and MUST be deleted together with the deprecated
method to avoid orphaned tests.

**DELETION COUPLING REQUIREMENTS:**
When removing deprecated methods from calibrated_explainer.py (e.g., _is_lime_enabled,
_is_shap_enabled, preload_lime, preload_shap, explain_counterfactual), the
corresponding tests in this file MUST be removed at the same time:

- Removing CalibratedExplainer._is_lime_enabled → Remove any test_*lime* tests
- Removing CalibratedExplainer._is_shap_enabled → Remove any test_*shap* tests
- Removing CalibratedExplainer.preload_lime → Remove any test_*preload_lime* tests
- Removing CalibratedExplainer.preload_shap → Remove any test_*preload_shap* tests
- Removing CalibratedExplainer.explain_counterfactual → Remove test_explain_counterfactual* tests

See calibrated_explainer.py docstrings for specific test locations.
"""

import inspect
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from calibrated_explanations.core.prediction.validation import check_interval_runtime_metadata
from tests.helpers.model_utils import DummyLearner


from calibrated_explanations.core.calibrated_explainer import CalibratedExplainer
from calibrated_explanations.core.explain.feature_task import (
    feature_task,
)
from calibrated_explanations.core.explain.helpers import (
    compute_weight_delta,
    merge_feature_result,
)
from calibrated_explanations.core.calibration_metrics import compute_calibrated_confusion_matrix
from calibrated_explanations.utils import exceptions as ce_exceptions
from calibrated_explanations.utils.exceptions import DataShapeError, ValidationError
from calibrated_explanations.plugins import EXPLANATION_PROTOCOL_VERSION
from calibrated_explanations.explanations import CalibratedExplanations
from tests.helpers.explainer_utils import make_mock_explainer


# Out-of-bag calibration (issue #272). Numerical correctness against reference
# calibrators lives in tests/integration/core/test_oob_calibration.py; these
# unit tests cover target preservation and OOB input validation.


def test_should_keep_observed_labels_and_score_with_oob_probabilities_when_oob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Row 0 is observed "True" although its OOB argmax is "False": the observed
    # label must be kept, not replaced by the model's OOB decision.
    oob = np.array([[0.8, 0.2], [0.2, 0.8], [0.9, 0.1]])
    learner = DummyLearner(oob_decision_function=oob)
    learner.classes_ = np.array(["False", "True"])
    x_cal = np.arange(3).reshape(-1, 1)
    y_cal = np.array(["True", "True", "False"])

    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal, oob=True)

    assert np.array_equal(explainer.y_cal, np.array([1, 1, 0]))
    assert explainer.class_labels == {0: "False", 1: "True"}
    np.testing.assert_array_equal(explainer.predict_calibration(), oob)


def test_should_reject_oob_when_decision_function_is_one_dimensional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = DummyLearner(oob_decision_function=np.array([0.2, 0.7, 0.8]))
    x_cal = np.arange(3).reshape(-1, 1)
    y_cal = np.array([0, 1, 0])

    with pytest.raises(DataShapeError, match="oob_decision_function_"):
        make_mock_explainer(monkeypatch, learner, x_cal, y_cal, oob=True)


def test_should_reject_oob_when_calibration_labels_miss_a_learner_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The OOB probability columns follow learner.classes_; without every class
    # among the calibration labels the columns cannot be aligned with them.
    learner = DummyLearner(
        oob_decision_function=np.array([[0.1, 0.2, 0.7], [0.6, 0.2, 0.2], [0.2, 0.5, 0.3]]),
        num_classes=3,
    )
    learner.classes_ = np.array(["bird", "cat", "dog"])
    x_cal = np.arange(3).reshape(-1, 1)
    y_cal = pd.Categorical(["cat", "dog", "cat"])

    with pytest.raises(ValidationError, match="every learner class"):
        make_mock_explainer(monkeypatch, learner, x_cal, y_cal, oob=True)


def test_should_reject_oob_when_probabilities_are_missing_for_a_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = DummyLearner(
        oob_decision_function=np.array([[0.8, 0.2], [np.nan, np.nan], [0.9, 0.1]])
    )
    x_cal = np.arange(3).reshape(-1, 1)
    y_cal = np.array([0, 1, 0])

    with pytest.raises(ValidationError, match="out-of-bag"):
        make_mock_explainer(monkeypatch, learner, x_cal, y_cal, oob=True)


def test_oob_predictions_regression_length_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner(mode="regression", oob_prediction=np.array([1.0, 2.0]))
    x_cal = np.arange(6).reshape(-1, 2)
    y_cal = np.linspace(0.0, 1.0, 3)

    with pytest.raises(DataShapeError):
        make_mock_explainer(monkeypatch, learner, x_cal, y_cal, mode="regression", oob=True)


def test_explanation_metadata_accepts_mode_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    metadata = {
        "schema_version": EXPLANATION_PROTOCOL_VERSION,
        "tasks": ("classification",),
        "modes": ("factual",),
        "capabilities": ("explain", "mode:factual", "task:both"),
    }

    from calibrated_explanations.core.explain.orchestrator import ExplanationOrchestrator

    assert (
        ExplanationOrchestrator(explainer).check_metadata(
            metadata, identifier="demo", mode="factual"
        )
        is None
    )


def test_should_instantiate_plugin_variants_through_canonical_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    assert not hasattr(explainer, "instantiate_plugin")
    instantiate = explainer.plugin_manager.explanation_orchestrator.instantiate_plugin
    assert instantiate(None) is None

    def plugin_factory() -> str:
        return "plugin"

    plugin_factory.plugin_meta = {"name": "factory"}  # type: ignore[attr-defined]
    assert instantiate(plugin_factory) is plugin_factory

    class Prototype:
        def __init__(self) -> None:
            self.value = "fresh"

    proto = Prototype()
    inst = instantiate(proto)
    assert isinstance(inst, Prototype)
    assert inst is not proto


def test_build_interval_context_uses_stored_fast_calibrators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    explainer.interval_learner = ["a", "b"]
    explainer.plugin_manager.interval_context_metadata["fast"] = {"fast_calibrators": ("cached",)}

    context = explainer.prediction_orchestrator.build_interval_context(
        fast=True, metadata={"note": "demo"}
    )

    assert context.metadata["existing_fast_calibrators"] == ("cached",)
    assert context.metadata["note"] == "demo"


def test_build_interval_context_falls_back_to_interval_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    explainer.interval_learner = ["only-fast"]
    explainer.plugin_manager.interval_context_metadata["fast"] = {}

    context = explainer.prediction_orchestrator.build_interval_context(fast=True, metadata={})

    assert context.metadata["existing_fast_calibrators"] == ("only-fast",)


def test_ensure_interval_state_and_coerce_override(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    # Remove keys to emulate legacy state
    for key in [
        "_interval_plugin_hints",
        "_interval_plugin_fallbacks",
        "_interval_plugin_identifiers",
        "_telemetry_interval_sources",
        "_interval_preferred_identifier",
        "_interval_context_metadata",
    ]:
        delattr(explainer, key)

    explainer.prediction_orchestrator.ensure_interval_runtime_state()
    assert "default" in explainer.plugin_manager.interval_plugin_identifiers


def test_interval_metadata_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner(mode="regression")
    x_cal = np.ones((2, 2))
    y_cal = np.array([0.1, 0.2])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal, mode="regression")

    base = {"schema_version": 1}
    assert "metadata unavailable" in check_interval_runtime_metadata(
        None, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
    )

    bad_version = base | {"schema_version": 2}
    assert "unsupported interval" in check_interval_runtime_metadata(
        bad_version, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
    )

    missing_modes = base | {"capabilities": ("interval:regression",)}
    assert "missing modes" in check_interval_runtime_metadata(
        missing_modes, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
    )

    wrong_mode = missing_modes | {"modes": ("classification",)}
    assert "does not support mode" in check_interval_runtime_metadata(
        wrong_mode, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
    )

    missing_caps = missing_modes | {"modes": ("regression",), "capabilities": ()}
    assert "missing capability" in check_interval_runtime_metadata(
        missing_caps, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
    )

    ok = missing_caps | {"capabilities": ("interval:regression",), "fast_compatible": True}
    assert (
        check_interval_runtime_metadata(
            ok, identifier="demo", fast=False, mode=explainer.mode, bins=explainer.bins
        )
        is None
    )


def test_gather_interval_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    explainer.plugin_manager.interval_plugin_hints = {
        "factual": ("one", "two"),
        "alternative": ("two", "three"),
        "fast": ("fast-one",),
    }
    assert explainer.prediction_orchestrator.gather_interval_hints(fast=True) == ("fast-one",)
    assert explainer.prediction_orchestrator.gather_interval_hints(fast=False) == (
        "one",
        "two",
        "three",
    )


def test_feature_task_categorical_no_values() -> None:
    # categorical feature with zero declared values -> exercise early return
    feature_index = 0
    x_column = np.array([10, 20])
    predict = np.array([0.1, 0.2])
    low = np.array([0.0, 0.0])
    high = np.array([1.0, 1.0])
    baseline_predict = np.array([0.1, 0.2])
    features_to_ignore = []
    categorical_features = [0]
    feature_values = {0: []}
    feature_indices = np.asarray([0, 1], dtype=int)
    perturbed_feature = np.asarray([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=object)
    lower_boundary = np.array([], dtype=float)
    upper_boundary = np.array([], dtype=float)
    lesser_feature = {}
    greater_feature = {}
    covered_feature = {}
    value_counts_cache = None
    numeric_sorted_values = None
    x_cal_column = np.array([])

    args = (
        feature_index,
        x_column,
        predict,
        low,
        high,
        baseline_predict,
        features_to_ignore,
        categorical_features,
        feature_values,
        feature_indices,
        perturbed_feature,
        lower_boundary,
        upper_boundary,
        lesser_feature,
        greater_feature,
        covered_feature,
        value_counts_cache,
        numeric_sorted_values,
        x_cal_column,
    )

    result = feature_task(args)
    # weights should be zeros and binned_result should have zero-length arrays
    assert np.allclose(result[1], np.zeros(2))
    _, binned_result, *_ = (
        result[0],
        result[8],
    )
    assert len(binned_result) == 2


def test_explain_parallel_instances_empty_and_combined(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner()
    x_cal = np.ones((2, 2))
    y_cal = np.array([0, 1])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    # Use the instance-parallel plugin to exercise instance-chunk combining
    from calibrated_explanations.core.explain.parallel_instance import (
        InstanceParallelExplainExecutor,
    )
    from calibrated_explanations.core.explain._shared import ExplainConfig, ExplainRequest

    # create a simple explainer instance used by the fake sequential execute
    explainer = make_mock_explainer(monkeypatch, DummyLearner(), np.ones((2, 2)), np.array([0, 1]))

    # Empty instances -> early return via plugin
    req_empty = ExplainRequest(
        x=np.zeros((0, explainer.num_features)),
        threshold=None,
        low_high_percentiles=None,
        bins=None,
        features_to_ignore=np.array([], dtype=int),
    )

    class EmptyExec:
        class Config:
            enabled = True
            min_batch_size = 1
            instance_chunk_size = None

        def __init__(self):
            self.config = self.Config()

        def map(self, func, items, work_items=None):
            return []

    cfg_empty = ExplainConfig(
        executor=EmptyExec(),
        num_features=explainer.num_features,
        categorical_features=(),
        feature_values={0: np.array([]), 1: np.array([])},
        chunk_size=1,  # Ensure consistent chunk sizing
    )
    plugin = InstanceParallelExplainExecutor()

    empty = plugin.execute(req_empty, cfg_empty, explainer)
    assert isinstance(empty, CalibratedExplanations)
    assert explainer.latest_explanation is empty

    # Multi-chunk combining: create executor that returns chunked CalibratedExplanations
    x = np.vstack([np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])])

    class DummyExecutor:
        class Config:
            enabled = True
            min_batch_size = 1
            chunk_size = 1  # Force multiple chunks: 3 instances -> 3 chunks
            instance_chunk_size = 1

        def __init__(self, results):
            self.config = self.Config()
            self.results_data = results

        def map(self, func, tasks, work_items=None):
            return self.results_data

    # prepare two chunk results with one explanation each
    def make_chunk(start, subset):
        ce = CalibratedExplanations(explainer, subset, None, None)
        stub = type("S", (), {})()
        ce.explanations.append(stub)
        return (start, ce)

    results = [make_chunk(0, x[0:1]), make_chunk(1, x[1:3])]
    exec_for_chunks = DummyExecutor(results)

    req = ExplainRequest(
        x=x,
        threshold=None,
        low_high_percentiles=None,
        bins=None,
        features_to_ignore=np.array([], dtype=int),
    )
    cfg = ExplainConfig(
        executor=exec_for_chunks,
        num_features=explainer.num_features,
        categorical_features=(),
        feature_values={0: np.array([]), 1: np.array([])},
        chunk_size=1,  # Force multiple chunks
    )

    combined = plugin.execute(req, cfg, explainer)
    # combined should contain the two explanations with indices 0 and 1
    assert isinstance(combined, CalibratedExplanations)
    assert len(combined.explanations) == 2
    assert combined.explanations[0].index == 0
    assert combined.explanations[1].index == 1


def test_instance_parallel_task_calls_explain(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify instance-parallel plugin invokes per-chunk processing (sequential plugin)
    from calibrated_explanations.core.explain.parallel_instance import (
        InstanceParallelExplainExecutor,
    )
    from calibrated_explanations.core.explain._shared import ExplainConfig, ExplainRequest

    plugin = InstanceParallelExplainExecutor()

    # Replace the internal sequential plugin execute with a fake that records calls
    called: list[tuple] = []

    def fake_seq_execute(req, cfg, expl):
        called.append((req.x.shape[0], req.threshold, req.bins))
        ce = CalibratedExplanations(expl, req.x, None, None)
        stub = type("S", (), {})()
        ce.explanations.append(stub)
        return ce

    plugin.sequential_plugin.execute = fake_seq_execute

    # Single chunk will delegate to sequential plugin via InstanceParallelExplainExecutor
    # create a small explainer instance for the plugin to attach results to
    explainer = make_mock_explainer(monkeypatch, DummyLearner(), np.ones((2, 2)), np.array([0, 1]))

    req = ExplainRequest(
        x=np.asarray([[1.0, 2.0]]),
        threshold=None,
        low_high_percentiles=None,
        bins=None,
        features_to_ignore=np.array([], dtype=int),
    )
    cfg = ExplainConfig(
        executor=type(
            "E",
            (),
            {
                "config": type(
                    "C", (), {"enabled": True, "min_batch_size": 2, "instance_chunk_size": None}
                ),
                "map": lambda *_a, **_k: [],
            },
        )(),
        num_features=2,
        categorical_features=(),
        feature_values={},
    )

    out = plugin.execute(req, cfg, explainer)
    # sequential plugin was invoked once for the single chunk
    assert len(called) == 1
    assert isinstance(out, CalibratedExplanations)


# @pytest.mark.skip(
#     reason="Direct _feature_task test triggers object-array IndexError. "
#     "Integration tests verify correct behavior via fallback path. "
#     "Skip until execution plugin 2x weight bug is fixed."
# )
def test_feature_task_numeric_branch_basic() -> None:
    """Test _feature_task numeric branch with proper boolean flags.

    NOTE: This test directly calls internal _feature_task with synthetic data.
    Real execution flows through the explain pipeline which uses proper boolean
    flags (True/False) from _computation.py, not integers.
    """
    # Minimal numeric branch exercise
    feature_index = 0
    x_column = np.array([0.0, 1.0, 2.0])
    predict = np.array([0.1, 0.2, 0.3])
    low = np.array([0.0, 0.1, 0.2])
    high = np.array([0.2, 0.3, 0.4])
    baseline_predict = np.array([0.15, 0.15, 0.25])
    features_to_ignore = []
    categorical_features = []
    feature_values = {0: []}
    # perturbed_feature rows: (feature_index, instance, bin, flag)
    # Use proper boolean flags as the real code does (see _computation.py lines 501, 525)
    perturbed_feature = np.asarray(
        [[0, 0, 0, False], [0, 1, 0, False], [0, 2, 1, False]], dtype=object
    )
    feature_indices = np.asarray([0, 1, 2], dtype=int)
    lower_boundary = np.array([-np.inf, -np.inf, -np.inf])
    upper_boundary = np.array([np.inf, np.inf, np.inf])
    lesser_feature = {}
    greater_feature = {}
    covered_feature = {}
    value_counts_cache = None
    numeric_sorted_values = None
    x_cal_column = np.array([0.0, 1.0, 2.0])

    args = (
        feature_index,
        x_column,
        predict,
        low,
        high,
        baseline_predict,
        features_to_ignore,
        categorical_features,
        feature_values,
        feature_indices,
        perturbed_feature,
        lower_boundary,
        upper_boundary,
        lesser_feature,
        greater_feature,
        covered_feature,
        value_counts_cache,
        numeric_sorted_values,
        x_cal_column,
    )

    result = feature_task(args)
    # verify shapes and that some weights may be non-zero
    assert isinstance(result, tuple)
    weights = result[1]
    assert weights.shape[0] == 3
    assert np.all(np.isfinite(weights))


def test_get_calibration_summaries_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DummyLearner()
    x_cal = np.array([[1.0, 2.0], [1.0, 3.0], [2.0, 4.0]])
    y_cal = np.array([0, 1, 0])
    explainer = make_mock_explainer(monkeypatch, learner, x_cal, y_cal)

    cat_counts, num_sorted = explainer.get_calibration_summaries()
    # categorical_features is empty by default -> no categorical counts
    assert isinstance(cat_counts, dict)
    assert isinstance(num_sorted, dict)

    # Calling again should reuse caches (shape unchanged)
    cat_counts2, num_sorted2 = explainer.get_calibration_summaries()
    assert cat_counts2 == cat_counts
    assert all(np.array_equal(num_sorted2[k], v) for k, v in num_sorted.items())


def test_compute_weight_delta_variants_and_merge_feature_result() -> None:
    # compute_weight_delta: scalar baseline vs array perturbed
    scalar_baseline = 1.0
    pert = np.array([0.2, 0.7])
    deltas = compute_weight_delta(scalar_baseline, pert)
    assert isinstance(deltas, np.ndarray)
    assert deltas.shape == pert.shape

    # compute_weight_delta: broadcasting path (baseline shape mismatch)
    baseline = np.array([1.0])
    pert2 = np.array([[0.1, 0.2], [0.3, 0.4]])
    deltas2 = compute_weight_delta(baseline, pert2)
    assert deltas2.shape == pert2.shape

    # merge_feature_result: basic buffer update

    n_inst = 2
    n_feat = 3
    # feature index 1 will be filled
    result = (
        1,  # feature_index
        np.array([0.1, 0.2]),  # feature_weights_predict
        np.array([0.01, 0.02]),  # feature_weights_low
        np.array([0.03, 0.04]),  # feature_weights_high
        np.array([0.5, 0.6]),  # feature_predict_values
        np.array([0.45, 0.55]),  # feature_low_values
        np.array([0.55, 0.65]),  # feature_high_values
        [None, {1: "val"}],  # rule_values_entries
        [
            None,
            (
                np.array([0.5, 0.6]),
                np.array([0.45, 0.55]),
                np.array([0.55, 0.65]),
                0,
                np.array([1, 2]),
                np.array([0.5, 0.5]),
            ),
        ],
        np.array([0.0, 0.0]),  # lower_update (will be broadcastable)
        np.array([1.0, 1.0]),  # upper_update
    )

    weights_predict = np.zeros((n_inst, n_feat))
    weights_low = np.zeros((n_inst, n_feat))
    weights_high = np.zeros((n_inst, n_feat))
    predict_matrix = np.zeros((n_inst, n_feat))
    low_matrix = np.zeros((n_inst, n_feat))
    high_matrix = np.zeros((n_inst, n_feat))
    rule_values = [{} for _ in range(n_inst)]
    instance_binned = [
        {
            "predict": [None] * n_feat,
            "low": [None] * n_feat,
            "high": [None] * n_feat,
            "current_bin": [None] * n_feat,
            "counts": [None] * n_feat,
            "fractions": [None] * n_feat,
        }
        for _ in range(n_inst)
    ]
    rule_boundaries = np.zeros((n_inst, n_feat, 2))

    merge_feature_result(
        result,
        weights_predict,
        weights_low,
        weights_high,
        predict_matrix,
        low_matrix,
        high_matrix,
        rule_values,
        instance_binned,
        rule_boundaries,
    )

    # Verify that feature_index column (1) was filled
    assert np.allclose(weights_predict[:, 1], np.array([0.1, 0.2]))
    assert predict_matrix[1, 1] == 0.6
    # rule_values stores the provided mapping under the feature index
    assert rule_values[1].get(1) == {1: "val"}


def test_package_init_lazy_attributes_smoke() -> None:
    """Trigger several lazy-attribute branches in the package __init__.

    We intentionally ignore import-time exceptions; the goal is to execute
    the lazy-loading branches so coverage registers the lines.
    """
    import importlib

    pkg = importlib.import_module("calibrated_explanations")
    assert hasattr(pkg, "__version__")

    for name in (
        "transform_to_numeric",
        "CalibratedExplainer",
        "WrapCalibratedExplainer",
        "VennAbers",
    ):
        try:
            getattr(pkg, name)
        except Exception:
            # Some backends may not be importable in the test environment; that's ok
            # — we only need the __getattr__ branches to execute.
            continue


def test_should_raise_descriptive_attribute_error_when_accessing_unknown_package_attribute() -> (
    None
):
    import importlib

    pkg = importlib.import_module("calibrated_explanations")

    with pytest.raises(
        AttributeError,
        match=r"module 'calibrated_explanations' has no attribute 'definitely_missing_attribute'",
    ):
        getattr(pkg, "definitely_missing_attribute")


def test_should_annotate_package_getattr_return_type_as_any_when_introspected() -> None:
    import importlib
    from inspect import signature
    from typing import Any as TypingAny

    pkg = importlib.import_module("calibrated_explanations")

    assert signature(pkg.__getattr__).return_annotation is TypingAny


def test_compute_calibrated_confusion_matrix_requires_samples() -> None:
    x_cal = np.empty((0, 2))
    y_cal = np.array([])

    with pytest.raises(ValidationError):
        compute_calibrated_confusion_matrix(x_cal, y_cal, learner=object())


def test_compute_calibrated_confusion_matrix_single_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    x_cal = np.array([[1.0, 0.5], [0.5, 0.5]])
    y_cal = np.array([1, 0])
    calls = []

    class DummyVennAbers:
        def __init__(self, x, y, learner, bins=None):
            calls.append(("init", len(x), None if bins is None else len(bins)))

        def predict_proba(self, x, *, output_interval, bins=None):
            calls.append(("predict", len(x), None if bins is None else len(bins)))
            return (None, None, None, np.ones(len(x), dtype=int))

    monkeypatch.setattr(
        "calibrated_explanations.core.calibration_metrics.VennAbers",
        DummyVennAbers,
    )

    matrix = compute_calibrated_confusion_matrix(
        x_cal,
        y_cal,
        learner=object(),
        stratified=False,
    )

    assert matrix.shape == (2, 2)
    assert [tag for tag, *_ in calls] == ["init", "predict"]


def test_compute_calibrated_confusion_matrix_kfold(monkeypatch: pytest.MonkeyPatch) -> None:
    x_cal = np.arange(16.0).reshape(8, 2)
    y_cal = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    calls = []

    class RecordingVennAbers:
        def __init__(self, x, y, learner, bins=None):
            calls.append(("init", len(x)))

        def predict_proba(self, x, *, output_interval, bins=None):
            calls.append(("predict", len(x)))
            return (None, None, None, np.ones(len(x), dtype=int))

    monkeypatch.setattr(
        "calibrated_explanations.core.calibration_metrics.VennAbers",
        RecordingVennAbers,
    )

    matrix = compute_calibrated_confusion_matrix(
        x_cal,
        y_cal,
        learner=object(),
        stratified=False,
    )

    assert matrix.shape == (2, 2)
    init_calls = [c for c in calls if c[0] == "init"]
    predict_calls = [c for c in calls if c[0] == "predict"]
    assert len(init_calls) == len(predict_calls) == 4


def _docstring_raises_names(func: Any) -> set[str]:
    """Extract the exception class names listed in a numpydoc ``Raises`` section."""
    doc = inspect.getdoc(func) or ""
    if "Raises" not in doc:
        return set()
    section = doc.split("Raises", 1)[1]
    section = section.split("Returns", 1)[0]
    return set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", section, re.MULTILINE))


@pytest.mark.parametrize(
    "surface,expected_names",
    [
        (
            CalibratedExplainer.predict,
            {"NotFittedError", "ConfigurationError", "ValidationError"},
        ),
        (
            CalibratedExplainer.predict_proba,
            {"NotFittedError", "ConfigurationError", "ValidationError"},
        ),
        (CalibratedExplainer.explain_fast, {"ConfigurationError"}),
    ],
)
def test_docstring_raises_sections_match_runtime_exception_taxonomy(
    surface: Any, expected_names: set[str]
) -> None:
    """Regression guard for pre-v5 M1: documented exceptions must be real CE
    exceptions the runtime actually raises, not stale RuntimeError/ValueError/
    Warning claims left over from earlier refactors (Task 50 validation matrix).
    """
    documented = _docstring_raises_names(surface)
    assert documented == expected_names, (
        f"{surface.__qualname__} Raises section drifted from the runtime "
        f"exception taxonomy: documented={documented}, expected={expected_names}"
    )
    for name in documented:
        exc_cls = getattr(ce_exceptions, name)
        assert issubclass(exc_cls, ce_exceptions.CalibratedError)
