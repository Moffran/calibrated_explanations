"""Tests for the additive ``metadata.narrative_context`` payload extension (ADR-041, #228)."""

from __future__ import annotations

import copy
import json

import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from calibrated_explanations import RejectPolicySpec
from calibrated_explanations.core.wrap_explainer import WrapCalibratedExplainer
from calibrated_explanations.explanations import CalibratedExplanations
from calibrated_explanations.serialization import from_json, to_json

_SEED = 0
_LEGACY_KEYS = {
    "task",
    "index",
    "explanation_type",
    "prediction",
    "rules",
    "provenance",
    "metadata",
    "schema_version",
}


@pytest.fixture(scope="module")
def binary():
    X, y = make_classification(n_samples=300, n_features=4, random_state=_SEED)
    explainer = WrapCalibratedExplainer(RandomForestClassifier(n_estimators=10, random_state=_SEED))
    explainer.fit(X[:100], y[:100])
    explainer.calibrate(X[100:250], y[100:250])
    return explainer, X[250:]


@pytest.fixture(scope="module")
def multiclass():
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=_SEED,
    )
    explainer = WrapCalibratedExplainer(RandomForestClassifier(n_estimators=10, random_state=_SEED))
    explainer.fit(X[:100], y[:100])
    explainer.calibrate(X[100:250], y[100:250])
    return explainer, X[250:]


@pytest.fixture(scope="module")
def regression():
    X, y = make_regression(n_samples=300, n_features=4, random_state=_SEED)
    explainer = WrapCalibratedExplainer(RandomForestRegressor(n_estimators=10, random_state=_SEED))
    explainer.fit(X[:100], y[:100])
    explainer.calibrate(X[100:250], y[100:250])
    return explainer, X[250:]


def _payloads(explanations):
    return explanations.to_json()["explanations"]


# ---------------------------------------------------------------------------
# metadata.narrative_context (#228)
# ---------------------------------------------------------------------------


def test_should_add_binary_narrative_context_without_changing_existing_keys(binary):
    explainer, X = binary

    payload = _payloads(explainer.explain_factual(X[:2]))[0]

    assert set(payload) == _LEGACY_KEYS
    assert payload["metadata"]["calibration_metadata"] == {"method": "classification"}
    assert payload["metadata"]["model_metadata"] == {"type": "RandomForestClassifier"}
    assert payload["metadata"]["narrative_context"] == {
        "problem_type": "binary_classification",
        "class_index": 1,
        "class_label": "1",
    }


def test_should_name_explained_class_in_multiclass_narrative_context(multiclass):
    explainer, X = multiclass

    payloads = _payloads(explainer.explain_factual(X[:3]))

    predicted = explainer.predict(X[:3])
    for payload, label in zip(payloads, predicted):
        context = payload["metadata"]["narrative_context"]
        assert context["problem_type"] == "multiclass_classification"
        assert context["class_index"] == int(label)


def test_should_carry_percentiles_for_regression_and_threshold_for_probabilistic(regression):
    explainer, X = regression

    plain = _payloads(explainer.explain_factual(X[:1]))[0]["metadata"]["narrative_context"]
    scalar = _payloads(explainer.explain_factual(X[:1], threshold=0.0))[0]["metadata"][
        "narrative_context"
    ]
    interval = _payloads(explainer.explore_alternatives(X[:1], threshold=(-10.0, 10.0)))[0][
        "metadata"
    ]["narrative_context"]

    assert plain == {"problem_type": "regression", "low_high_percentiles": [5.0, 95.0]}
    assert scalar == {"problem_type": "probabilistic_regression", "threshold": 0.0}
    assert interval == {"problem_type": "probabilistic_regression", "threshold": [-10.0, 10.0]}


def test_should_record_reject_state_only_when_a_reject_policy_is_active(binary):
    explainer, X = binary

    without_policy = _payloads(explainer.explain_factual(X[:10]))
    with_policy = explainer.explain_factual(X[:10], reject_policy=RejectPolicySpec.flag())
    payloads = _payloads(with_policy)

    assert all("reject" not in p["metadata"]["narrative_context"] for p in without_policy)
    for explanation, payload in zip(with_policy, payloads):
        reject = payload["metadata"]["narrative_context"]["reject"]
        assert reject["rejected"] is bool(explanation.reject_context.rejected)
        assert reject["reject_type"] == explanation.reject_context.reject_type
        assert reject["prediction_set_size"] == explanation.reject_context.prediction_set_size


def test_should_round_trip_payloads_with_and_without_narrative_context(binary):
    explainer, X = binary
    payload = json.loads(json.dumps(_payloads(explainer.explain_factual(X[:1]))[0]))
    legacy = copy.deepcopy(payload)
    del legacy["metadata"]["narrative_context"]

    restored = to_json(from_json(payload))
    restored_legacy = to_json(from_json(legacy))
    collection = CalibratedExplanations.from_json({"explanations": [payload, legacy]})

    assert restored["metadata"]["narrative_context"] == payload["metadata"]["narrative_context"]
    assert "narrative_context" not in restored_legacy["metadata"]
    assert restored_legacy["rules"] == legacy["rules"]
    assert collection.explanations[0].metadata["narrative_context"]["class_index"] == 1
    assert "narrative_context" not in collection.explanations[1].metadata
