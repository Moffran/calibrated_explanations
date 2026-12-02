"""Regression tests for categorical alternative rules (issue #270).

SUT: ``AlternativeExplanation.get_rules()`` via ``WrapCalibratedExplainer``.
Each single-feature categorical alternative must carry the calibrated
prediction and interval of the instance perturbed to the category the rule
names. The oracle is ``predict_proba(..., uq_interval=True)`` on that
perturbed instance, so the tests depend only on public behaviour.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from calibrated_explanations import WrapCalibratedExplainer
from calibrated_explanations.explanations import canonical_rule_indices

pytestmark = pytest.mark.integration

MULTI = 0  # four categories, factual position varies
BINARY = 1  # two categories
NUMERIC = 2
LABELS = {
    MULTI: {0: "red", 1: "green", 2: "blue", 3: "black"},
    BINARY: {0: "no", 1: "yes"},
}


@pytest.fixture(scope="module")
def wrapper():
    rng = np.random.default_rng(270)
    n = 600
    multi = rng.integers(0, 4, n)
    binary = rng.integers(0, 2, n)
    numeric = rng.normal(size=n)
    # Every category value leads to a distinct calibrated outcome so that no
    # alternative collapses onto another category's interval by chance.
    logit = np.array([-3.0, -1.0, 1.0, 3.0])[multi] + 1.5 * binary + 0.5 * numeric
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x = np.column_stack([multi, binary, numeric]).astype(float)
    w = WrapCalibratedExplainer(RandomForestClassifier(n_estimators=50, random_state=0))
    w.fit(x[:300], y[:300])
    w.calibrate(
        x[300:],
        y[300:],
        categorical_features=[MULTI, BINARY],
        categorical_labels=LABELS,
        feature_names=["colour", "flag", "score"],
        seed=0,
    )
    return w


def _oracle(wrapper, instance, changes):
    perturbed = instance.copy()
    for feature, value in changes.items():
        perturbed[0, feature] = value
    proba, (low, high) = wrapper.predict_proba(perturbed, uq_interval=True)
    return float(proba[0, 1]), float(low[0]), float(high[0])


def _rule_triple(rules, i):
    return (
        float(rules["predict"][i]),
        float(rules["predict_low"][i]),
        float(rules["predict_high"][i]),
    )


def _single_rules_for(rules, feature):
    return [
        i for i, f in enumerate(rules["feature"]) if not rules["is_conjunctive"][i] and f == feature
    ]


@pytest.mark.parametrize(
    ("feature", "factual"),
    [(MULTI, 0), (MULTI, 1), (MULTI, 2), (MULTI, 3), (BINARY, 0), (BINARY, 1)],
)
def test_should_match_perturbed_prediction_when_categorical_alternative_is_generated(
    wrapper, feature, factual
):
    # Arrange
    instance = np.array([[1.0, 0.0, 0.25]])
    instance[0, feature] = factual
    factual_triple = _oracle(wrapper, instance, {})

    # Act
    rules = wrapper.explore_alternatives(instance)[0].get_rules()

    # Assert: each rule names a non-factual category, its label matches its
    # value, and its prediction/interval is that category's calibrated output.
    produced = {}
    for i in _single_rules_for(rules, feature):
        value = int(rules["sampled_values"][i])
        assert value != factual
        assert rules["rule"][i].endswith(f"= {LABELS[feature][value]}")
        assert _rule_triple(rules, i) == pytest.approx(_oracle(wrapper, instance, {feature: value}))
        produced[value] = i

    # Every category whose interval differs from the factual one is present;
    # only identical-interval alternatives are filtered.
    expected = {
        v
        for v in LABELS[feature]
        if v != factual and _oracle(wrapper, instance, {feature: v})[1:] != factual_triple[1:]
    }
    assert set(produced) == expected
    assert expected, "dataset must yield at least one alternative"


def test_should_filter_alternative_when_its_interval_equals_the_factual_interval(wrapper):
    # Arrange: perturbing the numeric feature leaves the categorical outputs
    # unchanged, so search for an instance where two categories tie.
    for colour in range(4):
        for score in np.linspace(-2, 2, 9):
            instance = np.array([[colour, 0.0, score]])
            factual = _oracle(wrapper, instance, {})
            ties = [
                v
                for v in range(4)
                if v != colour and _oracle(wrapper, instance, {MULTI: v})[1:] == factual[1:]
            ]
            if ties:
                break
        if ties:
            break
    if not ties:
        pytest.skip("dataset has no identical-interval category tie")

    # Act
    rules = wrapper.explore_alternatives(instance)[0].get_rules()

    # Assert
    values = {int(rules["sampled_values"][i]) for i in _single_rules_for(rules, MULTI)}
    assert not values & set(ties)


def test_should_keep_conjunctions_ranking_and_serialization_consistent_when_categorical(
    wrapper,
):
    # Arrange
    instance = np.array([[0.0, 0.0, 0.25]])
    explanations = wrapper.explore_alternatives(instance)

    # Act
    explanations.add_conjunctions(n_top_features=None, max_rule_size=2)
    rules = explanations[0].get_rules()
    payload = json.loads(json.dumps(explanations.to_json()))["explanations"][0]
    selected = canonical_rule_indices(payload)

    # Assert: categorical-only conjunctions equal the calibrated output of the
    # instance perturbed on both features.
    categorical_conjunctions = [
        i
        for i, f in enumerate(rules["feature"])
        if rules["is_conjunctive"][i] and set(np.atleast_1d(f)) == {MULTI, BINARY}
    ]
    assert categorical_conjunctions
    for i in categorical_conjunctions:
        changes = dict(
            zip(
                (int(f) for f in rules["feature"][i]),
                (int(np.ravel(v)[0]) for v in rules["sampled_values"][i]),
            )
        )
        assert _rule_triple(rules, i) == pytest.approx(_oracle(wrapper, instance, changes))

    # The payload keeps every categorical alternative with its corrected
    # values, and the canonical selection keeps them all (none is
    # identical to the factual output).
    payload_rules = payload["rules"]
    for i in _single_rules_for(rules, MULTI) + _single_rules_for(rules, BINARY):
        match = [
            j
            for j, r in enumerate(payload_rules)
            if r["rule"] == rules["rule"][i] and not r.get("is_conjunctive", False)
        ]
        assert len(match) == 1
        assert match[0] in selected
        stored = payload_rules[match[0]]["rule_prediction"]
        assert (stored["predict"], stored["low"], stored["high"]) == pytest.approx(
            _rule_triple(rules, i)
        )

    # Numeric alternatives are still produced.
    assert _single_rules_for(rules, NUMERIC)
