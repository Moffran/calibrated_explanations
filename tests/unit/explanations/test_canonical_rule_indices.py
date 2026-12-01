"""ADR-042 D17: ``canonical_rule_indices`` on stored payloads.

Two groups of tests:

* semantics on small hand-written payloads (ranking keys, knobs, ``filter_top``,
  ties, non-finite values and errors), moved here from the ``NarrativeSpec``
  ranking tests so that they survive its removal (#230);
* parity (D17.11): on real explanations, the indices equal the rules the live
  single-explanation plot hands to its renderer and the rules the narrative
  describes, before and after a JSON round trip.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

from calibrated_explanations.core.narrative_generator import NarrativeGenerator
from calibrated_explanations.core.wrap_explainer import WrapCalibratedExplainer
from calibrated_explanations.explanations import canonical_rule_indices
from calibrated_explanations.explanations import explanation as explanation_module
from calibrated_explanations.explanations import explanations as explanations_module
from calibrated_explanations.utils.exceptions import ValidationError

_SEED = 0


# ---------------------------------------------------------------------------
# Hand-written payloads
# ---------------------------------------------------------------------------


def _alternative_payload(context=None, base=0.6):
    """Classification alternative from the ADR-042 Appendix A example (base 0.6)."""
    predict, low, high = [0.2, 0.75, 0.8], [0.05, 0.74, 0.7], [0.45, 0.76, 0.9]
    rules = [
        {
            "feature": i,
            "rule": f"r{i}",
            "rule_weight": {"predict": p - base, "low": lo - base, "high": hi - base},
            "rule_prediction": {"predict": p, "low": lo, "high": hi},
        }
        for i, (p, lo, hi) in enumerate(zip(predict, low, high))
    ]
    metadata = {"narrative_context": context} if context is not None else None
    return {
        "task": "classification",
        "index": 0,
        "explanation_type": "alternative",
        "prediction": {"predict": base, "low": 0.5, "high": 0.9},
        "rules": rules,
        "metadata": metadata,
    }


def _factual_payload(weights, explanation_type="factual"):
    return {
        "task": "regression",
        "index": 0,
        "explanation_type": explanation_type,
        "prediction": {"predict": 1.0, "low": 0.0, "high": 2.0},
        "rules": [
            {"feature": i, "rule": f"r{i}", "rule_weight": dict(zip(("predict", "low", "high"), w))}
            for i, w in enumerate(weights)
        ],
        "metadata": None,
    }


def _names(payload, indices):
    return [payload["rules"][i]["rule"] for i in indices]


_TIED_FACTUAL = [
    (0.3, 0.0, 0.6),  # r0: |w| 0.3, wide
    (-0.5, -0.6, -0.4),  # r1: strongest
    (0.3, 0.25, 0.35),  # r2: |w| 0.3, narrower than r0
    (-0.3, -0.35, -0.25),  # r3: ties r2 exactly, higher index
]


@pytest.mark.parametrize("explanation_type", ["factual", "fast"])
def test_should_order_factual_rules_by_magnitude_then_narrower_width_then_index(
    explanation_type,
):
    payload = _factual_payload(_TIED_FACTUAL, explanation_type)

    assert _names(payload, canonical_rule_indices(payload)) == ["r1", "r2", "r3", "r0"]
    assert canonical_rule_indices(payload, rnk_metric="feature_weight") == [1, 2, 3, 0]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, ["r1", "r2", "r0"]),
        ({"rnk_metric": "ensured", "rnk_weight": 0.5}, ["r1", "r2", "r0"]),
        ({"rnk_metric": "feature_weight"}, ["r0", "r2", "r1"]),
        ({"rnk_weight": -0.5}, ["r0", "r1", "r2"]),
        ({"rnk_metric": "uncertainty"}, ["r1", "r2", "r0"]),
    ],
)
def test_should_order_alternatives_by_the_adr042_ranking(kwargs, expected):
    payload = _alternative_payload()

    assert _names(payload, canonical_rule_indices(payload, **kwargs)) == expected


def test_should_orient_probabilities_to_the_predicted_class():
    # With base 0.4 the predicted class is 0, so a low probability is supportive.
    payload = _alternative_payload(base=0.4)

    assert _names(payload, canonical_rule_indices(payload, rnk_weight=1.0)) == ["r0", "r1", "r2"]


def test_should_treat_probabilistic_regression_like_classification():
    payload = _alternative_payload(
        context={"problem_type": "probabilistic_regression", "threshold": 0.5}
    )
    payload["task"] = "regression"

    assert canonical_rule_indices(payload) == canonical_rule_indices(_alternative_payload())


def test_should_rank_plain_regression_alternatives_on_raw_values():
    payload = _alternative_payload(context={"problem_type": "regression"}, base=0.4)
    payload["task"] = "regression"

    # No orientation: the highest raw prediction ranks first under rnk_weight=1.
    assert _names(payload, canonical_rule_indices(payload, rnk_weight=1.0)) == ["r2", "r1", "r0"]


@pytest.mark.parametrize(
    ("filter_top", "expected"),
    [(None, [1, 2, 3, 0]), (0, []), (2, [1, 2]), (4, [1, 2, 3, 0]), (np.int64(9), [1, 2, 3, 0])],
)
def test_should_select_a_prefix_of_the_canonical_order(filter_top, expected):
    assert canonical_rule_indices(_factual_payload(_TIED_FACTUAL), filter_top=filter_top) == (
        expected
    )


def test_should_remove_base_identical_alternatives_after_the_prefix():
    payload = _alternative_payload()
    # r1 now reproduces the base prediction and has the largest |weight|, so it ranks
    # first under feature_weight (r1, r0, r2) and is then removed.
    payload["rules"][1]["rule_prediction"] = dict(payload["prediction"])
    payload["rules"][1]["rule_weight"] = {"predict": 0.5, "low": 0.5, "high": 0.5}

    assert canonical_rule_indices(payload, rnk_metric="feature_weight") == [0, 2]
    # The prefix is taken first, so filtering can return fewer than filter_top.
    assert canonical_rule_indices(payload, rnk_metric="feature_weight", filter_top=1) == []
    assert canonical_rule_indices(payload, rnk_metric="feature_weight", filter_top=2) == [0]
    assert 1 not in canonical_rule_indices(payload)


def test_should_keep_zero_weight_factual_rules():
    payload = _factual_payload([(0.0, 0.0, 0.0), (0.2, 0.1, 0.3)])

    assert canonical_rule_indices(payload) == [1, 0]


def test_should_rank_nan_last_and_open_endpoints_as_infinitely_wide():
    payload = _factual_payload(
        [
            (float("nan"), 0.0, 0.1),  # r0: NaN ranks last
            (0.3, "-inf", 0.4),  # r1: open endpoint -> infinitely wide
            (-0.3, -0.4, -0.2),  # r2: same |w|, bounded, wins the tie
            ("inf", 0.0, "inf"),  # r3: infinite magnitude ranks first
        ]
    )

    assert canonical_rule_indices(payload) == [3, 2, 1, 0]


def test_should_rank_one_sided_alternatives_after_every_finite_score():
    payload = _alternative_payload(context={"problem_type": "regression"})
    payload["task"] = "regression"
    payload["prediction"] = {"predict": 0.6, "low": "-inf", "high": 0.9}
    payload["rules"][1]["rule_prediction"]["low"] = "-inf"

    assert _names(payload, canonical_rule_indices(payload)) == ["r2", "r0", "r1"]


def test_should_accept_payloads_after_a_json_round_trip_and_not_mutate_them():
    payload = _alternative_payload(context={"problem_type": "binary_classification"})
    original = copy.deepcopy(payload)

    result = canonical_rule_indices(json.loads(json.dumps(payload)))

    assert result == canonical_rule_indices(payload) == [1, 2, 0]
    assert payload == original


@pytest.mark.parametrize("rules", [None, []])
def test_should_return_nothing_for_an_empty_rule_set(rules):
    payload = _factual_payload([])
    payload["rules"] = rules

    assert canonical_rule_indices(payload, filter_top=3) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rnk_metric": "ensured"},
        {"rnk_metric": "uncertainty"},
        {"filter_top": -1},
        {"filter_top": 1.5},
        {"filter_top": True},
    ],
)
def test_should_reject_invalid_arguments_for_factual_payloads(kwargs):
    with pytest.raises(ValidationError):
        canonical_rule_indices(_factual_payload(_TIED_FACTUAL), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"rnk_metric": "magnitude"}, {"rnk_weight": 1.5}, {"rnk_weight": float("nan")}],
)
def test_should_reject_invalid_arguments_for_alternative_payloads(kwargs):
    with pytest.raises(ValidationError):
        canonical_rule_indices(_alternative_payload(), **kwargs)


def test_should_require_context_for_ensured_ranking_of_regression_alternatives():
    payload = _alternative_payload()
    payload["task"] = "regression"

    with pytest.raises(ValidationError, match="narrative_context"):
        canonical_rule_indices(payload)
    with pytest.raises(ValidationError, match="narrative_context"):
        canonical_rule_indices(payload, rnk_metric="uncertainty")
    assert _names(payload, canonical_rule_indices(payload, rnk_metric="feature_weight")) == [
        "r0",
        "r2",
        "r1",
    ]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(explanation_type="global"),
        lambda p: p.update(explanation_type=None),
        lambda p: p["rules"][0].pop("rule_weight"),
        lambda p: p["rules"][0].pop("rule_prediction"),
        lambda p: p["rules"][0]["rule_weight"].update(low="0.1"),
        lambda p: p["rules"][0]["rule_prediction"].update(high=None),
        lambda p: p["rules"][0]["rule_prediction"].update(predict=True),
        lambda p: p.update(prediction=None),
        lambda p: p.update(rules={"rule": ["r0"]}),
        lambda p: p["rules"].append("r3"),
    ],
)
def test_should_reject_missing_or_non_numeric_semantics(mutate):
    payload = _alternative_payload()
    mutate(payload)

    with pytest.raises(ValidationError):
        canonical_rule_indices(payload)


def test_should_reject_a_payload_that_is_not_a_mapping():
    with pytest.raises(ValidationError):
        canonical_rule_indices([_factual_payload(_TIED_FACTUAL)])


# ---------------------------------------------------------------------------
# Parity with the live plot and narrative selection (D17.11)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary():
    x, y = make_classification(n_samples=300, n_features=5, n_informative=3, random_state=_SEED)
    explainer = WrapCalibratedExplainer(RandomForestClassifier(n_estimators=10, random_state=_SEED))
    explainer.fit(x[:100], y[:100])
    explainer.calibrate(x[100:250], y[100:250])
    return explainer, x[250:253]


@pytest.fixture(scope="module")
def binary_with_ties():
    """A depth-2 tree uses few of six features, so several rules tie exactly."""
    x, y = make_classification(n_samples=300, n_features=6, n_informative=3, random_state=_SEED)
    explainer = WrapCalibratedExplainer(DecisionTreeClassifier(max_depth=2, random_state=_SEED))
    explainer.fit(x[:100], y[:100])
    explainer.calibrate(x[100:250], y[100:250])
    return explainer, x[250:252]


@pytest.fixture(scope="module")
def multiclass():
    x, y = make_classification(
        n_samples=300, n_features=4, n_informative=3, n_redundant=0, n_classes=3, random_state=_SEED
    )
    explainer = WrapCalibratedExplainer(RandomForestClassifier(n_estimators=10, random_state=_SEED))
    explainer.fit(x[:100], y[:100])
    explainer.calibrate(x[100:250], y[100:250])
    return explainer, x[250:252]


@pytest.fixture(scope="module")
def regression():
    x, y = make_regression(n_samples=300, n_features=4, noise=5.0, random_state=_SEED)
    explainer = WrapCalibratedExplainer(RandomForestRegressor(n_estimators=10, random_state=_SEED))
    explainer.fit(x[:100], y[:100])
    explainer.calibrate(x[100:250], y[100:250])
    return explainer, x[250:252], float(np.median(y[100:250]))


@pytest.fixture
def plot_selection(monkeypatch):
    """Record the rule indices each single-explanation plot hands to its renderer."""
    calls = []

    def _record(strongest_last):
        def _renderer(_explanation, *args, **_kwargs):
            selected = [int(i) for i in args[3]]
            calls.append(selected[::-1] if strongest_last else selected)

        return _renderer

    # Factual and FAST renderers receive strongest-last indices, alternatives strongest-first.
    monkeypatch.setattr(explanation_module, "plot_probabilistic", _record(True))
    monkeypatch.setattr(explanation_module, "plot_regression", _record(True))
    monkeypatch.setattr(explanation_module, "plot_alternative", _record(False))
    return calls


@pytest.fixture
def narrative_groups(monkeypatch):
    """Record the rule texts the narrative describes, as (positive, negative) groups."""
    calls = []
    original = NarrativeGenerator.expand_template

    def _record(self, template, pos, neg, *args, **kwargs):
        calls.append(([r["rule"] for r in pos], [r["rule"] for r in neg]))
        return original(self, template, pos, neg, *args, **kwargs)

    monkeypatch.setattr(NarrativeGenerator, "expand_template", _record)
    return calls


def _live_rules(explanation):
    if getattr(explanation, "has_conjunctive_rules", False) and explanation.conjunctive_rules:
        return explanation.conjunctive_rules
    return explanation.get_rules()


def _sign(value):
    value = float(value)
    return 0 if math.isnan(value) or value == 0 else (1 if value > 0 else -1)


def _assert_parity(collection, plot_selection, narrative_groups, **kwargs):
    """Check every explanation of ``collection``; return how many were checked."""
    payloads = collection.to_json()["explanations"]
    round_tripped = json.loads(json.dumps(payloads))
    assert len(payloads) == len(collection)
    for explanation, payload, stored in zip(collection, payloads, round_tripped, strict=True):
        live = _live_rules(explanation)
        selected = canonical_rule_indices(payload, **kwargs)
        assert canonical_rule_indices(stored, **kwargs) == selected

        # Same rule identity: the payload rule at each index is the live rule.
        assert [payload["rules"][i]["rule"] for i in selected] == [
            live["rule"][i] for i in selected
        ]

        plot_selection.clear()
        explanation.plot(show=False, **kwargs)
        if selected or kwargs.get("filter_top") != 0:
            assert plot_selection == [selected]

        narrative_groups.clear()
        explanation.to_narrative(output_format="text", expertise_level="beginner", **kwargs)
        texts = [live["rule"][i] for i in selected]
        signs = [_sign(live["weight"][i]) for i in selected]
        expected = (
            [t for t, s in zip(texts, signs, strict=True) if s > 0],
            [t for t, s in zip(texts, signs, strict=True) if s < 0],
        )
        assert narrative_groups == [expected]
    return len(payloads)


_FACTUAL_KWARGS = [{}, {"filter_top": 2}, {"rnk_metric": "feature_weight", "filter_top": 10}]
_ALTERNATIVE_KWARGS = [
    {},
    {"filter_top": 3},
    {"rnk_weight": -0.5},
    {"rnk_weight": 1.0, "filter_top": 2},
    {"rnk_metric": "uncertainty"},
    {"rnk_metric": "feature_weight", "filter_top": 10},
]


@pytest.mark.parametrize("kwargs", _FACTUAL_KWARGS)
@pytest.mark.parametrize("method", ["explain_factual", "explain_fast"])
def test_should_match_factual_and_fast_plot_and_narrative_selection(
    binary, plot_selection, narrative_groups, method, kwargs
):
    explainer, x = binary
    collection = getattr(explainer, method)(x)

    assert _assert_parity(collection, plot_selection, narrative_groups, **kwargs) == len(x)


@pytest.mark.parametrize("kwargs", _ALTERNATIVE_KWARGS)
def test_should_match_alternative_plot_and_narrative_selection(
    binary, plot_selection, narrative_groups, kwargs
):
    explainer, x = binary

    collection = explainer.explore_alternatives(x)

    assert _assert_parity(collection, plot_selection, narrative_groups, **kwargs) == len(x)


@pytest.mark.parametrize("kwargs", [{}, {"filter_top": 3}])
@pytest.mark.parametrize("method", ["explain_factual", "explore_alternatives"])
def test_should_match_conjunctive_plot_and_narrative_selection(
    binary, plot_selection, narrative_groups, method, kwargs
):
    explainer, x = binary
    collection = getattr(explainer, method)(x).add_conjunctions(n_top_features=3)
    assert any(any(exp.conjunctive_rules["is_conjunctive"]) for exp in collection)

    assert _assert_parity(collection, plot_selection, narrative_groups, **kwargs) == len(x)


def test_should_break_exact_ties_by_payload_position_as_the_plot_does(
    binary_with_ties, plot_selection, narrative_groups
):
    explainer, x = binary_with_ties
    collection = explainer.explain_factual(x)
    keys = [
        (abs(w), hi - lo)
        for exp in collection
        for w, lo, hi in zip(*(exp.get_rules()[k] for k in ("weight", "weight_low", "weight_high")))
    ]
    assert len(set(keys)) < len(keys)  # exact ties on both |w| and width exist

    assert _assert_parity(collection, plot_selection, narrative_groups) == len(x)
    assert _assert_parity(collection, plot_selection, narrative_groups, filter_top=4) == len(x)


@pytest.mark.parametrize("kwargs", [{}, {"filter_top": 2}])
@pytest.mark.parametrize("method", ["explain_factual", "explore_alternatives"])
def test_should_match_multiclass_plot_and_narrative_selection(
    multiclass, plot_selection, narrative_groups, method, kwargs
):
    explainer, x = multiclass

    collection = getattr(explainer, method)(x)

    assert _assert_parity(collection, plot_selection, narrative_groups, **kwargs) == len(x)


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"low_high_percentiles": (-np.inf, 90)}, {"low_high_percentiles": (10, np.inf)}],
    ids=["two_sided", "lower_open", "upper_open"],
)
@pytest.mark.parametrize("method", ["explain_factual", "explore_alternatives"])
def test_should_match_regression_plot_and_narrative_selection(
    regression, plot_selection, narrative_groups, method, kwargs
):
    explainer, x, _ = regression
    collection = getattr(explainer, method)(x, **kwargs)

    for ranking in _FACTUAL_KWARGS if method == "explain_factual" else _ALTERNATIVE_KWARGS[:3]:
        assert _assert_parity(collection, plot_selection, narrative_groups, **ranking) == len(x)


@pytest.mark.parametrize("method", ["explain_factual", "explore_alternatives"])
def test_should_match_thresholded_regression_plot_and_narrative_selection(
    regression, plot_selection, narrative_groups, method
):
    explainer, x, threshold = regression
    collection = getattr(explainer, method)(x, threshold=threshold)
    payload = collection.to_json()["explanations"][0]
    assert payload["metadata"]["narrative_context"]["problem_type"] == "probabilistic_regression"

    for ranking in _FACTUAL_KWARGS if method == "explain_factual" else _ALTERNATIVE_KWARGS:
        assert _assert_parity(collection, plot_selection, narrative_groups, **ranking) == len(x)


def test_should_match_the_collection_plot_with_filter_top_ten(binary, monkeypatch):
    explainer, x = binary
    collection = explainer.explore_alternatives(x)
    calls = []
    monkeypatch.setattr(
        explanation_module,
        "plot_alternative",
        lambda _e, *args, **_k: calls.append([int(i) for i in args[3]]),
    )

    collection.plot(show=False)  # collection default filter_top=10

    payloads = collection.to_json()["explanations"]
    assert calls == [canonical_rule_indices(p, filter_top=10) for p in payloads]


@pytest.mark.parametrize("kwargs", [{}, {"filter_top": 2}, {"rnk_metric": "uncertainty"}])
def test_should_match_the_multiclass_multi_label_alternative_plot(multiclass, monkeypatch, kwargs):
    explainer, x = multiclass
    collection = explainer.explore_alternatives(x, multi_labels_enabled=True)
    calls = []

    def _record(_explanations, _values, _predicts, _feature_predicts, selections, **plot_kwargs):
        calls.append(([[int(i) for i in s][::-1] for s in selections], plot_kwargs))

    monkeypatch.setattr(explanations_module, "_plot_alternative_dict", _record)

    collection.plot(show=False, **kwargs)

    payloads = json.loads(json.dumps(collection.to_json()))["explanations"]
    filter_top = kwargs.pop("filter_top", 10)
    expected = [
        canonical_rule_indices(p, filter_top=filter_top, **kwargs)
        for p in payloads
        # one payload per (instance, class), in the plot's order
    ]
    n_classes = len(collection.explanations[0])
    selections = [s for selection, _ in calls for s in selection]
    assert len(calls) == len(x)
    assert selections == expected
    assert [kw["num_to_show_list"] for _, kw in calls] == [
        [len(s) for s in expected[i * n_classes : (i + 1) * n_classes]] for i in range(len(x))
    ]


def _repr_order(explanation, texts):
    """Return the rule-table indices in the order ``__repr__`` prints them."""
    order = []
    for line in repr(explanation).splitlines()[3:]:
        matches = [i for i, t in enumerate(texts) if f": {t} " in f"{line} "]
        order.append(max(matches, key=lambda i: len(texts[i])))
    return order


@pytest.mark.parametrize("method", ["explain_factual", "explain_fast", "explore_alternatives"])
def test_should_match_the_repr_order(binary, method):
    explainer, x = binary
    collection = getattr(explainer, method)(x)

    for explanation, payload in zip(collection, collection.to_json()["explanations"], strict=True):
        texts = explanation.get_rules()["rule"]
        printed = _repr_order(explanation, texts)
        assert sorted(printed) == list(range(len(texts)))  # every rule printed once
        # __repr__ lists every rule in canonical order; the selection only filters it.
        assert canonical_rule_indices(payload) == [
            i for i in printed if i in set(canonical_rule_indices(payload))
        ]
        if method != "explore_alternatives":
            assert printed == canonical_rule_indices(payload)
