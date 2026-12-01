"""The single authoritative ADR-042 rule ranking.

Every ranking consumer delegates here: ``__repr__``, plot rule selection,
template narration, conjunction candidate selection (ADR-042 D9) and the public
:func:`canonical_rule_indices` (D17). The functions order *already computed* rule
values. They never modify them, never drop rules except through an explicit
``top_k`` prefix or the documented base-identical filter (D7), and never change
the native rule-table order of serialized payloads (D13).

The module is internal except for :func:`canonical_rule_indices`, the ADR-042
D17 public selection, which is re-exported from
:mod:`calibrated_explanations.explanations`.

Rankings are deterministic functions of one explanation's point estimates and
intervals. They carry no statistical guarantee and do not measure global
feature importance (D14).
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Mapping, Sequence

import numpy as np

from ..utils.exceptions import ValidationError

_KINDS = frozenset({"factual", "fast", "alternative"})
_ALTERNATIVE_METRICS = frozenset({"ensured", "feature_weight", "uncertainty"})


def validate_top_k(top_k: Any) -> int | None:
    """Return ``top_k`` as an ``int`` (or ``None``) under ADR-042 D8.

    ``None`` selects every rule, and a value at or above the rule count selects
    all of them. Zero selects none. A negative, boolean or non-integer value
    raises :class:`ValidationError`. NumPy integers are accepted.
    """
    if top_k is None:
        return None
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 0:
        raise ValidationError(
            "top_k must be a non-negative integer or None (ADR-042 D8)",
            details={"param": "top_k", "value": repr(top_k)},
        )
    return int(top_k)


def resolve_metric(
    kind: str, rnk_metric: str | None = None, rnk_weight: Any = 0.5
) -> tuple[str, float | None]:
    """Resolve ranking knobs to ``(metric, ensured_weight)`` (ADR-042 D1, D11).

    Factual and FAST explanations accept only ``None`` or ``"feature_weight"``.
    Alternatives default to ``"ensured"`` with ``rnk_weight`` in ``[-1, 1]``;
    ``"uncertainty"`` means ``ensured`` with weight ``0.0``, and
    ``"feature_weight"`` ranks by ``|delta|``. Invalid values raise
    :class:`ValidationError`.
    """
    if kind not in _KINDS:
        raise ValidationError(
            "Unknown explanation kind for ranking",
            details={"param": "kind", "value": kind},
        )
    if kind != "alternative":
        if rnk_metric not in (None, "feature_weight"):
            raise ValidationError(
                "Factual and FAST explanations are ranked by feature_weight only (ADR-042 D11)",
                details={"param": "rnk_metric", "value": rnk_metric},
            )
        return "feature_weight", None

    metric = "ensured" if rnk_metric is None else rnk_metric
    if metric not in _ALTERNATIVE_METRICS:
        raise ValidationError(
            "Unknown ranking metric for alternative explanations",
            details={
                "param": "rnk_metric",
                "value": rnk_metric,
                "allowed_values": sorted(_ALTERNATIVE_METRICS),
            },
        )
    if metric == "feature_weight":
        return "feature_weight", None
    if metric == "uncertainty":
        return "ensured", 0.0
    if isinstance(rnk_weight, bool) or not isinstance(rnk_weight, Real):
        raise ValidationError(
            "rnk_weight must be a number in [-1, 1]",
            details={"param": "rnk_weight", "value": repr(rnk_weight)},
        )
    weight = float(rnk_weight)
    if not -1.0 <= weight <= 1.0:  # also rejects NaN
        raise ValidationError(
            "rnk_weight must be a number in [-1, 1]",
            details={"param": "rnk_weight", "value": repr(rnk_weight)},
        )
    return "ensured", weight


def _number(value: Any, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(
            "Ranking requires numeric rule values",
            details={"field": field, "value": repr(value)},
        ) from exc


def _tie_width(value: float) -> float:
    """D6: an unknown or non-finite width is maximally uncertain."""
    value = abs(value)
    return value if math.isfinite(value) else math.inf


def rank_scores(
    scores: Sequence[Any],
    *,
    widths: Sequence[Any] | None = None,
    top_k: int | None = None,
) -> list[int]:
    """Return indices strongest first by the ADR-042 D5/D6 total order.

    The key is: score descending, then width ascending (narrower first), then
    native index ascending. A ``NaN`` score ranks after every other value;
    signed infinities keep their signed order. A ``NaN`` or non-finite width
    loses width ties. ``top_k`` selects a prefix (D8).

    Parameters
    ----------
    scores : sequence of float
        Precomputed primary keys; higher ranks stronger.
    widths : sequence of float, optional
        Tie-break widths, one per score.
    top_k : int or None, default=None
        Number of indices to return; ``None`` returns all.

    Returns
    -------
    list of int
        Strongest-first indices into ``scores``.
    """
    k = validate_top_k(top_k)
    n = len(scores)
    primary = [_number(value, "score") for value in scores]
    if widths is None:
        tie = [0.0] * n
    else:
        if len(widths) != n:
            raise ValidationError(
                "Ranking scores and widths differ in length",
                details={"score_count": n, "width_count": len(widths)},
            )
        tie = [_tie_width(_number(value, "width")) for value in widths]

    def key(index: int) -> tuple[bool, float, float, int]:
        score = primary[index]
        is_nan = math.isnan(score)
        return (is_nan, 0.0 if is_nan else -score, tie[index], index)

    order = sorted(range(n), key=key)
    return order if k is None else order[:k]


def _interval_widths(
    rules: Mapping[str, Sequence[Any]],
    low_key: str,
    high_key: str,
    n: int,
    bounded: Sequence[bool] | None,
) -> list[float]:
    for name in (low_key, high_key):
        if name not in rules or len(rules[name]) != n:
            raise ValidationError(
                "Ranking rule arrays have inconsistent lengths",
                details={"field": name, "rule_count": n},
            )
    if bounded is not None and len(bounded) != n:
        raise ValidationError(
            "Ranking bounded flags have inconsistent lengths",
            details={"field": "bounded", "rule_count": n},
        )
    widths = []
    for i in range(n):
        if bounded is not None and not bounded[i]:
            widths.append(math.inf)
            continue
        width = _number(rules[high_key][i], high_key) - _number(rules[low_key][i], low_key)
        widths.append(_tie_width(width))
    return widths


def rank_rules(
    rules: Mapping[str, Sequence[Any]],
    *,
    kind: str,
    rnk_metric: str | None = None,
    rnk_weight: Any = 0.5,
    base_predict: Any = None,
    probability_task: bool = False,
    top_k: int | None = None,
    weight_bounded: Sequence[bool] | None = None,
    prediction_bounded: Sequence[bool] | None = None,
) -> list[int]:
    """Rank a native rule table strongest first (ADR-042 D1-D9).

    Parameters
    ----------
    rules : Mapping
        A native rule table (``get_rules()`` shape) with ``weight``,
        ``weight_low``, ``weight_high`` and, for alternatives, ``predict``,
        ``predict_low`` and ``predict_high``.
    kind : {"factual", "fast", "alternative"}
        Explanation type; selects the ranked quantity (D1).
    rnk_metric, rnk_weight
        Ranking knobs, resolved by :func:`resolve_metric`.
    base_predict : float, optional
        The explanation's own prediction. Required for probabilistic
        ``ensured`` ranking, which orients ``predict`` to the predicted class.
    probability_task : bool, default=False
        ``True`` for classification and thresholded regression. For plain
        regression the ensured score uses raw predictions and widths in target
        units, unnormalised (D1.3).
    top_k : int or None, default=None
        Prefix size (D8).
    weight_bounded, prediction_bounded : sequence of bool, optional
        Per-rule flags; ``False`` marks an interval with an unbounded endpoint,
        whose width ranks as infinite (D6).

    Returns
    -------
    list of int
        Strongest-first indices into the rule table.
    """
    metric, weight = resolve_metric(kind, rnk_metric, rnk_weight)
    k = validate_top_k(top_k)
    n = len(rules.get("weight", ()) or ())
    if n == 0:
        return []

    if kind != "alternative":
        widths = _interval_widths(rules, "weight_low", "weight_high", n, weight_bounded)
        primary = [abs(_number(value, "weight")) for value in rules["weight"]]
        return rank_scores(primary, widths=widths, top_k=k)

    # Alternatives: the width (u) is the alternative's own prediction interval.
    widths = _interval_widths(rules, "predict_low", "predict_high", n, prediction_bounded)
    if metric == "feature_weight":
        primary = [abs(_number(value, "weight")) for value in rules["weight"]]
        return rank_scores(primary, widths=widths, top_k=k)

    if "predict" not in rules or len(rules["predict"]) != n:
        raise ValidationError(
            "Ensured ranking requires one prediction per alternative rule",
            details={"field": "predict", "rule_count": n},
        )
    flip = False
    if probability_task:
        if base_predict is None:
            raise ValidationError(
                "Probabilistic ensured ranking requires the base prediction",
                details={"param": "base_predict"},
            )
        flip = not _number(base_predict, "base_predict") > 0.5
    coefficient = abs(weight)  # type: ignore[arg-type]
    negate = weight < 0  # type: ignore[operator]
    scores = []
    for index in range(n):
        p = _number(rules["predict"][index], "predict")
        if flip:
            p = 1.0 - p
        if negate:
            p = -p
        # score = (1 - |w|)(1 - u) + |w| p~, as in utils.calculate_metrics. A
        # disabled component contributes 0, never 0 * inf = NaN.
        certainty = 0.0 if coefficient == 1.0 else (1.0 - coefficient) * (1.0 - widths[index])
        prediction = 0.0 if coefficient == 0.0 else coefficient * p
        scores.append(certainty + prediction)
    return rank_scores(scores, widths=widths, top_k=k)


def is_base_identical(predict: Any, low: Any, high: Any, base: Sequence[Any]) -> bool:
    """Return whether an alternative leaves the base prediction unchanged (ADR-042 D7).

    The alternative plot, the narrative and :func:`canonical_rule_indices` drop
    such rules after the ``top_k`` prefix. ``np.isclose`` with its default
    tolerance is the plot's historical comparison; an infinite endpoint equals
    only the same infinity.
    """
    base_predict, base_low, base_high = base
    return bool(
        np.isclose(predict, base_predict)
        and np.isclose(low, base_low)
        and np.isclose(high, base_high)
    )


def select_rules(
    rules: Mapping[str, Sequence[Any]],
    *,
    kind: str,
    rnk_metric: str | None = None,
    rnk_weight: Any = 0.5,
    base: Sequence[Any] | None = None,
    probability_task: bool = False,
    top_k: int | None = None,
) -> list[int]:
    """Select rules exactly as a single-explanation plot does (ADR-042 D7, D8, D16).

    The canonical order (:func:`rank_rules`), then the ``top_k`` prefix, then,
    for alternatives only, the removal of rules identical to ``base`` (the
    explanation's own ``(predict, low, high)``). Retained rules keep their
    canonical order, so an alternative selection can be shorter than ``top_k``.
    """
    order = rank_rules(
        rules,
        kind=kind,
        rnk_metric=rnk_metric,
        rnk_weight=rnk_weight,
        base_predict=None if base is None else base[0],
        probability_task=probability_task,
        top_k=top_k,
    )
    if kind != "alternative" or base is None:
        return order
    return [
        i
        for i in order
        if not is_base_identical(
            rules["predict"][i], rules["predict_low"][i], rules["predict_high"][i], base
        )
    ]


def is_probability_ranking(kind: str, metric: str, task: Any, problem_type: Any) -> bool:
    """Return whether a serialized payload's ``ensured`` score uses a probability.

    Classification and thresholded (``probabilistic_regression``) payloads rank a
    probability oriented to the predicted class (ADR-042 D1.2). A ``regression``
    alternative payload without ``metadata.narrative_context`` cannot say whether
    it is thresholded, so its ``ensured`` ranking raises
    :class:`ValidationError` (D17.8); ``feature_weight`` does not need to know.
    """
    probability_task = task == "classification" or problem_type == "probabilistic_regression"
    if (
        kind == "alternative"
        and metric == "ensured"
        and not probability_task
        and problem_type != "regression"
    ):
        raise ValidationError(
            "The ensured ranking of a regression alternative needs "
            "metadata.narrative_context to know whether it is thresholded",
            details={"param": "rnk_metric", "value": metric},
        )
    return probability_task


def _payload_number(value: Any, source: str) -> float:
    """Read one serialized number; ``"-inf"``/``"inf"`` are open endpoints (ADR-005)."""
    if isinstance(value, str) and value in ("-inf", "inf", "+inf"):
        return float(value)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(
            "Ranking requires numeric rule values",
            details={"source": source, "value": repr(value)},
        )
    return float(value)


def _payload_interval(container: Mapping[str, Any], key: str, source: str) -> list[float]:
    interval = container.get(key)
    if not isinstance(interval, Mapping):
        raise ValidationError(
            "Ranking requires an interval object with predict, low and high",
            details={"source": f"{source}/{key}"},
        )
    return [
        _payload_number(interval.get(part), f"{source}/{key}/{part}")
        for part in ("predict", "low", "high")
    ]


def canonical_rule_indices(
    payload: Mapping[str, Any],
    *,
    rnk_metric: str | None = None,
    rnk_weight: float = 0.5,
    filter_top: int | None = None,
) -> list[int]:
    """Return CE's canonical rule selection for one stored explanation (ADR-042 D17).

    The result holds the indices into ``payload["rules"]`` that the
    single-explanation ``plot()`` and ``to_narrative()`` of the same explanation
    type select under the same arguments, strongest first: the canonical
    ranking, then the ``filter_top`` prefix, then, for alternatives only, the
    removal of rules whose prediction and interval equal the explanation's own.
    No model, explainer or calibration data is needed, and the payload is not
    modified; its ``rules`` stay in native order.

    Parameters
    ----------
    payload : Mapping
        One ADR-005 explanation payload: an entry of
        ``explanations.to_json()["explanations"]``, also after a JSON round trip.
    rnk_metric : str or None, default=None
        Factual and FAST payloads accept only ``None`` or ``"feature_weight"``
        (``|weight|``; the narrower weight interval wins ties). Alternatives
        accept ``"ensured"`` (the default), ``"uncertainty"`` (``ensured`` with
        weight ``0.0``, most certain first) and ``"feature_weight"``
        (``|weight|``).
    rnk_weight : float, default=0.5
        The ``ensured`` weight in ``[-1, 1]``, for alternatives only. A negative
        value puts counter-alternatives first.
    filter_top : int or None, default=None
        Number of strongest rules kept before the alternative filter. ``None``
        keeps all, as ``CalibratedExplanation.plot`` does; pass ``10`` to
        reproduce ``CalibratedExplanations.plot`` and the collection-level
        ``to_narrative()``.

    Returns
    -------
    list of int
        Selected indices into ``payload["rules"]``, strongest first. An
        alternative result can be shorter than ``filter_top``.

    Raises
    ------
    ValidationError
        If the payload is not a mapping, ``explanation_type`` is unknown, a
        ranking argument or ``filter_top`` is invalid, a rule value it reads is
        missing or non-numeric, or the ``ensured`` ranking of a ``regression``
        alternative is requested without ``metadata.narrative_context``.

    Notes
    -----
    Only ``explanation_type``, ``task``, ``prediction``, each rule's
    ``rule_weight`` (and, for alternatives, ``rule_prediction``) and
    ``metadata.narrative_context.problem_type`` are read. Ties are broken by the
    rule's position in ``rules``; ``NaN`` ranks last, and an infinite (open
    one-sided) endpoint makes an interval infinitely wide. Identical payloads
    give identical results.

    The ranking is a deterministic function of one explanation's point
    estimates and intervals. It carries no statistical guarantee, does not
    establish that a top-``k`` set is correct, and does not measure global
    feature importance.

    Payloads written before calibrated-explanations 1.1.0 (#262) can carry rule
    values that belong to another rule. The function ranks the stored values,
    so for such payloads the result need not match the original plot.

    Examples
    --------
    >>> payload = explanations.to_json()["explanations"][0]  # doctest: +SKIP
    >>> selected = canonical_rule_indices(payload)  # doctest: +SKIP
    >>> [payload["rules"][i]["rule"] for i in selected]  # doctest: +SKIP
    """
    if not isinstance(payload, Mapping):
        raise ValidationError(
            "canonical_rule_indices requires one serialized explanation payload",
            details={"param": "payload", "type": type(payload).__name__},
        )
    kind = payload.get("explanation_type")
    if kind not in _KINDS:
        raise ValidationError(
            "canonical_rule_indices requires a factual, fast or alternative payload",
            details={"field": "explanation_type", "value": kind},
        )
    metric, _ = resolve_metric(kind, rnk_metric, rnk_weight)
    top_k = validate_top_k(filter_top)
    metadata = payload.get("metadata")
    context = metadata.get("narrative_context") if isinstance(metadata, Mapping) else None
    problem_type = context.get("problem_type") if isinstance(context, Mapping) else None
    probability_task = is_probability_ranking(kind, metric, payload.get("task"), problem_type)

    raw_rules = payload.get("rules") or []
    if isinstance(raw_rules, (str, bytes, Mapping)) or not isinstance(raw_rules, Sequence):
        raise ValidationError(
            "canonical_rule_indices requires 'rules' to be an array of rule objects",
            details={"field": "rules", "type": type(raw_rules).__name__},
        )
    if not raw_rules:
        return []
    fields = ("weight", "weight_low", "weight_high", "predict", "predict_low", "predict_high")
    table: dict[str, list[float]] = {key: [] for key in fields}
    for i, rule in enumerate(raw_rules):
        if not isinstance(rule, Mapping):
            raise ValidationError(
                "canonical_rule_indices requires every rule to be an object",
                details={"source": f"/rules/{i}"},
            )
        values = _payload_interval(rule, "rule_weight", f"/rules/{i}")
        if kind == "alternative":
            values += _payload_interval(rule, "rule_prediction", f"/rules/{i}")
        for key, value in zip(fields[: len(values)], values, strict=True):
            table[key].append(value)

    base = _payload_interval(payload, "prediction", "") if kind == "alternative" else None
    return select_rules(
        table,
        kind=kind,
        rnk_metric=rnk_metric,
        rnk_weight=rnk_weight,
        base=base,
        probability_task=probability_task,
        top_k=top_k,
    )


__all__ = [
    "canonical_rule_indices",
    "is_base_identical",
    "is_probability_ranking",
    "rank_rules",
    "rank_scores",
    "resolve_metric",
    "select_rules",
    "validate_top_k",
]
