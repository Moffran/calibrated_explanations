"""Internal domain models for explanations.

These dataclasses model Explanation and FeatureRule for clearer internal
reasoning. Public APIs continue to emit legacy dicts; adapters ensure
parity in tests. Do not import these in public signatures yet.

See ADR-008 for rationale.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..utils.exceptions import ValidationError

_log = logging.getLogger(__name__)

VALID_EXPLANATION_TYPES = {"alternative", "factual", "fast"}

_RULE_WEIGHT_KEYS: tuple[tuple[str, str], ...] = (
    ("predict", "weight"),
    ("low", "weight_low"),
    ("high", "weight_high"),
)
_RULE_PREDICT_KEYS: tuple[tuple[str, str], ...] = (
    ("predict", "predict"),
    ("low", "predict_low"),
    ("high", "predict_high"),
)


@dataclass
class FeatureRule:
    """Container describing a single feature rule within an explanation.

    The ``feature`` field captures either a single feature index or a sequence of
    indices to represent conjunctive rules emitted by legacy explainers.
    """

    feature: Any
    rule: str
    rule_weight: Mapping[str, Any]
    rule_prediction: Mapping[str, Any]
    instance_prediction: Mapping[str, Any] | None = None
    feature_value: Any | None = None
    is_conjunctive: bool = False
    value_str: str | None = None
    bin_index: int | None = None


@dataclass
class CalibrationDescriptor:
    """Structured descriptor for calibration method metadata."""

    method: str


@dataclass
class ModelDescriptor:
    """Structured descriptor for model type metadata."""

    type: str


@dataclass
class Explanation:
    """Domain-model representation of a calibrated explanation instance."""

    task: str
    index: int
    explanation_type: str
    prediction: Mapping[str, Any]
    rules: Sequence[FeatureRule]
    provenance: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] | None = None
    calibration_metadata: CalibrationDescriptor | None = None
    model_metadata: ModelDescriptor | None = None


def from_legacy_dict(idx: int, payload: Mapping[str, Any]) -> Explanation:
    """Build an Explanation from the legacy dict shape (adapter).

    This function is intentionally minimal; extend as needed once specific
    call sites are wired. Not used in public API yet.
    """
    # Expect keys similar to the ones used in explanation.py internals
    prediction = payload.get("prediction") or {}
    rules_out: list[FeatureRule] = []
    rules_block = payload.get("rules") or {}
    # Heuristic assembly if vectors are parallel arrays; keep minimal now.
    if isinstance(rules_block, Mapping) and "rule" in rules_block:
        n = len(rules_block["rule"])  # type: ignore[index]
        # Per-rule values (``weight*``/``predict*``) belong to the same rule-table
        # entry as the rule text (#262). Feature-indexed arrays are used only for
        # legacy payloads that carry no per-rule values at all; a payload never mixes
        # the two sources.
        rule_weights_src = _rule_table_values(rules_block, _RULE_WEIGHT_KEYS, n)
        rule_predicts_src = _rule_table_values(rules_block, _RULE_PREDICT_KEYS, n)
        has_rule_values = bool(rule_weights_src or rule_predicts_src)
        if has_rule_values:
            weights_src = rule_weights_src
            predicts_src = rule_predicts_src
        else:
            weights_src = payload.get("feature_weights") or {}
            predicts_src = payload.get("feature_predict") or {}

        def _safe_pick(arr, idx):
            try:
                return arr[idx]
            except (
                IndexError,
                KeyError,
                TypeError,
                AttributeError,
            ):  # ADR002_ALLOW: tolerance for ragged arrays.
                if len(arr) > 0:
                    _log.debug(
                        "_safe_pick: index %d out of range for array of length %d; "
                        "endpoint duplication detected — ragged feature/weight arrays "
                        "in legacy payload (ADR-008 gap 5)",
                        idx,
                        len(arr),
                    )
                    return arr[-1]
                _log.debug(
                    "_safe_pick: index %d requested but array is empty; returning None "
                    "(empty feature/weight array in legacy payload)",
                    idx,
                )
                return None

        # safe picks from rules_block for optional fields
        def _rb_pick(key, idx):
            arr = rules_block.get(key, [])
            try:
                return arr[idx]
            except (
                IndexError,
                KeyError,
                TypeError,
                AttributeError,
            ):  # ADR002_ALLOW: partial payloads tolerated.  # pragma: no cover
                return arr[-1] if len(arr) > 0 else None

        for i in range(n):
            # safe feature index -- may be scalar or a list (conjunctive rules)
            features_list = rules_block.get("feature", [])
            raw_feat = features_list[i] if i < len(features_list) else i
            if isinstance(raw_feat, (list, tuple, np.ndarray)):
                feat = tuple(raw_feat)
            else:
                feat = int(raw_feat)

            # Rule-table arrays are length-checked above, so plain indexing is exact;
            # the ragged-array tolerance applies to legacy feature arrays only.
            pick = operator.getitem if has_rule_values else _safe_pick
            weight_map = {k: pick(v, i) for k, v in weights_src.items()}
            predict_map = {k: pick(v, i) for k, v in predicts_src.items()}

            is_conj = bool(_rb_pick("is_conjunctive", i) or isinstance(feat, list))
            feature_value = _rb_pick("feature_value", i)
            value_str = _rb_pick("value", i)

            fr = FeatureRule(
                feature=feat,
                rule=rules_block["rule"][i],  # type: ignore[index]
                rule_weight=weight_map,
                rule_prediction=predict_map,
                instance_prediction=None,
                feature_value=feature_value,
                is_conjunctive=is_conj,
                value_str=value_str,
            )
            rules_out.append(fr)
    raw_type = payload.get("explanation_type")
    explanation_type = _normalize_explanation_type(raw_type)
    if explanation_type is None:
        explanation_type = (
            "factual"
            if raw_type is not None
            else ("alternative" if "feature_predict" in payload else "factual")
        )
    return Explanation(
        task=str(payload.get("task", "unknown")),
        index=idx,
        explanation_type=explanation_type,
        prediction=prediction,
        rules=rules_out,
    )


def _rule_table_values(
    rules_block: Mapping[str, Any],
    keys: tuple[tuple[str, str], ...],
    n_rules: int,
) -> dict[str, Any]:
    """Return the per-rule value arrays present in ``rules_block``.

    Each present array must hold exactly one value per rule. A ragged rule table
    cannot be repaired without assigning one rule's value to another, so it is
    rejected instead of padded (ADR-002).
    """
    values: dict[str, Any] = {}
    for dest_key, src_key in keys:
        if src_key not in rules_block:
            continue
        arr = rules_block[src_key]
        try:
            length = len(arr)
        except TypeError as exc:
            raise ValidationError(
                f"Rule table field '{src_key}' must be a sequence with one value per rule",
                details={"field": src_key, "actual_type": type(arr).__name__},
            ) from exc
        if length != n_rules:
            raise ValidationError(
                f"Rule table field '{src_key}' has {length} values for {n_rules} rules",
                details={"field": src_key, "expected": n_rules, "actual": length},
            )
        values[dest_key] = arr
    return values


def _normalize_explanation_type(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized if normalized in VALID_EXPLANATION_TYPES else None


__all__ = [
    "CalibrationDescriptor",
    "Explanation",
    "FeatureRule",
    "ModelDescriptor",
    "from_legacy_dict",
]
