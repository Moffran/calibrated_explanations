# Explanation Schema v1

This page summarizes the stable JSON contract for serialized explanations in v1.0.0 (ADR-005).

- Schema file: `calibrated_explanations/schemas/explanation_schema_v1.json`
- Version: `schema_version` (string, optional; recommended)
- Purpose: round-trip Explanation domain objects to a portable JSON payload.

## Schema freeze statement

**v1.0.0 schema freeze:** The Explanation Schema v1 is frozen as of `1.0.0rc1`.
Top-level schema semantics and the set of stable fields are frozen for v1.
Additive additions to `metadata` and `provenance` in patch releases are permitted
and will be documented as additive-only. Field renaming or removal will not occur
until a v2 schema cycle.

## Top-level fields

- `schema_version` (string, optional; recommended): a suggested schema version string (e.g. `"1.0.0"`). The schema does not require a fixed literal; including the version is recommended for interoperability.
- `task` (string): e.g., `classification` or `regression`.
- `index` (integer): item index the explanation refers to.
- `explanation_type` (string): one of `"factual"`, `"alternative"`, or `"fast"`.
  The implementation emits `"fast"` for `FastExplanation` payloads. This value is
  part of the stable v1 schema enum, while the FAST runtime pathway remains
  experimental and opt-in; practitioner workflows should continue to rely
  primarily on `"factual"` and `"alternative"`.
- `prediction` (object): calibrated prediction values from the underlying model, e.g., `{predict, low, high}` with uncertainty interval. This is always the factual calibrated prediction for reference.
- `rules` (array of objects): feature rules composing the explanation.
- `provenance` (object|null): optional metadata (library version, timestamp, etc.). Recommended minimal keys: `library_version`, `created_at` (ISO8601), and `generator` (e.g., plugin or pipeline id). Note: these are conventions only and not validated by the schema.
- `metadata` (object|null): additional caller-provided info. Serializers also use
  the optional `calibration_metadata` object with a `method` string and the
  optional `model_metadata` object with a `type` string to preserve the typed
  descriptors from the Explanation domain model.

### `metadata.narrative_context` (additive, v1.1.0, ADR-041)

`CalibratedExplanations.to_json()` and `to_json_stream()` add a
`narrative_context` object to each explanation's `metadata`. It restates
semantics CE has already established, so that a stored payload can be
described without the explainer that produced it. Keys are present only when
their source is known; nothing is inferred.

| Key | Present for | Meaning |
|---|---|---|
| `problem_type` | every known mode | `binary_classification`, `multiclass_classification`, `regression` or `probabilistic_regression` |
| `class_index` | classification | class whose probability `prediction.predict` reports (class `1` for binary) |
| `class_label` | classification, when labels are known | label of `class_index` |
| `threshold` | probabilistic regression | `t` for the event `y <= t`, or `[low, high]` for `low < y <= high` |
| `low_high_percentiles` | percentile regression | requested `(low, high)` percentiles; an infinite value means that side is open: its interval endpoints are serialized as `-inf`/`inf` and are not calibrated finite bounds (ADR-021) |
| `reject` | a reject policy is active | `{rejected, reject_type, prediction_set_size, confidence}` from the instance's reject context |

Payloads without `narrative_context` remain valid and load unchanged.

`provenance` and `metadata` are the stable extension surface for runtime context;
the v1 contract is payload-only and does not require an outer envelope. Patch
releases may add documented sub-keys beneath these objects. They will not rename
or remove existing fields, or change top-level field semantics, until a v2 schema
cycle.

## Rule fields (per entry in `rules`)

`rules` keeps the explanation's native rule-table order; it is not a ranking
(ADR-042 D13). `calibrated_explanations.explanations.canonical_rule_indices`
returns the indices of the rules CE's plot and narrative select, strongest
first.

Each serialized rule's `rule_weight` (`{predict, low, high}`) and `rule_prediction` (`{predict, low, high}`) are taken from the matching entry in the explanation's rule table (`conjunctive_rules` when conjunctive rules are present, otherwise `rules` / `get_rules()`), reading `weight`/`weight_low`/`weight_high` and `predict`/`predict_low`/`predict_high` respectively. When the rule table carries any of these keys, every present key must hold exactly one value per rule; a ragged rule table is rejected with `ValidationError` rather than padded, and missing keys stay absent instead of being filled from the feature-indexed arrays. Only legacy dict payloads that carry none of these per-rule keys fall back to `feature_weights` / `feature_predict` (with the historical ragged-array tolerance).

- `feature` (integer or array of integers for conjunctive rules): feature index or indices.
- `rule` (string): human-readable rule string representing the condition (factual for factual explanations, alternative for alternative explanations).
- `rule_weight` (object):
  - **Factual explanations** – calibrated feature weight summary (`weight`, `weight_low`, `weight_high`) from the rule table, always exposing `{predict, low, high}` to match the CE paper definition. The rule represents a factual condition covering the feature’s instance value.
  - **Alternative explanations** – delta from the factual baseline (`weight`, `weight_low`, `weight_high`) from the rule table for ranking/metadata; consumers should rely on the `rule_prediction` field for decision making.
  - **FAST explanations** – calibrated feature weight summary from the FAST rule table.
- `rule_prediction` (object):
  - **Factual explanations** – taken from the rule table's `predict`/`predict_low`/`predict_high`. For single-feature factual rules this holds the instance's factual calibrated prediction (matching top-level `prediction`); for conjunctive factual rules it holds the calibrated prediction under the conjunctive perturbation.
  - **Alternative explanations** – calibrated prediction estimate plus uncertainty interval (`predict`, `predict_low`, `predict_high`) from the rule table for the alternative condition. This is the primary quantity mandated by the CE papers. The rule represents an alternative condition covering alternative instance values for the feature.
  - **FAST explanations** – per-feature perturbed prediction (`predict`, `predict_low`, `predict_high`) from the FAST rule table.
- `instance_prediction` (object|null): instance-specific prediction (optional).
- `feature_value` (any): the instance feature value (optional).
- `is_conjunctive` (boolean): whether this rule is part of a conjunction.
- `value_str` (string|null): human-readable value.
- `bin_index` (integer|null): Index of the discretization bin (used when creating the explanation) that contains the instance’s feature value (when available).

## Validation

If `jsonschema` is installed, `calibrated_explanations.schema.validate_payload(obj)` can validate a payload against the schema. Note that semantic invariants such as the inclusive interval requirement (`low <= predict <= high`) are enforced by the library at serialization time (see `calibrated_explanations.serialization._validate_invariants`).

## Examples

See the tests for round-trip examples:

- `tests/unit/test_schema_validation_minimal.py::test_should_validate_golden_explanation_fixture`
