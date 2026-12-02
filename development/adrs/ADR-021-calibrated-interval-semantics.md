---
id: "ADR-021"
title: "Calibrated Interval Semantics"
status: "accepted"
description: "Governing architectural decision for prediction interval semantic definitions (`low`, `high`, `predict`, coverage semantics). Remains active as long as these semantics govern calibration output interpretation; superseded when interval semantics are revised."
superseded_by: []
---
> **Status note (2026-12-02):** §3 amended with scalar event semantics and the absence of a cross-threshold coherence guarantee (#252, documentation only). Earlier: amended §2/§4/§4b for unbounded one-sided CPS endpoints and percentile-scoped checks (#237), following the #247 amendment; §3 instance-wise threshold scorer amended 2026-10-15 · Archive after: Retain indefinitely as architectural record · Implementation window: Per ADR status (see Decision).

# ADR-021: Calibrated Interval Semantics

Date: 2026-03-16
Deciders: Core maintainers
Reviewers: TBD
Related: ADR-006, ADR-008, ADR-013, ADR-015

## Context

The release plan for v0.8.0 exposed a documentation gap around how
`CalibratedExplainer` produces calibrated predictions and intervals across
three distinct usage patterns:

1. **Probabilistic classification** (binary and multiclass) uses Venn-Abers
   calibration exclusively.
2. **Percentile-driven regression** produces conformal intervals based on the
   `low_high_percentiles` argument (default `(5, 95)`).
3. **Thresholded regression** returns calibrated probabilities for threshold
   events (`y \leq t` or `t_0 < y \leq t_1`) and is the only regression path that
   relies on both conformal predictive systems (CPS) *and* Venn-Abers.

When task 2 in the v0.8.0 gap analysis asked to “Ensure explain* APIs emit
CE-formatted intervals when percentile arguments are provided,” the request was
interpreted as “retain percentile metadata for CE intervals.” The misreading
stems from the lack of a single reference explaining how each pathway
constructs predictions, how interval metadata is serialized, and which
calibration engine supplies the numbers. This ADR documents the current
behaviour so future work can preserve the intended semantics and avoid drifting
between the three paths.

## Decision

### 1. Classification: Venn-Abers across predictions and explanations

* `CalibratedExplainer` resolves the interval learner through the interval
  plugin registry. For the in-tree defaults the plugin returns a Venn-Abers
  calibrator regardless of binary or multiclass setup, and the instance is
  cached on the explainer.【F:src/calibrated_explanations/core/calibration_helpers.py†L42-L56】
* `CalibratedExplainer._predict` delegates to `VennAbers.predict_proba` in both
  multiclass and binary branches. The helper always requests
  `output_interval=True` so the calibrated prediction, lower bound, and upper
  bound for each class are produced simultaneously.【F:src/calibrated_explanations/core/calibrated_explainer.py†L1372-L1401】
* During explanation generation the first pass through
  `prediction_helpers.explain_predict_step` stores the calibrated probability
  vector under `prediction["__full_probabilities__"]` alongside the class-level
  interval for each queried instance. Subsequent perturbations, emitted by the
  FAST explanation path (which layers a dedicated plugin on top of the legacy
  interval calibrator), reuse the same Venn-Abers calibrator, ensuring
  CE-formatted outputs contain both per-feature impacts and the original
  probability interval metadata.【F:src/calibrated_explanations/core/prediction_helpers.py†L158-L218】
* `CalibratedExplanations` caches the per-instance predictions, intervals, and
  class labels supplied by the Venn-Abers calibrator, making the probability
  cube accessible for downstream helpers (JSON export, `get_confidence`,
  threshold comparisons).【F:src/calibrated_explanations/explanations/explanations.py†L32-L105】

### 2. Regression without thresholds: CPS percentile intervals

* The same plugin resolution yields an `IntervalRegressor` for regression
  modes. Initialization fits a `ConformalPredictiveSystem` (CPS) over the
  calibration residuals, optionally conditioned on Mondrian bins and difficulty
  estimates, and keeps the structure attached to the explainer.【F:src/calibrated_explanations/core/interval_regressor.py†L20-L64】
* When `threshold` is `None`, `_predict` validates the requested percentiles,
  converts one- or two-sided bounds into CPS inputs, and delegates to
  `IntervalRegressor.predict_uncertainty`. That method calls the CPS to produce
  `(median, low, high)` triples and returns them in the format expected by the
  explanation pipeline.【F:src/calibrated_explanations/core/calibrated_explainer.py†L1402-L1455】【F:src/calibrated_explanations/core/interval_regressor.py†L121-L166】
  Infinite requested percentiles produce open `-inf`/`inf` endpoints, not
  calibration-target extrema; the endpoint values do not change the CPS
  calibration or finite quantile bounds.
* `prediction_helpers.initialize_explanation` records the active percentile
  pair on each `CalibratedExplanations` container so downstream consumers know
  the bounds are conformal percentiles rather than probability events. If no
  threshold is supplied, the collection’s `low_high_percentiles` attribute is
  populated for later serialization.【F:src/calibrated_explanations/core/prediction_helpers.py†L82-L110】
* Explanations therefore expose percentile intervals that faithfully mirror the
  CPS output. Perturbation passes, supplied by the FAST explanation
  extension rather than the legacy interval calibrator itself, reuse the same
  calibrator, so the percentile semantics remain consistent even when features
  are altered.

### 3. Thresholded regression: CPS probabilities calibrated by Venn-Abers

* Thresholded regression keeps the `IntervalRegressor` but activates its
  probabilistic path. The explainer first validates and normalizes the
  threshold argument (scalar, tuple, or per-instance sequence) to ensure it can
  be broadcast across perturbations.【F:src/calibrated_explanations/core/calibrated_explainer.py†L1457-L1466】【F:src/calibrated_explanations/core/prediction_helpers.py†L195-L220】
* `IntervalRegressor.predict_probability` splits calibration residuals in two
  (seeded permutation): one half fits a dedicated *split* CPS (same residual and
  difficulty definitions as the percentile flow, but fitted on that half only),
  while the other half is reused on demand to fit a Venn-Abers classifier whose
  targets encode the threshold event (`y \leq t` or `t_0 < y \leq t_1`). The
  split CPS supplies event probabilities, which become the pseudo-scores passed
  into Venn-Abers; the resulting predictor returns the probability interval along
  with the calibrated mean.
* **Score function (amended 2026-10-15).** The Venn-Abers pseudo-score MUST be one
  deterministic function of the object's `(yhat, sigma, bin)`, applied identically
  to the Venn-Abers calibration half and to test objects: the unsmoothed CPD value
  of the split CPS (`smoothing=False`). Implementations MUST NOT score test objects
  with a CPS fitted on the Venn-Abers calibration half (that breaks inductive
  Venn-Abers validity), and MUST NOT use smoothed (randomised) CPS values whose
  random term depends on batch position or seeding order.
* **Instance-wise contract.** For a frozen calibration state, the thresholded
  probability and both interval endpoints of an object depend only on that
  object's model input and bin, never on batch size, order or co-batched objects
  (`CE-REQ-PRED-PROB-INSTANCE-001`). Thresholded regression is an inductive,
  not a transductive, Venn-Abers predictor.【F:src/calibrated_explanations/core/interval_regressor.py†L67-L205】【F:src/calibrated_explanations/core/interval_regressor.py†L203-L290】
* Because the Venn-Abers step is recomputed whenever the threshold changes,
  `predict_probability` caches the latest threshold under
  `self.current_y_threshold` so the helper can expose a `predict_proba` method
  matching the classification API. This lets the explanation runtime treat the
  output as a probability interval even though the base task is regression.
* Explanation containers preserve the threshold that produced the calibrated
  probabilities (`CalibratedExplanations.y_threshold`) and avoid populating
  percentile metadata, differentiating the payload from standard regression
  intervals. Downstream utilities therefore know to interpret the interval as a
  calibrated probability mass rather than a percentile band.【F:src/calibrated_explanations/explanations/explanations.py†L24-L74】
* **Scalar event semantics (amended 2026-12-02, #252).** Each threshold query
  is a separate event: a scalar `t` asks for `P(y <= t | x)`, a tuple `(a, b)`
  for `P(a < y <= b | x)`, and a per-instance sequence asks one such event per
  instance. `compute_proba_cal` fits one Venn-Abers calibrator per event (per
  distinct threshold, and per instance for a per-instance sequence) on that
  event's binary labels. Nothing couples the calibrators of different events.
  Consequently:
  - Guarantees are per event. Under exchangeability, the Venn-Abers pair
    `(low, high)` for one event is valid in the multiprobability sense. The
    point probability (by default the regularised summary of the pair) is an
    estimate whose calibration is an empirical matter, not a guarantee. No
    guarantee is given that estimates for different events are jointly
    coherent.
  - The split CPS is monotone in `t` for each object, but the separately
    calibrated estimates need not be: for `t1 < t2`, the estimate (or an
    interval endpoint) for `y <= t1` may exceed that for `y <= t2`. This does
    not by itself show that any single threshold calibrator is incorrect.
  - A tuple threshold is calibrated directly on the interval event, with the
    split-CPS difference `F(b) - F(a)` as its score. It is not, and must not be
    described as, the difference of two separately calibrated scalar
    probabilities.
  - Scalar, tuple and per-instance threshold queries return event
    probabilities, not a distribution-valued result. CE exposes no CDF API.
  - Implementations MUST NOT sort, clip or isotonically post-process
    probabilities across thresholds. Such a change alters the outputs, and
    which single-event or joint calibration properties survive it is unknown;
    it requires a separate analysis and a new decision.

  The user-facing description is
  `docs/foundations/concepts/probabilistic_regression.md`.

### 4. Shared guarantees across modes

* Interval learners are resolved once per explainer instance and cached to
  ensure all perturbations for a given explanation share identical calibration
  state. FAST explanations reuse the same mechanics but resolve a dedicated
  plugin identifier so the probabilistic semantics remain intact.【F:src/calibrated_explanations/core/calibration_helpers.py†L42-L69】
* The explanation pipeline always records the raw prediction (`predict`), the
  lower and upper interval bounds (`low`, `high`), and—when available—the full
  class probability cube. This invariant means CE-formatted outputs remain
  stable regardless of the calibration backbone used for the active mode.【F:src/calibrated_explanations/core/prediction_helpers.py†L158-L218】
* Calibrated intervals are only considered valid when the prediction lies
  within its bounds. Every runtime pathway—`PredictBridge`, interval plugins,
  explanation containers, and downstream helpers—**must** assert
  `low <= predict <= high`. Any output that violates this inclusive invariant is
  invalid; §4b defines how a violation is reported. The rule applies to
  all `[low, high]` pairs emitted by the system, including feature-level weight
  intervals and derived telemetry, because they inherit the same calibrated
  meaning from the underlying predictors.
* **Percentile scope (amended 2026-10-19, #247).** In percentile-driven
  regression (no threshold) `predict` is the CPS median, so the requested
  percentiles determine which sides of `low <= predict <= high` hold:
  - `predict >= low` is required only when the low percentile is finite and
    `<= 50`;
  - `predict <= high` is required only when the high percentile is finite and
    `>= 50`.

  For example `(5, 95)`, `(40, 60)`, `(-inf, 90)` and `(10, inf)` contain the
  median, while `(-inf, 40)` and `(60, inf)` legitimately exclude it. An
  infinite percentile is reported as `-inf` or `inf`, respectively; it is an
  open endpoint, not a calibrated finite bound. `low <= high` is checked for
  every interval. Classification and thresholded regression keep the full
  check. JSON payloads encode these open endpoints as the strings `"-inf"` and
  `"inf"` and restore them to infinities when loaded.

## Terminology: "Probabilistic Regression" vs. "Thresholded Regression"

### Definition and Equivalence

**"Probabilistic regression"** and **"thresholded regression"** are synonymous terms describing the same technical capability (Section 3 above). The distinction between them is purely one of audience and emphasis:

* **"Probabilistic regression"** is the **canonical user-facing term**, used in:
  * User-facing documentation (quickstarts, concept guides, README)
  * Public API documentation
  * Research papers and publications
  * End-user notebooks and examples

  This term emphasizes the **output** (calibrated probabilities) rather than the mechanism, making it more intuitive for practitioners.

* **"Thresholded regression"** is the **technical architecture term**, used in:
  * Architecture decision records (this ADR and related documents)
  * Implementation code comments and internal design discussions
  * Technical design documents
  * Contributor documentation

  This term emphasizes the **mechanism** (a threshold operation converts regression predictions into a binary classification event), clarifying the implementation for developers and maintainers.

### Rationale for the Distinction

The two names coexist because they serve different purposes:

1. **Marketing and User Clarity:** Practitioners understand "probabilistic regression" immediately as "a regression model that outputs probabilities." This parallel with "probabilistic classification" is intuitive.

2. **Technical Precision:** Implementers need to understand that the mechanism involves thresholding regression predictions to create binary classification targets, then calibrating with CPS + Venn-Abers. "Thresholded regression" makes this explicit.

3. **Consistency with Publications:** Research papers use "probabilistic regression" to describe the capability. Aligning with publication terminology supports citations and literature discoverability.

### Implementation Guidance

* **Public API:** Use "probabilistic regression" in docstrings, parameter descriptions, and API documentation.
* **Code Comments:** Prefer "probabilistic regression" in user-facing comments; use "thresholded regression" in internal implementation comments when describing the threshold mechanism.
* **Method Names:** Prefer "probabilistic" in public method names (e.g., `predict_probabilistic_regression()`); "thresholded" may be used in internal helper methods where the technical mechanism is relevant.
* **Tests:** Use "probabilistic regression" in test names and docstrings for user-level tests; use "thresholded regression" in implementation-level tests that directly test the threshold mechanism.

### 4a. Feature-Level Interval Propagation

Feature-level intervals in explanation rules inherit directly from the
calibrated interval learner:

**Factual rules:** Feature weights include calibrated intervals that reflect
the uncertainty in the feature's contribution. These intervals are produced
by the same calibrator that generates prediction intervals.

**Alternative rules:** Each alternative scenario's predicted value includes
its own calibrated interval, ensuring that downstream consumers can reason
about both the prediction and its confidence.

### 4b. Invariant: Inclusive Bounds at All Levels

The invariant `low <= predict <= high` applies uniformly:

* At the prediction level (instance-level prediction)
* At the feature-weight level (in factual rules)
* At the alternative scenario level (per-scenario predictions)

At the prediction and alternative scenario levels, percentile-driven regression
applies the percentile scope defined in §4.

For percentile-driven regression, open endpoints are represented in memory by
`-inf` and `inf`, never by calibration-target extrema. Factual rule-weight
intervals mirror the corresponding open prediction side; alternative
rule-prediction intervals preserve it. JSON export uses the explicit strings
`"-inf"` and `"inf"` at open endpoints, while plots may clip those endpoints to
the calibration-target range for display without changing the interval values.

Enforcement (amended 2026-10-19, #247): a violation detected in plugin batch
output (`validate_explanation_batch`) raises `ValidationError`. The prediction
orchestrator and explanation containers emit a `UserWarning` instead, as they
did before this amendment. Differences below the floating-point tolerance are
not violations (see Explicit Non-Guarantees, item 3).

### 5. Implications for interval plugins

ADR-013 defines the registry contracts that interval plugins must satisfy. This
ADR constrains *how* those plugins behave when implementing the protocols.

* Any plugin advertising **classification support** must deliver the exact
  Venn-Abers semantics documented above: per-class probability vectors and
  interval triples that correspond to calibrated Venn-Abers outputs. Plugins may
  swap the internal implementation but must document the replacement and prove
  that the resulting probabilities respect the same monotonicity and
  normalisation guarantees.
* Plugins providing **percentile regression** must expose conformal intervals
  compatible with the CPS contract. Implementations that substitute alternative
  conformal engines must still accept the percentile inputs defined in
  `CalibratedExplainer`, populate `low_high_percentiles` metadata, and return the
  `(median, low, high)` triple so downstream consumers cannot tell the difference
  from the legacy CPS path.
* Plugins supporting **thresholded regression** must produce calibrated
  probability intervals for threshold events. Implementations may derive those
  probabilities through alternative scoring functions, but they must still
  present the event as a classification task and emit the same `predict`, `low`,
  and `high` probability cube described above. Any deviation (e.g., returning a
  percentile-style band) violates the core semantics and requires a new ADR.
* Plugin documentation MUST reference this ADR to explain how their calibrator
  satisfies the legacy semantics, and new implementations should ship targeted
  tests showing the same payload fields (`low_high_percentiles` or
  `y_threshold`) are populated with the expected meaning.


## Governed claims

- `CE-CAP-PRED-001` — calibrated_explanations returns calibrated uncertainty intervals for predictions   via WrapCalibratedExplainer.predict with uq_interval=True (or predict_proba with   uq_interval=True for classification). The returned low and high bounds represent   calibrated uncertainty around the point prediction.
- `CE-CAP-PRED-CLASS-001` — calibrated_explanations produces Venn-Abers calibrated class probabilities for   binary and multiclass classification tasks via WrapCalibratedExplainer.predict_proba,   returning a probability array bounded in [0, 1] with shape matching the input, and   class label arrays via WrapCalibratedExplainer.predict.
- `CE-CAP-PRED-PROB-001` — calibrated_explanations supports probabilistic regression queries: given a scalar   threshold, WrapCalibratedExplainer.predict_proba(X, threshold=y_threshold) returns   the calibrated probability that the regression target is at or below the threshold,   P(Y <= threshold | X), as an array bounded in [0, 1] with shape matching the input.

## Consequences

Positive:

* Contributors have a single reference describing how classification,
  percentile regression, and thresholded regression compose CPS and Venn-Abers.
* Documentation clarifies why percentile metadata is optional (it only applies
  to regression without thresholds) and why thresholded regression emits
  probability-style intervals.
* Downstream features such as telemetry, JSON export, and `get_confidence`
  retain consistent semantics because their expectations are now documented.

Negative / Risks:

* The ADR reflects current behaviour; any future change to CPS/Venn-Abers
  integration requires updating this document to avoid renewed ambiguity.
* No runtime code was altered, so existing misconceptions in older materials
  remain until linked or revised.

## Explicit Non-Guarantees

While CE manages the structural formatting above, CE expressly **does not contractually guarantee** the physical statistical constraints of its underlying third-party dependencies (`crepes`, `venn-abers`):

1. **Exchangeability & Theoretical Coverage**: CE assumes the calibration data inputted via the wrapper is statistically exchangeable with production inferences. CE does not scan for drift, nor guarantees continuous perfect 90% confidence intervals if out-of-distribution (OOD) data is supplied.
2. **Absolute Parity/Monotonicity Checking**: CE trusts `venn-abers` vector generation and `crepes` conformal arrays. CE does not constantly test whether normalization or monotonicity math formulas successfully hold within third-party code.
3. **Epsilon Soft Coercion**: Small floating-point differences (e.g. drift < `1e-8`) outside the `low <= predict <= high` interval are coercively bounded to preserve system structural validity rather than fatally failing the pipeline. Hard validation (`ValidationError`) only occurs on stark logical breaches.
4. **Feature-Level Interval Propagation limits**: The rule weights and alternative scenario explanations inherit boundary formats, but the theoretical mathematical coverage bounds of those *derived* properties are not formally and empirically tested.
5. **Cross-threshold coherence**: Probabilities for different threshold events are calibrated separately and are not guaranteed to be monotone in the threshold or to form a predictive distribution (§3, scalar event semantics).

## Status & Follow-up

* Adopted as the canonical explanation of calibrated interval architectural mapping semantics, heavily caveated by the explicit non-guarantees section above.
* Link developer documentation and release planning templates to this ADR when
  referencing interval behaviour or requesting changes that depend on it.
* Future enhancements (e.g., alternative probabilistic calibrators) must state
  explicitly whether they replace CPS, Venn-Abers, or both within each mode.
* 2026-10-15 amendment (§3, score function and instance-wise contract): CE 1.0.1
  scored test objects with crepes' smoothed CPD value, whose random term crepes
  draws by row index after reseeding, and with a CPS fitted on all calibration
  data. The same object could therefore receive different calibrated
  probabilities depending on batch composition, and the score function differed
  from the one Venn-Abers was calibrated on. Both CPS and Venn-Abers are retained;
  only the scorer changed. Evidence:
  `development/finished-work/threshold_regression_batch_invariance_report.md`.
* 2026-10-20 amendment (§3, Venn-Abers score representation; #251): The
  unsmoothed split-CPS score is rounded to 10 decimal places for both the
  Venn-Abers fit and test lookup in thresholded regression. This preserves
  equal scalar scores and merges floating-point variants of equal tuple-event
  scores while retaining the CPS grid resolution at tested calibration sizes.
  The deterministic score function and instance-wise contract remain intact.
  Classification still uses its existing four-decimal fit behaviour; percentile
  regression does not use this Venn-Abers path.
  Twelve decimal places were rejected: at 19,999 split-CPS grid steps, two
  floating-point forms of the same tuple score can round differently and move
  an upper interval endpoint from 0.75 to 1.00.
  In five seeded synthetic regression splits (150 held-out cases each), mean
  Brier scores changed from 0.09561 to 0.09428 for scalar thresholds and from
  0.13132 to 0.13053 for tuple thresholds; ten-bin ECE changed from 0.08248 to
  0.08105 and from 0.10802 to 0.10502 respectively. Mean interval widths
  changed from 0.12168 to 0.10228 and from 0.11555 to 0.10086. These are
  descriptive checks, not statistical calibration or coverage guarantees.
* 2026-12-02 amendment (§3, scalar event semantics; #252): documentation only;
  no algorithm, output or API change. Diagnostic runs on selected seeds
  showed adjacent-threshold estimates that decrease while the split-CPS
  scores increase. Those seeds were chosen as extreme cases, so their rates
  do not estimate prevalence. The amendment states what is and is not
  guaranteed; it does not change behaviour and opens no research gate.
