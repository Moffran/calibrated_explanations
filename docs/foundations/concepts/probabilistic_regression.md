# Probabilistic and interval regression

This page explains the two regression modes and how they differ.

For full guarantees, assumptions, and non-guarantees, use
{doc}`calibrated_interval_semantics`.

## Mode routing

| Mode | API signal | Output | Primary question |
| --- | --- | --- | --- |
| Percentile or interval regression | `predict(..., uq_interval=True, low_high_percentiles=...)` | Numeric prediction with CPS percentile interval | Where will `y` fall? |
| Probabilistic or thresholded regression | `predict_proba(..., threshold=...)` | Calibrated event probability with interval | How likely is an event on `y`? |

## Examples

```python
pred, (low, high) = explainer.predict(
    X,
    uq_interval=True,
    low_high_percentiles=(5, 95),
)

p, (plo, phi) = explainer.predict_proba(
    X,
    threshold=150,
    uq_interval=True,
)
```

Interval mode and probabilistic mode can be used on the same calibrated
explainer. The `threshold` argument selects probabilistic mode.

## What a threshold probability means

This section is the reference for how probabilistic regression probabilities
should be read; other pages link here.

### One event per threshold

Each threshold defines one event, and CE estimates the probability of that
event for the instance `x`, for example `P(y <= t | x)`:

| `threshold=` | Event |
| --- | --- |
| scalar `t` | `y <= t` |
| tuple `(a, b)` | `a < y <= b` |
| sequence with one value per instance | each instance's own scalar or tuple event |

CE computes it in two steps. The calibration set is split in two. A conformal
predictive system (CPS) fitted on the first half turns the model's prediction
into an uncalibrated score for the event: the CPS distribution value at `t`
(for a tuple, the CPS value at `b` minus the value at `a`). A Venn-Abers
calibrator is then fitted on the second half, with labels that record whether
each calibration target satisfies the event. That calibrator is specific to the
event: every distinct threshold, and every instance with its own threshold, gets
its own Venn-Abers calibrator.

### What is and is not guaranteed

Four different properties are easy to confuse:

- **Venn-Abers multiprobability validity.** For one event, Venn-Abers returns a
  pair of probabilities, the `(low, high)` returned with `uq_interval=True`.
  Under exchangeability of calibration and test data, Venn-Abers theory makes
  this pair valid in the multiprobability sense: one member of the pair, which
  one depending on the unknown outcome, is calibrated for that event. The
  property is about the pair for one event, not about a single number.
- **The point probability.** The returned probability summarises the pair (by
  default the regularised value `high / (1 - low + high)`). It is a point
  estimate and does not inherit the pair's validity property.
- **Empirical calibration.** Whether the point probabilities match observed
  frequencies on your data is an empirical question, checked with held-out
  diagnostics such as reliability curves or Brier scores. No such check is a
  guarantee.
- **Joint coherence across thresholds.** Nothing makes the probabilities for
  different events agree with each other. The CPS distribution is monotone in
  `t` for every instance, but each threshold's Venn-Abers calibrator is fitted
  separately, on different labels. For `t1 < t2` the estimate of
  `P(y <= t1 | x)` can therefore exceed that of `P(y <= t2 | x)`, and so can
  the interval endpoints. This alone does not show that either calibrator is
  wrong: each property above holds, or fails, one event at a time.

Consequences:

- A set of scalar-threshold probabilities is not a predictive distribution
  (CDF), and CE has no API that returns one.
- A tuple `(a, b)` is calibrated directly on the event `a < y <= b`. It is not
  the difference between the scalar probabilities for `b` and `a`, and that
  difference is not a calibrated interval probability; it can even be negative.
- Do not sort, clip or isotonically smooth probabilities across thresholds to
  make them monotone. Such post-processing changes the outputs, and nothing
  shows which calibration property, if any, survives it. CE does not do it, and
  it would need its own analysis before being relied on.

The formal decision is recorded in ADR-021 §3 (maintainer-only docs set).

## Related pages

- {doc}`../../get-started/quickstart_regression`
- {doc}`../how-to/interpret_explanations`
- {doc}`../../tasks/probabilistic_regression`

Entry-point tier: Tier 3.
