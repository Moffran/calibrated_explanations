# Calibrate on Out-of-Bag Predictions

Out-of-bag (OOB) calibration lets a bagging ensemble, such as a scikit-learn
random forest, use its own training set as the calibration set. Each training
row is scored only by the trees that did not see it during training. Use it
when you cannot spare data for a separate calibration set.

OOB calibration is opt-in: the default has always been `oob=False`, which
calibrates on a separate calibration set and is not affected by the issue
below.

```{important}
Releases v0.5.1 to v1.1.1 implemented `oob=True` incorrectly. If you never
passed `oob=True`, no action is needed. Otherwise, every
prediction, uncertainty interval and explanation produced with `oob=True`
before v1.1.2 may be wrong. See
{ref}`remediation-for-earlier-releases`.
```

## Calibrate

Fit the learner with `oob_score=True`. Then calibrate on the **same training
rows, in the same order**, with `oob=True`:

```python
from sklearn.ensemble import RandomForestClassifier

from calibrated_explanations import WrapCalibratedExplainer

explainer = WrapCalibratedExplainer(
    RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0)
)
explainer.fit(x_train, y_train)
assert explainer.fitted

explainer.calibrate(x_train, y_train, oob=True)
assert explainer.calibrated

probabilities, (low, high) = explainer.predict_proba(x_test, uq_interval=True)
explanations = explainer.explain_factual(x_test)
```

Regression works the same way with `RandomForestRegressor(oob_score=True)`,
including `low_high_percentiles` and thresholded `predict_proba(...,
threshold=...)`.

## What CE fits

| Task | Calibrator | Calibration inputs |
|---|---|---|
| Classification | Venn-Abers | the learner's `oob_decision_function_` and the observed labels |
| Regression | Conformal predictive system | residuals `y_train - oob_prediction_` |
| Thresholded regression | Venn-Abers on CPS scores | OOB predictions; events from the observed `y_train` |

The observed targets are used as given. New instances are always predicted with
the full fitted learner.

## Requirements

CE checks the following and raises an error if a check fails:

- The learner exposes `oob_decision_function_` (classification) or
  `oob_prediction_` (regression).
- There is one OOB prediction per calibration row.
- Every OOB probability row is finite and sums to one. A row that was never out
  of bag has no OOB prediction; increase `n_estimators` in that case.
- For classification, the calibration labels contain exactly the learner's
  classes, which fix the order of the OOB probability columns.

You are responsible for the following, which CE cannot check:

- The calibration rows are the learner's training rows, in their original
  order.
- For regression, every training row was out of bag at least once.
  scikit-learn reports such rows with a prediction of 0 and warns when you fit
  the learner.
- Mondrian categories (`bins=` or `mc=`) for the training rows are not derived
  from in-sample predictions of the same learner. Use feature-based categories,
  or OOB-based ones.

## Unsupported combinations

The following combinations would score the training rows in-sample, or have no
OOB predictions to use. CE rejects them with a `ConfigurationError` instead of
silently calibrating in-sample:

- FAST explanations (`fast=True`, `explain_fast`, `enable_fast_mode`).
- A `difficulty_estimator`.
- A custom `predict_function`.
- An interval plugin other than the built-in `core.interval.legacy`.
- Appending calibration data with `reinitialize(learner, xs, ys)`.
  `reinitialize(learner)` without new data is supported: it reads the new
  learner's OOB predictions.
- Reject policies, `calibrated_confusion_matrix()` and
  `filter_by_target_confidence()`.

To use any of these, calibrate on a separate calibration set with `oob=False`.

## Statistical limitations

OOB calibration is not split-conformal calibration. Each training row is
scored by the subset of trees that did not see it, while a new instance is
scored by the full ensemble. Calibration and test scores are therefore not
exchangeable, and the finite-sample validity guarantees of Venn-Abers and
conformal predictive systems do not apply exactly. Treat OOB-calibrated
probabilities and intervals as approximately calibrated. When you need formal
coverage or calibration guarantees, calibrate on a held-out calibration set.

## Saving and loading

`save_state()` records that the explainer was calibrated with `oob=True`.
`load_state()` then requires the original fitted learner, which must still
expose its OOB predictions for the saved calibration rows.

(remediation-for-earlier-releases)=
## Remediation for earlier releases

In releases v0.5.1 to v1.1.1, `oob=True` replaced the observed calibration
targets with the learner's own OOB predictions. The calibrators then scored the
training rows with in-sample predictions. Calibration therefore measured
agreement with the model, not with the observed outcomes.

After upgrading to v1.1.2:

1. Calibrate again with `oob=True`, or on a held-out calibration set.
2. Regenerate every prediction, probability, interval, explanation, plot,
   narrative and stored `to_json()` payload that was produced with `oob=True`.
3. Do not reuse states saved with `oob=True` by an earlier release. They hold
   the wrong targets, and loading them does not correct them. Older states do
   not record that `oob=True` was used, so check your own records to find them.
