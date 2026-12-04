"""Out-of-bag calibration correctness (issue #272).

With ``oob=True`` the calibration rows are the learner's training rows. The
calibrators must be fitted on the learner's out-of-bag (OOB) predictions and
the *observed* targets:

* classification: Venn-Abers on ``(oob_decision_function_, observed labels)``;
* regression: conformal predictive system on ``y - oob_prediction_``;
* thresholded regression: events derived from the observed targets.

Predictions for new instances keep using the ordinary fitted learner.

Each test compares CE's public output with a reference built directly from
the ``venn_abers`` and ``crepes`` packages on the correct calibration inputs.
The datasets are constructed so that observed labels differ from the OOB
argmax, OOB probabilities differ materially from in-sample probabilities, and
observed regression targets differ from the OOB predictions; a calibrator
fitted on substituted targets or in-sample predictions cannot match the
references.
"""

from __future__ import annotations

import crepes
import numpy as np
import pandas as pd
import pytest
import venn_abers
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from calibrated_explanations import RejectPolicySpec, WrapCalibratedExplainer
from calibrated_explanations.utils.exceptions import (
    ConfigurationError,
    ValidationError,
)

pytestmark = pytest.mark.integration

SEED = 42  # CalibratedExplainer default seed; drives the thresholded split.
N_TRAIN = 240


# ---------------------------------------------------------------------------
# Data and model construction
# ---------------------------------------------------------------------------


def _classification_data(n_classes: int):
    x, y = make_classification(
        n_samples=N_TRAIN + 40,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        flip_y=0.25,
        random_state=7,
    )
    return x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:]


def _regression_data():
    x, y = make_regression(n_samples=N_TRAIN + 40, n_features=5, noise=40.0, random_state=7)
    return x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:]


def _oob_classifier(x, y, random_state=0):
    return RandomForestClassifier(n_estimators=60, oob_score=True, random_state=random_state).fit(
        x, y
    )


def _oob_regressor(x, y):
    return RandomForestRegressor(n_estimators=60, oob_score=True, random_state=0).fit(x, y)


def _wrap(learner, x, y, **calibrate_kwargs):
    wrapper = WrapCalibratedExplainer(learner)
    assert wrapper.fitted is True
    wrapper.calibrate(x, y, oob=True, **calibrate_kwargs)
    assert wrapper.calibrated is True
    return wrapper


def _encode(y, classes):
    """Index of each observed label in ``learner.classes_`` (CE's internal encoding)."""
    lookup = {label: i for i, label in enumerate(np.asarray(classes).tolist())}
    return np.array([lookup[label] for label in np.asarray(y).tolist()], dtype=int)


# ---------------------------------------------------------------------------
# Independent references (venn_abers / crepes on the correct inputs)
# ---------------------------------------------------------------------------


def _va_binary(cal_scores, cal_targets, test_scores):
    va = venn_abers.VennAbers()
    va.fit(cal_scores, cal_targets, precision=4)
    _, p0p1 = va.predict_proba(test_scores)
    return p0p1[:, 0], p0p1[:, 1]


def _va_binary_reference(cal_proba, cal_targets, test_proba, cal_bins=None, test_bins=None):
    if cal_bins is None:
        return _va_binary(cal_proba, cal_targets, test_proba)
    low, high = np.zeros(len(test_proba)), np.zeros(len(test_proba))
    for b in np.unique(cal_bins):
        mask = test_bins == b
        low[mask], high[mask] = _va_binary(
            cal_proba[cal_bins == b], cal_targets[cal_bins == b], test_proba[mask]
        )
    return low, high


def _va_multiclass_reference(cal_proba, cal_targets, test_proba):
    n_classes = cal_proba.shape[1]
    low, high = np.zeros(test_proba.shape), np.zeros(test_proba.shape)
    for c in range(n_classes):
        low[:, c], high[:, c] = _va_binary(
            np.column_stack([1 - cal_proba[:, c], cal_proba[:, c]]),
            (cal_targets == c).astype(int),
            np.column_stack([1 - test_proba[:, c], test_proba[:, c]]),
        )
    point = high / (1 - low + high)
    total = point.sum(axis=1, keepdims=True)  # default SCALE normalization
    return point / total, low / total, high / total


def _cps_interval_reference(residuals, test_hat, percentiles, cal_bins=None, test_bins=None):
    cps = crepes.ConformalPredictiveSystem().fit(residuals=residuals, bins=cal_bins, seed=SEED)
    interval = cps.predict(
        y_hat=test_hat,
        lower_percentiles=[percentiles[0], 50],
        higher_percentiles=[percentiles[1], 50],
        bins=test_bins,
    )
    return (interval[:, 1] + interval[:, 3]) / 2, interval[:, 0], interval[:, 2]


def _threshold_reference(cal_hat, y_observed, test_hat, threshold):
    """Split-CPS scores calibrated by Venn-Abers on observed threshold events."""
    n = len(y_observed)
    order = np.random.default_rng(SEED).permutation(n).tolist()
    cps_part, va_part = order[: n // 2], order[n // 2 :]
    cps = crepes.ConformalPredictiveSystem().fit(
        residuals=(y_observed - cal_hat)[cps_part], sigmas=np.ones(len(cps_part)), seed=SEED
    )

    def scores(y_hat):
        def cdf(value):
            return cps.predict(y_hat=y_hat, sigmas=np.ones(len(y_hat)), y=value, smoothing=False)

        p = (
            cdf(threshold[1]) - cdf(threshold[0])
            if isinstance(threshold, tuple)
            else cdf(threshold)
        )
        p = np.round(np.asarray(p, dtype=float), 10)
        return np.column_stack([1 - p, p])

    observed = y_observed[va_part]
    if isinstance(threshold, tuple):
        events = (threshold[0] < observed) & (observed <= threshold[1])
    else:
        events = observed <= threshold
    va = venn_abers.VennAbers()
    va.fit(scores(cal_hat[va_part]), events.astype(int), precision=None)
    _, p0p1 = va.predict_proba(scores(test_hat))
    return p0p1[:, 0], p0p1[:, 1]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


LABEL_SPACES = {
    "contiguous": lambda y: y,
    "non_contiguous_numeric": lambda y: np.where(y == 1, 7, 3),
    "string": lambda y: np.where(y == 1, "yes", "no"),
}


@pytest.mark.parametrize("label_space", sorted(LABEL_SPACES))
def test_should_calibrate_oob_probabilities_against_observed_labels_when_binary(label_space):
    # Arrange
    x, y_raw, x_test = _classification_data(n_classes=2)
    y = LABEL_SPACES[label_space](y_raw)
    learner = _oob_classifier(x, y)
    oob = learner.oob_decision_function_
    observed = _encode(y, learner.classes_)
    in_sample = learner.predict_proba(x)
    assert np.any(np.argmax(oob, axis=1) != observed)  # labels differ from OOB argmax
    assert np.max(np.abs(oob - in_sample)) > 0.3  # OOB differs from in-sample
    expected_low, expected_high = _va_binary_reference(oob, observed, learner.predict_proba(x_test))

    # Act
    wrapper = _wrap(learner, x, y)
    proba, (low, high) = wrapper.predict_proba(x_test, uq_interval=True)

    # Assert
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)
    np.testing.assert_allclose(
        proba[:, 1], expected_high / (1 - expected_low + expected_high), atol=1e-12
    )
    np.testing.assert_array_equal(wrapper.explainer.y_cal, observed)


@pytest.mark.parametrize("label_space", ["contiguous", "string", "categorical"])
def test_should_calibrate_oob_probabilities_against_observed_labels_when_multiclass(label_space):
    # Arrange
    x, y_raw, x_test = _classification_data(n_classes=3)
    names = np.array(["bird", "cat", "dog"])
    if label_space == "contiguous":
        y = y_raw
    elif label_space == "string":
        y = names[y_raw]
    else:
        y = pd.Categorical(names[y_raw])
    learner = _oob_classifier(x, y)
    oob = learner.oob_decision_function_
    observed = _encode(np.asarray(y), learner.classes_)
    assert np.any(np.argmax(oob, axis=1) != observed)
    expected_proba, expected_low, expected_high = _va_multiclass_reference(
        oob, observed, learner.predict_proba(x_test)
    )

    # Act
    wrapper = _wrap(learner, x, y)
    proba, (low, high) = wrapper.predict_proba(x_test, uq_interval=True)

    # Assert
    np.testing.assert_allclose(proba, expected_proba, atol=1e-12)
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)


def test_should_keep_targets_scores_and_bins_aligned_when_mondrian_oob_classification():
    # Arrange
    x, y, x_test = _classification_data(n_classes=2)
    cal_bins, test_bins = (x[:, 0] > 0).astype(int), (x_test[:, 0] > 0).astype(int)
    learner = _oob_classifier(x, y)
    expected_low, expected_high = _va_binary_reference(
        learner.oob_decision_function_,
        y,
        learner.predict_proba(x_test),
        cal_bins=cal_bins,
        test_bins=test_bins,
    )

    # Act
    wrapper = _wrap(learner, x, y, bins=cal_bins)
    _, (low, high) = wrapper.predict_proba(x_test, uq_interval=True, bins=test_bins)

    # Assert
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)


def test_should_use_oob_calibration_in_factual_and_alternative_explanations():
    # Arrange
    x, y, x_test = _classification_data(n_classes=2)
    learner = _oob_classifier(x, y)
    expected_low, expected_high = _va_binary_reference(
        learner.oob_decision_function_, y, learner.predict_proba(x_test[:3])
    )
    wrapper = _wrap(learner, x, y)

    # Act
    factual = wrapper.explain_factual(x_test[:3])
    alternative = wrapper.explore_alternatives(x_test[:3])

    # Assert
    for explanations in (factual, alternative):
        for i, explanation in enumerate(explanations):
            assert explanation.prediction["low"] == pytest.approx(expected_low[i], abs=1e-12)
            assert explanation.prediction["high"] == pytest.approx(expected_high[i], abs=1e-12)


def test_should_recalibrate_from_new_learner_oob_when_reinitialized_without_data():
    # Arrange
    x, y, x_test = _classification_data(n_classes=2)
    wrapper = _wrap(_oob_classifier(x, y), x, y)
    refit = _oob_classifier(x, y, random_state=1)
    expected_low, expected_high = _va_binary_reference(
        refit.oob_decision_function_, y, refit.predict_proba(x_test)
    )

    # Act
    wrapper.explainer.reinitialize(refit)
    _, (low, high) = wrapper.explainer.predict_proba(x_test, uq_interval=True)

    # Assert
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mondrian", [False, True], ids=["standard", "mondrian"])
def test_should_fit_cps_on_observed_minus_oob_residuals_when_regression(mondrian):
    # Arrange
    x, y, x_test = _regression_data()
    learner = _oob_regressor(x, y)
    oob = learner.oob_prediction_
    assert np.max(np.abs(y - oob)) > 10.0  # observed targets differ from OOB
    cal_bins = (x[:, 0] > 0).astype(int) if mondrian else None
    test_bins = (x_test[:, 0] > 0).astype(int) if mondrian else None
    expected = _cps_interval_reference(
        y - oob, learner.predict(x_test), (10, 90), cal_bins=cal_bins, test_bins=test_bins
    )
    calibrate_kwargs = {"bins": cal_bins} if mondrian else {}

    # Act
    wrapper = _wrap(learner, x, y, **calibrate_kwargs)
    median, (low, high) = wrapper.predict(
        x_test, uq_interval=True, low_high_percentiles=(10, 90), bins=test_bins
    )

    # Assert
    np.testing.assert_allclose(median, expected[0], atol=1e-9)
    np.testing.assert_allclose(low, expected[1], atol=1e-9)
    np.testing.assert_allclose(high, expected[2], atol=1e-9)
    np.testing.assert_array_equal(wrapper.explainer.y_cal, y)


@pytest.mark.parametrize("threshold", [0.0, (-60.0, 60.0)], ids=["scalar", "interval"])
def test_should_derive_threshold_events_from_observed_targets_when_oob_regression(threshold):
    # Arrange
    x, y, x_test = _regression_data()
    learner = _oob_regressor(x, y)
    expected_low, expected_high = _threshold_reference(
        learner.oob_prediction_, y, learner.predict(x_test), threshold
    )

    # Act
    wrapper = _wrap(learner, x, y)
    proba, (low, high) = wrapper.predict_proba(x_test, uq_interval=True, threshold=threshold)

    # Assert
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)
    np.testing.assert_allclose(
        proba[:, 1], expected_high / (1 - expected_low + expected_high), atol=1e-12
    )


def test_should_explain_with_oob_regression_calibration():
    # Arrange
    x, y, x_test = _regression_data()
    learner = _oob_regressor(x, y)
    expected_median, expected_low, expected_high = _cps_interval_reference(
        y - learner.oob_prediction_, learner.predict(x_test[:3]), (5, 95)
    )
    wrapper = _wrap(learner, x, y)

    # Act
    factual = wrapper.explain_factual(x_test[:3])

    # Assert
    for i, explanation in enumerate(factual):
        assert explanation.prediction["predict"] == pytest.approx(expected_median[i], abs=1e-9)
        assert explanation.prediction["low"] == pytest.approx(expected_low[i], abs=1e-9)
        assert explanation.prediction["high"] == pytest.approx(expected_high[i], abs=1e-9)


# ---------------------------------------------------------------------------
# Validation, unsupported combinations, persistence, oob=False
# ---------------------------------------------------------------------------


def test_should_reject_oob_when_learner_has_no_oob_estimates():
    x, y, _ = _classification_data(n_classes=2)
    learner = RandomForestClassifier(n_estimators=10, random_state=0).fit(x, y)
    wrapper = WrapCalibratedExplainer(learner)

    with pytest.raises(ConfigurationError, match="oob_score=True"):
        wrapper.calibrate(x, y, oob=True)


def test_should_reject_oob_when_some_rows_were_never_out_of_bag():
    # Two trees leave many training rows in-bag for every tree; sklearn then
    # reports all-zero OOB probability rows, which must not be calibrated on.
    x, y, _ = _classification_data(n_classes=2)
    with pytest.warns(UserWarning):
        learner = RandomForestClassifier(n_estimators=2, oob_score=True, random_state=0).fit(x, y)
    wrapper = WrapCalibratedExplainer(learner)

    with pytest.raises(ValidationError, match="out-of-bag"):
        wrapper.calibrate(x, y, oob=True)


@pytest.mark.parametrize(
    "calibrate_kwargs",
    [
        {"fast": True},
        {"reject": True},
        {"predict_function": lambda x: np.full((len(x), 2), 0.5)},
        {"difficulty_estimator": object()},
    ],
    ids=["fast", "reject", "predict_function", "difficulty_estimator"],
)
def test_should_reject_unsupported_oob_combinations(calibrate_kwargs):
    x, y, _ = _classification_data(n_classes=2)
    wrapper = WrapCalibratedExplainer(_oob_classifier(x, y))

    with pytest.raises(ConfigurationError, match="oob=True"):
        wrapper.calibrate(x, y, oob=True, **calibrate_kwargs)


@pytest.mark.parametrize(
    "operation",
    [
        "append_calibration",
        "enable_fast_mode",
        "confusion_matrix",
        "reject_policy",
        "target_confidence_filter",
    ],
)
def test_should_reject_in_sample_rescoring_of_oob_calibration_rows(operation):
    x, y, x_test = _classification_data(n_classes=2)
    wrapper = _wrap(_oob_classifier(x, y), x, y)
    explainer = wrapper.explainer
    operations = {
        "append_calibration": lambda: explainer.reinitialize(explainer.learner, x[:4], y[:4]),
        "enable_fast_mode": explainer.enable_fast_mode,
        "confusion_matrix": explainer.calibrated_confusion_matrix,
        "reject_policy": lambda: wrapper.predict(x_test[:2], reject_policy=RejectPolicySpec.flag()),
        "target_confidence_filter": lambda: wrapper.explore_alternatives(
            x_test[:2]
        ).filter_by_target_confidence(),
    }

    with pytest.raises(ConfigurationError, match="oob=True"):
        operations[operation]()


def test_should_restore_oob_calibration_when_state_is_saved_and_loaded(tmp_path):
    # Arrange
    x, y, x_test = _classification_data(n_classes=2)
    learner = _oob_classifier(x, y)
    expected_low, expected_high = _va_binary_reference(
        learner.oob_decision_function_, y, learner.predict_proba(x_test)
    )
    _wrap(learner, x, y).save_state(tmp_path / "state")

    # Act
    restored = WrapCalibratedExplainer.load_state(tmp_path / "state", learner=learner)
    _, (low, high) = restored.predict_proba(x_test, uq_interval=True)

    # Assert
    assert restored.explainer.oob is True
    np.testing.assert_allclose(low, expected_low, atol=1e-12)
    np.testing.assert_allclose(high, expected_high, atol=1e-12)


def test_should_not_restore_oob_state_with_learner_lacking_oob_estimates(tmp_path):
    x, y, _ = _classification_data(n_classes=2)
    _wrap(_oob_classifier(x, y), x, y).save_state(tmp_path / "state")
    plain = RandomForestClassifier(n_estimators=10, random_state=0).fit(x, y)

    with pytest.raises(ConfigurationError, match="oob_score=True"):
        WrapCalibratedExplainer.load_state(tmp_path / "state", learner=plain)


@pytest.mark.parametrize("mode", ["classification", "regression"])
def test_should_keep_held_out_calibration_unchanged_when_oob_is_false(mode):
    # Arrange
    if mode == "classification":
        x, y, x_test = _classification_data(n_classes=2)
        learner = RandomForestClassifier(n_estimators=30, random_state=0).fit(x[:120], y[:120])
        x_cal, y_cal = x[120:], y[120:]
        expected = _va_binary_reference(
            learner.predict_proba(x_cal), y_cal, learner.predict_proba(x_test)
        )
    else:
        x, y, x_test = _regression_data()
        learner = RandomForestRegressor(n_estimators=30, random_state=0).fit(x[:120], y[:120])
        x_cal, y_cal = x[120:], y[120:]
        expected = _cps_interval_reference(
            y_cal - learner.predict(x_cal), learner.predict(x_test), (5, 95)
        )[1:]
    wrapper = WrapCalibratedExplainer(learner)

    # Act
    wrapper.calibrate(x_cal, y_cal)
    if mode == "classification":
        _, (low, high) = wrapper.predict_proba(x_test, uq_interval=True)
    else:
        _, (low, high) = wrapper.predict(x_test, uq_interval=True)

    # Assert
    assert wrapper.explainer.oob is False
    np.testing.assert_allclose(low, expected[0], atol=1e-9)
    np.testing.assert_allclose(high, expected[1], atol=1e-9)
