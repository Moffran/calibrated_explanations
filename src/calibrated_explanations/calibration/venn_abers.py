# ruff: noqa: N999
# pylint: disable=unknown-option-value
# pylint: disable=invalid-name, line-too-long, too-many-instance-attributes, too-many-arguments, too-many-positional-arguments, fixme
"""Venn-Abers calibration utilities for post-processing model probabilities.

Wraps the `venn_abers` package to offer Mondrian-aware calibration
integrated with the calibrated explanations toolkit.

Part of ADR-001: Core Decomposition Boundaries (Stage 1a).
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any, Mapping

import numpy as np
import venn_abers as va

from ..core.prediction.interval_summary import IntervalSummary, coerce_interval_summary
from ..utils import convert_targets_to_numeric
from ..utils.exceptions import ConfigurationError
from .normalization_strategy import NormalizationStrategy, coerce_normalization_strategy
from .primitive_checksum import primitive_checksums, verify_primitive_checksum

# Split-CPS tuple scores subtract two floating-point CPD values. Ten decimal
# places merge arithmetic noise, including near-boundary cases at 20,000 CPS
# grid steps, while preserving distinct scores at that resolution.
PROBABILISTIC_REGRESSION_SCORE_PRECISION = 10


@contextmanager
def _ignore_runtime_warnings():
    """Suppress RuntimeWarning only within the current Venn-Abers call scope."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


class VennAbers:
    """Calibrate probabilistic predictions with the Venn-Abers method.

    Parameters
    ----------
        x_cal : array-like
            Calibration feature set used to fit the post-hoc model.
        y_cal : array-like
            Calibration target values.
        learner : object
            Estimator exposing a `predict_proba` method.
        bins : array-like, optional
            Mondrian categories associated with the calibration data.
        cprobs : array-like, optional
            Pre-computed calibration probabilities.
        difficulty_estimator : callable, optional
            Callable that scores sample difficulty.
        predict_function : callable, optional
            Custom probability function overriding `learner.predict_proba`.

    Attributes
    ----------
        de : callable or None
            Difficulty estimator applied to inputs.
        learner : object
            Base estimator used for predictions.
        x_cal : array-like
            Calibration feature set.
        ctargets : ndarray
            Numeric calibration targets.
        cprobs : ndarray
            Calibration probabilities for each sample.
        bins : array-like or None
            Mondrian categories used during calibration.
        va : dict or venn_abers.VennAbers
            Underlying Venn-Abers models fitted per class or bin.
    """

    score_precision: int | None = None

    def __init__(
        self,
        x_cal,
        y_cal,
        learner,
        bins=None,
        cprobs=None,
        difficulty_estimator=None,
        predict_function=None,
    ):
        """Initialize the VennAbers calibrator.

        Parameters
        ----------
            x_cal : array-like
                Calibration feature set.
            y_cal : array-like
                Calibration target values.
            learner : object
                Estimator exposing a `predict_proba` method.
            bins : array-like, optional
                Mondrian categories associated with calibration data.
            cprobs : array-like, optional
                Pre-computed calibration probabilities.
            difficulty_estimator : callable, optional
                Callable that scores sample difficulty.
            predict_function : callable, optional
                Custom function used instead of `learner.predict_proba`.
        """
        self.y_cal_numeric, self.label_map = self._encode_targets(y_cal)
        self.original_labels = y_cal

        self.de = difficulty_estimator
        self.learner = learner
        self._predict_proba = (
            predict_function if predict_function is not None else learner.predict_proba
        )
        self.x_cal = x_cal
        self._is_multiclass = len(np.unique(self.y_cal_numeric)) > 2

        cprobs = self._predict_proba_with_difficulty(x_cal) if cprobs is None else cprobs
        self.cprobs = cprobs
        self.bins = bins
        self.score_precision = type(self).score_precision

        self.ctargets = self.y_cal_numeric

        self._fit_va()

    @staticmethod
    def _encode_targets(y_cal: Any) -> tuple[np.ndarray, dict[Any, int] | None]:
        """Return numeric calibration targets and the label map, if one was needed."""
        return convert_targets_to_numeric(y_cal)

    def _prepare_scores(self, probs: np.ndarray) -> np.ndarray:
        """Apply the same optional precision contract to fit and lookup scores."""
        if self.score_precision is None:
            return probs
        prepared = np.array(probs, copy=True)
        prepared[:, 1] = np.round(prepared[:, 1], self.score_precision)
        prepared[:, 0] = 1 - prepared[:, 1]
        return prepared

    def _fit_va(self) -> None:
        """Fit underlying Venn-Abers models from stored calibration arrays."""
        cprobs = self._prepare_scores(np.asarray(self.cprobs))
        fit_precision = 4 if self.score_precision is None else None
        with _ignore_runtime_warnings():
            if self.is_mondrian():
                self.va = {}
                if self.is_multiclass():
                    tmp_probs = np.zeros((cprobs.shape[0], 2))
                    for c in np.unique(self.ctargets):
                        self.va[c] = {}
                        tmp_probs[:, 0] = 1 - cprobs[:, c]
                        tmp_probs[:, 1] = cprobs[:, c]
                        for b in np.unique(self.bins):
                            va_class_bin = va.VennAbers()
                            va_class_bin.fit(
                                tmp_probs[self.bins == b, :],
                                np.multiply(c == self.ctargets[self.bins == b], 1),
                                precision=fit_precision,
                            )
                            self.va[c][b] = va_class_bin
                else:
                    for b in np.unique(self.bins):
                        va_bin = va.VennAbers()
                        va_bin.fit(
                            cprobs[self.bins == b, :],
                            self.ctargets[self.bins == b],
                            precision=fit_precision,
                        )
                        self.va[b] = va_bin
            elif self.is_multiclass():
                self.va = {}
                tmp_probs = np.zeros((cprobs.shape[0], 2))
                for c in np.unique(self.ctargets):
                    tmp_probs[:, 0] = 1 - cprobs[:, c]
                    tmp_probs[:, 1] = cprobs[:, c]
                    va_class = va.VennAbers()
                    va_class.fit(
                        tmp_probs, np.multiply(c == self.ctargets, 1), precision=fit_precision
                    )
                    self.va[c] = va_class
            else:
                self.va = va.VennAbers()
                self.va.fit(cprobs, self.ctargets, precision=fit_precision)

    def _predict_proba_with_difficulty(self, x, bins=None):
        """Augment raw probabilities with optional difficulty adjustments."""
        if "bins" in self._predict_proba.__code__.co_varnames:
            probs = self._predict_proba(x, bins=bins)
        else:
            probs = self._predict_proba(x)
        if self.de is not None:
            difficulty = self.de.apply(x)
            # Alternative difficulty scaling methods are available for experimentation:
            #   method = logit_based_scaling_list
            #   method = sigmoid_scaling_list
            # By default, exponent_scaling_list is used. To try a different scaling method,
            # uncomment the corresponding line above. See documentation for details.
            method = exponent_scaling_list
            if self.is_multiclass():
                probs_tmp = method(probs, difficulty)
            else:
                probs_tmp = method(probs, np.repeat(difficulty, 2).reshape(-1, 2))
            probs = np.array([np.asarray(tmp) for tmp in probs_tmp])
        return probs

    def predict(self, x, bins=None):
        """Predict the class of the test samples.

        Parameters
        ----------
            x (n_test_samples, n_features): Test samples.
            bins (array-like of shape (n_samples,), optional): Mondrian categories.

        Returns
        -------
            ndarray: Predicted classes based on the regularized VennAbers probabilities.
                If multiclass, the predicted class is 1 if the prediction from the underlying model is the same after calibration and 0 otherwise.
        """
        if self.is_multiclass():
            tmp, _ = self.predict_proba(x, bins=bins)
            return np.asarray(np.round(tmp[:, 1]))
        tmp = self.predict_proba(x, bins=bins)[:, 1]
        return np.asarray(np.round(tmp))

    # pylint: disable=too-many-locals, too-many-branches
    def predict_proba(
        self,
        x,
        output_interval=False,
        classes=None,
        bins=None,
        interval_summary=None,
        normalization=NormalizationStrategy.SCALE,
        normalize=None,
    ):
        """Predict the probabilities of the test samples, optionally outputting the VennAbers interval.

        Parameters
        ----------
            x (n_test_samples, n_features): Test samples.
            output_interval (bool, optional): If true, the VennAbers intervals are outputted. Defaults to False.
            classes (array-like, optional): A list of predicted classes. Defaults to None.
            bins (array-like of shape (n_samples,), optional): Mondrian categories.
            interval_summary (IntervalSummary or str, optional): Strategy for selecting the
                point estimate from the interval bounds. Defaults to regularized mean.
            normalization (NormalizationStrategy or str, optional): Strategy for normalizing
                multiclass OvR outputs. Only affects the multiclass branch; ignored for binary
                classification. One of:

                - ``NormalizationStrategy.SCALE`` (default, ``"scale"``): scale both bounds
                  and point estimates uniformly by ``1/S`` (``S = Σ_c p_c``), so that point
                  estimates sum to 1, relative width ordering across classes is preserved, and
                  bounds remain consistent with point estimates.

                - ``NormalizationStrategy.SIMPLEX`` (``"simplex"``): preserve raw VA bounds;
                  normalize only the point estimates to sum to 1.  Interval widths reflect
                  per-class calibrator uncertainty and differ across classes.

                - ``NormalizationStrategy.COHERENCE`` (``"coherence"``): enforce the additive
                  coherence constraint ``h_c + Σ_{k≠c} l_k = 1`` for every class c by
                  adjusting upper bounds while preserving lower bounds.  As a mathematical
                  consequence all interval widths become equal (``D = 1 − Σ_k l_k``).
                  Point estimates are then simplex-normalized.

                - ``NormalizationStrategy.NONE`` (``"none"``): return raw, un-normalized VA
                  outputs.  Useful for diagnostics.

            normalize (bool, optional): Removed in v0.11.5. The legacy bool passthrough
                is no longer accepted: passing ``True`` or ``False`` now raises
                ``ValidationError``. Use ``normalization=NormalizationStrategy.<MEMBER>``
                instead.

        Returns
        -------
            ndarray: Regularized VennAbers probabilities for the test samples.
            If output_interval is true, the VennAbers intervals are also returned:
                low (n_test_samples,): Lower bounds of the VennAbers interval for each test sample.
                high (n_test_samples,): Upper bounds of the VennAbers interval for each test sample.

        Raises
        ------
        ValidationError
            If ``normalize`` is set (bool passthrough is removed) or ``normalization``
            is not a recognised ``NormalizationStrategy`` member/string. If
            ``interval_summary`` is set to an unrecognised value.
        """
        with _ignore_runtime_warnings():
            # Legacy bool `normalize=` passthrough was removed in v0.11.5; any non-None
            # value (including False) now fails fast via coerce_normalization_strategy
            # instead of silently resolving to SCALE.
            if normalize is not None:
                normalization = coerce_normalization_strategy(normalize)
            else:
                normalization = coerce_normalization_strategy(normalization)
            tprobs = self._prepare_scores(
                np.asarray(self._predict_proba_with_difficulty(x, bins=bins))
            )
            p0p1 = np.zeros((tprobs.shape[0], 2))
            va_proba = np.zeros(tprobs.shape)
            interval_summary = coerce_interval_summary(interval_summary)

            if self.is_multiclass():
                low, high = np.zeros(tprobs.shape), np.zeros(tprobs.shape)
                tmp_probs = np.zeros((tprobs.shape[0], 2))
                for c, va_class in self.va.items():
                    tmp_probs[:, 0] = 1 - tprobs[:, c]
                    tmp_probs[:, 1] = tprobs[:, c]
                    if self.is_mondrian():
                        if bins is None:
                            raise ConfigurationError(
                                "Mondrian calibration: bins must be provided if Mondrian.",
                                details={
                                    "context": "predict_proba",
                                    "requirement": "bins parameter",
                                },
                            )
                        for b, va_class_bin in va_class.items():
                            p0p1[bins == b, :] = va_class_bin.predict_proba(
                                tmp_probs[bins == b, :]
                            )[1]
                    else:
                        p0p1 = va_class.predict_proba(tmp_probs)[1]
                    low[:, c], high[:, c] = p0p1[:, 0], p0p1[:, 1]
                    va_proba[:, c] = self._select_interval_summary(
                        low[:, c], high[:, c], interval_summary
                    )

                _simplex_summaries = (IntervalSummary.MEAN, IntervalSummary.REGULARIZED_MEAN)

                if normalization is NormalizationStrategy.COHERENCE:
                    # Enforce h_c + sum_{k≠c} l_k = 1 for all c by preserving lower bounds and
                    # setting h_c := 1 - S_low + l_c.  Mathematical side-effect: all interval
                    # widths become equal (D = 1 - S_low), erasing the per-class difficulty signal.
                    s_low = low.sum(axis=1, keepdims=True)
                    high = np.clip(1.0 - s_low + low, low, 1.0)
                    for c in range(tprobs.shape[1]):
                        va_proba[:, c] = self._select_interval_summary(
                            low[:, c], high[:, c], interval_summary
                        )
                    if interval_summary in _simplex_summaries:
                        row_sums = va_proba.sum(axis=1, keepdims=True)
                        safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)
                        va_proba = va_proba / safe_row_sums

                elif normalization is NormalizationStrategy.SIMPLEX:
                    # Preserve raw VA bounds; normalize only point estimates to sum to 1.
                    # Interval widths retain the per-class calibrator uncertainty signal.
                    if interval_summary in _simplex_summaries:
                        row_sums = va_proba.sum(axis=1, keepdims=True)
                        safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)
                        va_proba = va_proba / safe_row_sums

                elif normalization is NormalizationStrategy.SCALE:
                    # Scale both bounds and point estimates uniformly by 1/S (S = Σ_c p_c).
                    # Point estimates sum to 1; relative width ordering across classes is preserved.
                    row_sums = va_proba.sum(axis=1, keepdims=True)
                    safe_row_sums = np.where(row_sums == 0, 1.0, row_sums)
                    low = low / safe_row_sums
                    high = high / safe_row_sums
                    va_proba = va_proba / safe_row_sums

                # NormalizationStrategy.NONE: return raw outputs unchanged.
                if classes is not None:
                    if type(classes) not in (list, np.ndarray):
                        classes = [classes]
                    if output_interval:
                        return (
                            np.asarray(va_proba),
                            np.array([low[i, c] for i, c in enumerate(classes)]),
                            np.array([high[i, c] for i, c in enumerate(classes)]),
                            classes,
                        )
                    return np.asarray(va_proba), classes
                classes = np.argmax(va_proba, axis=1)
                if output_interval:
                    return np.asarray(va_proba), low, high, classes
                return np.asarray(va_proba), classes

            if self.is_mondrian():
                if bins is None:
                    raise ConfigurationError(
                        "Mondrian calibration: bins must be provided if Mondrian.",
                        details={"context": "predict_proba", "requirement": "bins parameter"},
                    )
                for b, va_bin in self.va.items():
                    p0p1[bins == b, :] = va_bin.predict_proba(tprobs[bins == b, :])[1]
            else:
                _, p0p1 = self.va.predict_proba(tprobs)
            low, high = p0p1[:, 0], p0p1[:, 1]
            tmp = self._select_interval_summary(low, high, interval_summary)
            va_proba[:, 0] = 1 - tmp
            va_proba[:, 1] = tmp
            if output_interval:
                return np.asarray(va_proba), low, high
            return np.asarray(va_proba)

    @staticmethod
    def _select_interval_summary(low, high, summary: IntervalSummary):
        """Select a point estimate from Venn-Abers interval bounds."""
        if summary is IntervalSummary.MEAN:
            return (low + high) / 2
        if summary is IntervalSummary.LOWER:
            return low
        if summary is IntervalSummary.UPPER:
            return high
        return high / (1 - low + high)

    def is_multiclass(self) -> bool:
        """Return true if the problem is multiclass.

        Returns
        -------
            bool: True if more than two classes.
        """
        return self._is_multiclass

    def is_mondrian(self) -> bool:
        """Return true if Mondrian categories are used.

        Returns
        -------
            bool: True if Mondrian.
        """
        return self.bins is not None

    def to_primitive(self) -> dict[str, Any]:
        """Serialize the calibrator into a JSON-safe primitive payload."""

        def _as_list(value: Any) -> Any:
            if value is None:
                return None
            if hasattr(value, "tolist"):
                return value.tolist()
            return list(value)

        label_map = self.label_map or {}
        original_labels = self.original_labels
        primitive: dict[str, Any] = {
            "schema_version": 2,
            "calibrator_type": "venn_abers",
            "parameters": {
                "is_multiclass": bool(self.is_multiclass()),
                "is_mondrian": bool(self.is_mondrian()),
                "score_precision": self.score_precision,
            },
            "fields": {
                "y_cal_numeric": _as_list(self.y_cal_numeric),
                "label_map": {str(key): value for key, value in label_map.items()},
                "original_labels": _as_list(original_labels),
                "x_cal": _as_list(self.x_cal),
                "ctargets": _as_list(self.ctargets),
                "cprobs": _as_list(self.cprobs),
                "bins": _as_list(self.bins),
            },
        }
        primitive["checksums"] = primitive_checksums(primitive)
        return primitive

    @classmethod
    def from_primitive(cls, payload: Mapping[str, object]) -> "VennAbers":
        """Rehydrate a calibrator from a primitive payload."""
        schema_version = payload.get("schema_version")
        if schema_version == 2:
            return cls._from_primitive_v2(payload)
        raise ConfigurationError(
            "Unsupported VennAbers schema_version. Only schema_version 2 is supported in "
            "v1.0.0. Schema_version 1 (pickle) was removed. To migrate, load your state "
            "with calibrated-explanations v0.11.x and re-save with "
            "WrapCalibratedExplainer.save_state().",
            details={"schema_version": schema_version, "supported_versions": [2]},
        )

    @classmethod
    def _from_primitive_v2(cls, payload: Mapping[str, object]) -> "VennAbers":
        """Rehydrate a JSON-safe schema v2 primitive."""
        verify_primitive_checksum(payload)
        calibrator_type = payload.get("calibrator_type")
        if calibrator_type != "venn_abers":
            raise ConfigurationError(
                "Invalid calibrator_type for VennAbers v2 payload.",
                details={"calibrator_type": calibrator_type, "expected": "venn_abers"},
            )
        fields = payload.get("fields")
        if not isinstance(fields, Mapping):
            raise ConfigurationError(
                "VennAbers v2 primitive missing 'fields' mapping.",
                details={"field": "fields"},
            )
        required_fields = ("y_cal_numeric", "cprobs")
        missing_fields = [name for name in required_fields if fields.get(name) is None]
        if missing_fields:
            raise ConfigurationError(
                "VennAbers v2 primitive missing required field(s): " + ", ".join(missing_fields),
                details={"fields": missing_fields},
            )

        obj = cls.__new__(cls)
        obj.y_cal_numeric = np.asarray(fields.get("y_cal_numeric"))
        raw_label_map = fields.get("label_map") or {}
        obj.label_map = (
            {int(key): value for key, value in raw_label_map.items()}
            if isinstance(raw_label_map, Mapping)
            else {}
        )
        raw_original_labels = fields.get("original_labels")
        obj.original_labels = (
            np.asarray(raw_original_labels) if raw_original_labels is not None else None
        )
        raw_x_cal = fields.get("x_cal")
        obj.x_cal = np.asarray(raw_x_cal) if raw_x_cal is not None else None
        raw_ctargets = fields.get("ctargets")
        obj.ctargets = np.asarray(raw_ctargets) if raw_ctargets is not None else obj.y_cal_numeric
        raw_cprobs = fields.get("cprobs")
        if raw_cprobs is None:
            raise ConfigurationError(
                "VennAbers v2 primitive missing calibration probabilities.",
                details={"field": "fields.cprobs"},
            )
        obj.cprobs = np.asarray(raw_cprobs)
        raw_bins = fields.get("bins")
        obj.bins = np.asarray(raw_bins) if raw_bins is not None else None
        obj._is_multiclass = bool(
            payload.get("parameters", {}).get("is_multiclass")
            if isinstance(payload.get("parameters"), Mapping)
            else len(np.unique(obj.y_cal_numeric)) > 2
        )
        parameters = payload.get("parameters")
        obj.score_precision = (
            parameters.get("score_precision") if isinstance(parameters, Mapping) else None
        )
        obj.de = None
        obj.learner = None
        obj._predict_proba = None
        obj._fit_va()
        return obj

    def reattach_learner(self, learner: Any, *, difficulty_estimator: Any = None, **_: Any) -> None:
        """Re-attach learner callables after JSON-safe primitive restoration."""
        self.learner = learner
        self.de = difficulty_estimator
        if learner is not None:
            self._predict_proba = learner.predict_proba


class _ThresholdVennAbers(VennAbers):
    """Calibrate split-CPS probabilities of a binary threshold event.

    Scores use one high-resolution representation. Targets are event indicators
    whose meaning is fixed: 1 when the event holds, 0 when it does not.
    """

    score_precision = PROBABILISTIC_REGRESSION_SCORE_PRECISION

    @staticmethod
    def _encode_targets(y_cal: Any) -> tuple[np.ndarray, dict[Any, int] | None]:
        """Keep event indicators as they are.

        Inferring the encoding from the labels present would map an all-ones
        array to zeros and invert the event probability (#277).
        """
        return np.asarray(y_cal, dtype=int), None


def exponent_scaling_list(probs, difficulties, beta=5):
    """
    Exponentially scale a list of probabilities towards 0/1 for low difficulty, and towards 0.5 for high difficulty.

    Parameters
    ----------
        probs (list of float): List of predicted probabilities (between 0 and 1).
        difficulties (list of float): List of difficulties (0 = easy, 1 = hard).
        beta (float): Scaling factor to control the effect of difficulty (default is 5).

    Returns
    -------
        list of float: Scaled probabilities.
    """
    scaled_probs = []
    for p, difficulty in zip(probs, difficulties, strict=False):
        if p[0] < 0.5:
            scaled_p = p ** (1 + beta * (1 - difficulty))
        else:
            scaled_p = 1 - (1 - p) ** (1 + beta * (1 - difficulty))

        final_scaled_p = (1 - difficulty) * scaled_p + difficulty * 0.5
        final_scaled_p = final_scaled_p / np.sum(final_scaled_p)
        scaled_probs.append(final_scaled_p)

    return scaled_probs
