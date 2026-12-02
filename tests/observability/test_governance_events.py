from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from calibrated_explanations.core.explain._feature_filter import (
    FeatureFilterConfig,
    compute_filtered_features_to_ignore,
    emit_feature_filter_governance_event,
)
from calibrated_explanations.governance.events import (
    emit_plugin_governance_event,
    validate_governance_event,
)
from calibrated_explanations.logging import logging_context
from calibrated_explanations.plugins import registry
from calibrated_explanations.utils.exceptions import ValidationError
from tests.support.registry_helpers import (
    clear_env_trust_cache,
    clear_explanation_plugins,
    clear_interval_plugins,
    clear_plot_plugins,
    clear_trust_warnings,
)


@pytest.fixture(autouse=True)
def _isolate_registry(monkeypatch: pytest.MonkeyPatch):
    registry.clear()
    clear_explanation_plugins()
    clear_interval_plugins()
    clear_plot_plugins()
    clear_env_trust_cache()
    clear_trust_warnings()
    monkeypatch.setattr(registry, "ensure_builtin_plugins", lambda: None, raising=False)
    monkeypatch.delenv("CE_TRUST_PLUGIN", raising=False)
    monkeypatch.delenv("CE_DENY_PLUGIN", raising=False)
    yield


def base_meta(**extra: object) -> dict[str, object]:
    meta: dict[str, object] = {
        "schema_version": 1,
        "name": "tests.meta",
        "version": "0.0-test",
        "provider": "tests",
        "capabilities": ["explain"],
        "data_modalities": ("tabular",),
        "modes": ("factual",),
        "tasks": ("classification",),
        "dependencies": (),
        "trusted": False,
    }
    meta.update(extra)
    return meta


def decision_records(caplog: pytest.LogCaptureFixture, decision: str):
    records = [record for record in caplog.records if getattr(record, "decision", None) == decision]
    assert records
    return records


def test_register_emits_schema_valid_accepted_registration_event(caplog):
    class Plugin:
        plugin_meta = base_meta(name="tests.accepted")

    with (
        logging_context(request_id="req-accepted", tenant_id="tenant-a"),
        caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"),
    ):
        registry.register_explanation_plugin(
            "tests.accepted",
            Plugin(),
            metadata=Plugin.plugin_meta,
            source="manual",
        )

    record = decision_records(caplog, "accepted_registration")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.identifier == "tests.accepted"
    assert record.actor == "_log_plugin_registration_event"
    assert record.request_id == "req-accepted"
    assert record.tenant_id == "tenant-a"


def test_entrypoint_discovery_emits_schema_valid_skipped_untrusted_event(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(name="tests.entry.untrusted")

    class EntryPoint:
        name = "tests.entry.untrusted"
        module = "tests_plugins_entry_untrusted"
        attr = "Plugin"
        dist = type("Dist", (), {"name": "tests-provider"})()

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            return [EntryPoint()] if group == "calibrated_explanations.plugins" else []

    monkeypatch.setattr(registry.importlib_metadata, "entry_points", lambda: EntryPoints())

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        loaded = registry.load_entrypoint_plugins(include_untrusted=False)

    assert loaded == ()
    record = decision_records(caplog, "skipped_untrusted")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.identifier == "tests.entry.untrusted"
    assert record.source == "entrypoint"


def test_entrypoint_discovery_emits_event_on_repeated_skipped_untrusted_decisions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(name="tests.entry.untrusted.repeat")

    class EntryPoint:
        name = "tests.entry.untrusted.repeat"
        module = "tests_plugins_entry_untrusted_repeat"
        attr = "Plugin"
        dist = type("Dist", (), {"name": "tests-provider"})()

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            return [EntryPoint()] if group == "calibrated_explanations.plugins" else []

    monkeypatch.setattr(registry.importlib_metadata, "entry_points", lambda: EntryPoints())

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        first = registry.load_entrypoint_plugins(include_untrusted=False)
        second = registry.load_entrypoint_plugins(include_untrusted=False)

    assert first == ()
    assert second == ()
    records = decision_records(caplog, "skipped_untrusted")
    assert len(records) == 2
    for record in records:
        payload = {key: getattr(record, key) for key in record.__dict__}
        validate_governance_event(payload)
        assert record.identifier == "tests.entry.untrusted.repeat"
        assert record.source == "entrypoint"


def test_entrypoint_discovery_emits_schema_valid_skipped_denied_event(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(name="tests.entry.denied")

    class EntryPoint:
        name = "tests.entry.denied.module"
        module = "tests_plugins_entry_denied"
        attr = "Plugin"
        dist = type("Dist", (), {"name": "tests-provider"})()

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            return [EntryPoint()] if group == "calibrated_explanations.plugins" else []

    monkeypatch.setattr(registry.importlib_metadata, "entry_points", lambda: EntryPoints())
    monkeypatch.setenv("CE_DENY_PLUGIN", "tests.entry.denied")

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        loaded = registry.load_entrypoint_plugins(include_untrusted=False)

    assert loaded == ()
    record = decision_records(caplog, "skipped_denied")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.identifier == "tests.entry.denied"
    assert record.reason_code == "denylist"


def test_entrypoint_discovery_emits_schema_valid_checksum_failure_event(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(
            name="tests.entry.checksum",
            checksum={"sha256": "deadbeef"},
        )

    class EntryPoint:
        name = "tests.entry.checksum"
        module = "tests_plugins_entry_checksum"
        attr = "Plugin"
        dist = type("Dist", (), {"name": "tests-provider"})()

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            return [EntryPoint()] if group == "calibrated_explanations.plugins" else []

    monkeypatch.setattr(registry.importlib_metadata, "entry_points", lambda: EntryPoints())
    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        loaded = registry.load_entrypoint_plugins(include_untrusted=True)

    assert loaded == ()
    record = decision_records(caplog, "checksum_failure")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.identifier == "tests_plugins_entry_checksum:Plugin"
    assert record.reason_code == "checksum_validation_failed"


def test_register_emits_schema_valid_denied_registration_event(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(name="tests.manual.denied")

    monkeypatch.setenv("CE_DENY_PLUGIN", "tests.manual.denied")

    with (
        caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"),
        pytest.raises(ValidationError),
    ):
        registry.register_explanation_plugin(
            "tests.manual.denied",
            Plugin(),
            metadata=Plugin.plugin_meta,
            source="register_call",
        )

    record = decision_records(caplog, "denied_registration")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.identifier == "tests.manual.denied"
    assert record.source == "register_call"


def test_governance_events_are_side_effect_only_and_payload_safe(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    class Plugin:
        plugin_meta = base_meta(name="tests.side_effect.safe")

    # Baseline behavior without active caplog capture.
    registry.register_explanation_plugin(
        "tests.side_effect.safe",
        Plugin(),
        metadata=Plugin.plugin_meta,
        source="manual",
    )
    baseline_plugins = registry.list_plugins(include_untrusted=True)
    baseline_plugin_names = tuple(
        getattr(plugin, "plugin_meta", {}).get("name") for plugin in baseline_plugins
    )
    assert "tests.side_effect.safe" in baseline_plugin_names

    # Reset and run under governance log capture.
    registry.clear()
    clear_explanation_plugins()
    clear_interval_plugins()
    clear_plot_plugins()
    clear_env_trust_cache()
    clear_trust_warnings()
    monkeypatch.setattr(registry, "ensure_builtin_plugins", lambda: None, raising=False)

    with (
        caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"),
    ):
        registry.register_explanation_plugin(
            "tests.side_effect.safe",
            Plugin(),
            metadata=Plugin.plugin_meta,
            source="manual",
        )

    captured_plugins = registry.list_plugins(include_untrusted=True)
    captured_plugin_names = tuple(
        getattr(plugin, "plugin_meta", {}).get("name") for plugin in captured_plugins
    )
    assert captured_plugin_names == baseline_plugin_names

    record = decision_records(caplog, "accepted_registration")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)


def test_should_emit_feature_filter_governance_record_with_context_when_event_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        logging_context(request_id="req-feature-filter", tenant_id="tenant-a", mode="factual"),
        caplog.at_level(logging.INFO, logger="calibrated_explanations.governance.feature_filter"),
    ):
        emit_feature_filter_governance_event(
            decision="filter_skipped",
            reason="unit-test reason",
            strict=True,
            mode="factual",
        )

    record = caplog.records[-1]
    assert record.name == "calibrated_explanations.governance.feature_filter"
    assert record.decision == "filter_skipped"
    assert record.reason == "unit-test reason"
    assert record.strict_observability is True
    assert record.mode == "factual"
    assert record.request_id == "req-feature-filter"
    assert record.tenant_id == "tenant-a"


# ---------------------------------------------------------------------------
# ADR-006 gap 2 — accepted_registration events for interval and plot plugins
# ---------------------------------------------------------------------------


def interval_meta(name: str) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "0.0-test",
        "provider": "tests",
        "capabilities": ["interval:classification"],
        "modes": ("classification",),
        "data_modalities": ("tabular",),
        "dependencies": (),
        "trusted": True,
        "trust": {"trusted": True},
        "fast_compatible": False,
        "requires_bins": False,
        "confidence_source": "test",
    }


def plot_builder_meta(name: str) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "0.0-test",
        "provider": "tests",
        "capabilities": ["plot:factual"],
        "data_modalities": ("tabular",),
        "dependencies": (),
        "trusted": True,
        "trust": {"trusted": True},
        "style": "test_style",
        "legacy_compatible": False,
        "output_formats": ("matplotlib",),
    }


def plot_renderer_meta(name: str) -> dict:
    return {
        "schema_version": 1,
        "name": name,
        "version": "0.0-test",
        "provider": "tests",
        "capabilities": ["render:matplotlib"],
        "data_modalities": ("tabular",),
        "dependencies": (),
        "trusted": True,
        "trust": {"trusted": True},
        "output_formats": ("png",),
        "supports_interactive": False,
    }


def test_register_interval_plugin_emits_accepted_registration_governance_event(caplog):
    """register_interval_plugin must emit accepted_registration governance event (ADR-006 gap 2)."""
    name = "tests.gov.interval.accepted"

    class FakePlugin:
        plugin_meta = interval_meta(name)

        def create(self, context, *, fast=False):
            return None

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        registry.register_interval_plugin(name, FakePlugin(), metadata=FakePlugin.plugin_meta)

    matches = decision_records(caplog, "accepted_registration")
    assert matches[-1].identifier == name
    payload = {key: getattr(matches[-1], key) for key in matches[-1].__dict__}
    validate_governance_event(payload)


def test_register_plot_builder_emits_accepted_registration_governance_event(caplog):
    """register_plot_builder must emit accepted_registration governance event (ADR-006 gap 2)."""
    name = "tests.gov.plot_builder.accepted"

    class FakeBuilder:
        plugin_meta = plot_builder_meta(name)

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        registry.register_plot_builder(name, FakeBuilder(), metadata=FakeBuilder.plugin_meta)

    matches = decision_records(caplog, "accepted_registration")
    assert matches[-1].identifier == name
    payload = {key: getattr(matches[-1], key) for key in matches[-1].__dict__}
    validate_governance_event(payload)


def test_register_plot_renderer_emits_accepted_registration_governance_event(caplog):
    """register_plot_renderer must emit accepted_registration governance event (ADR-006 gap 2)."""
    name = "tests.gov.plot_renderer.accepted"

    class FakeRenderer:
        plugin_meta = plot_renderer_meta(name)

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        registry.register_plot_renderer(name, FakeRenderer(), metadata=FakeRenderer.plugin_meta)

    matches = decision_records(caplog, "accepted_registration")
    assert matches[-1].identifier == name
    payload = {key: getattr(matches[-1], key) for key in matches[-1].__dict__}
    validate_governance_event(payload)


def test_all_three_plugin_types_emit_distinct_accepted_registration_events(caplog):
    """All four typed registration functions must each emit an accepted_registration event."""

    class FakeInterval:
        plugin_meta = interval_meta("tests.gov.all.interval")

        def create(self, context, *, fast=False):
            return None

    class FakeBuilder:
        plugin_meta = plot_builder_meta("tests.gov.all.builder")

    class FakeRenderer:
        plugin_meta = plot_renderer_meta("tests.gov.all.renderer")

    class FakeExplanation:
        plugin_meta = base_meta(name="tests.gov.all.explanation")

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        registry.register_explanation_plugin(
            "tests.gov.all.explanation",
            FakeExplanation(),
            metadata=FakeExplanation.plugin_meta,
        )
        registry.register_interval_plugin(
            "tests.gov.all.interval",
            FakeInterval(),
            metadata=FakeInterval.plugin_meta,
        )
        registry.register_plot_builder(
            "tests.gov.all.builder",
            FakeBuilder(),
            metadata=FakeBuilder.plugin_meta,
        )
        registry.register_plot_renderer(
            "tests.gov.all.renderer",
            FakeRenderer(),
            metadata=FakeRenderer.plugin_meta,
        )

    accepted = [
        r for r in caplog.records if getattr(r, "decision", None) == "accepted_registration"
    ]
    accepted_ids = {getattr(r, "identifier", None) for r in accepted}
    assert "tests.gov.all.explanation" in accepted_ids
    assert "tests.gov.all.interval" in accepted_ids
    assert "tests.gov.all.builder" in accepted_ids
    assert "tests.gov.all.renderer" in accepted_ids


def test_should_emit_operational_and_governance_feature_filter_records_when_strict_path_triggers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class ExplanationStub:
        def __init__(self, feature_weights: object) -> None:
            self.feature_weights = feature_weights

    class CollectionStub:
        def __init__(self, explanations: list[object]) -> None:
            self.explanations = explanations

    collection = CollectionStub([ExplanationStub({"predict": None})])
    config = FeatureFilterConfig(enabled=True, per_instance_top_k=2, strict_observability=True)

    with (
        logging_context(request_id="req-strict", tenant_id="tenant-b"),
        caplog.at_level(logging.DEBUG),
    ):
        result = compute_filtered_features_to_ignore(
            collection,
            num_features=None,
            base_ignore=np.asarray([0], dtype=int),
            config=config,
        )

    assert result.global_ignore.tolist() == [0]

    operational_records = [
        record
        for record in caplog.records
        if record.name == "calibrated_explanations.core.explain.feature_filter"
    ]
    assert operational_records
    operational_record = operational_records[-1]
    assert operational_record.levelno == logging.WARNING
    assert operational_record.inferred == 0
    assert operational_record.provided == 0
    assert "unable to infer feature count" in operational_record.getMessage()

    governance_records = [
        record
        for record in caplog.records
        if record.name == "calibrated_explanations.governance.feature_filter"
    ]
    assert governance_records
    governance_record = governance_records[-1]
    assert governance_record.levelno == logging.WARNING
    assert governance_record.decision == "feature_filter_missing_feature_count"
    assert governance_record.strict_observability is True
    assert governance_record.request_id == "req-strict"
    assert governance_record.tenant_id == "tenant-b"
    assert governance_record.num_instances == 1

    # Ensure event payload is audit-focused and does not include sensitive/raw data blobs.
    payload = {key: getattr(governance_record, key) for key in governance_record.__dict__}
    forbidden_keys = {"features", "labels", "prediction", "plugin_meta", "raw_input", "X", "y"}
    assert forbidden_keys.isdisjoint(payload.keys())


# ---------------------------------------------------------------------------
# #207 - sensitive values stay out of governance payloads and log records
# ---------------------------------------------------------------------------

SENTINEL = "SENTINEL-governance-5c1e"


def _record_extras(record: logging.LogRecord) -> dict:
    standard = set(logging.makeLogRecord({}).__dict__)
    return {key: value for key, value in record.__dict__.items() if key not in standard}


def _assert_sentinel_absent(payload: object, record: logging.LogRecord) -> None:
    """Check the returned payload, the record extras and both serialized forms."""
    assert SENTINEL not in json.dumps(payload, default=str)
    assert SENTINEL not in json.dumps(_record_extras(record), default=str)
    assert SENTINEL not in logging.Formatter("%(message)s %(reason)s").format(record)


def test_should_redact_nested_secret_details_in_returned_and_logged_plugin_events(
    caplog: pytest.LogCaptureFixture,
):
    details = {
        "param": "identifier",
        "auth": {"API_TOKEN": SENTINEL, "region": "eu"},
        "attempts": [{"password": SENTINEL, "attempt": 1}],
    }
    original = json.loads(json.dumps(details))

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        payload = emit_plugin_governance_event(
            decision="denied_registration",
            identifier="tests.redaction",
            provider="tests",
            source="manual",
            trusted=False,
            actor="test",
            reason_code="denylist",
            reason="Plugin identifier is denied via CE_DENY_PLUGIN",
            details=details,
        )

    record = decision_records(caplog, "denied_registration")[-1]
    validate_governance_event(payload)
    _assert_sentinel_absent(payload, record)
    assert details == original  # the caller mapping is not modified
    assert payload["details"] == {
        "param": "identifier",
        "auth": {"API_TOKEN": "<redacted>", "region": "eu"},
        "attempts": [{"password": "<redacted>", "attempt": 1}],
    }
    assert record.details == payload["details"]
    # Safe metadata is untouched.
    assert (payload["identifier"], payload["reason_code"], payload["provider"]) == (
        "tests.redaction",
        "denylist",
        "tests",
    )


WRONG_SHA256 = "ab" * 32


def test_should_keep_checksum_digests_but_not_the_exception_message_in_failure_events(
    caplog: pytest.LogCaptureFixture,
):
    class Plugin:
        plugin_meta = base_meta(name="tests.checksum.mismatch", checksum={"sha256": WRONG_SHA256})

    with (
        caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"),
        pytest.raises(ValidationError, match="Checksum mismatch"),
    ):
        registry.register_explanation_plugin(
            "tests.checksum.mismatch", Plugin(), metadata=Plugin.plugin_meta, source="manual"
        )

    record = decision_records(caplog, "checksum_failure")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    assert record.reason == "Plugin checksum validation failed"
    assert record.reason_code == "checksum_validation_failed"
    assert record.details["error_type"] == "ValidationError"
    assert record.details["expected"] == WRONG_SHA256
    assert len(record.details["actual"]) == 64  # the computed SHA-256, kept for diagnosis


def test_should_not_copy_a_non_digest_checksum_into_failure_events(
    caplog: pytest.LogCaptureFixture,
):
    class Plugin:
        plugin_meta = base_meta(name="tests.checksum.secret", checksum={"sha256": SENTINEL})

    with (
        caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"),
        pytest.raises(ValidationError, match="Checksum mismatch"),
    ):
        registry.register_explanation_plugin(
            "tests.checksum.secret", Plugin(), metadata=Plugin.plugin_meta, source="manual"
        )

    record = decision_records(caplog, "checksum_failure")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    # The registry lowercases the declared checksum before comparing it.
    assert SENTINEL.lower() not in json.dumps(_record_extras(record), default=str).lower()
    assert record.details["expected"] == "<redacted>"
    assert len(record.details["actual"]) == 64


@pytest.mark.parametrize("path", ["register", "entrypoint"])
def test_should_not_copy_exception_text_into_checksum_failure_events(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, path: str
):
    def leaky_verify(_plugin, _meta):
        raise ValidationError(
            f"checksum file at /home/{SENTINEL}/plugin.py unreadable",
            details={"param": "checksum", "path": f"/home/{SENTINEL}"},
        )

    monkeypatch.setattr(registry, "_verify_plugin_checksum", leaky_verify)

    class Plugin:
        plugin_meta = base_meta(name="tests.checksum.leak")

    class EntryPoint:
        name = "tests.checksum.leak"
        module = "tests_plugins_checksum_leak"
        attr = "Plugin"
        dist = type("Dist", (), {"name": "tests-provider"})()

        def load(self):
            return Plugin()

    class EntryPoints:
        def select(self, *, group):
            return [EntryPoint()] if group == "calibrated_explanations.plugins" else []

    with caplog.at_level("INFO", logger="calibrated_explanations.governance.plugins"):
        if path == "register":
            with pytest.raises(ValidationError):
                registry.register_explanation_plugin(
                    "tests.checksum.leak", Plugin(), metadata=Plugin.plugin_meta, source="manual"
                )
        else:
            monkeypatch.setattr(registry.importlib_metadata, "entry_points", lambda: EntryPoints())
            with pytest.warns(UserWarning):
                registry.load_entrypoint_plugins(include_untrusted=True)

    record = decision_records(caplog, "checksum_failure")[-1]
    payload = {key: getattr(record, key) for key in record.__dict__}
    validate_governance_event(payload)
    _assert_sentinel_absent(_record_extras(record), record)
    assert record.details == {"error_type": "ValidationError", "param": "checksum"}


def test_should_not_copy_exception_text_into_feature_filter_governance_events(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier

    from calibrated_explanations import WrapCalibratedExplainer
    from calibrated_explanations.api.config import ExplainerBuilder
    from calibrated_explanations.plugins import builtins
    from calibrated_explanations.utils.exceptions import ConfigurationError

    x, y = make_classification(n_samples=200, n_features=6, random_state=0)
    learner = RandomForestClassifier(n_estimators=5, random_state=0).fit(x[:100], y[:100])
    config = (
        ExplainerBuilder(learner)
        .perf_parallel(False)
        .perf_feature_filter(True, per_instance_top_k=3)
        .build_config()
    )
    wrapper = WrapCalibratedExplainer.from_config(config)
    wrapper.calibrate(x[100:180], y[100:180])

    def leaky_filter(*_args, **_kwargs):
        raise ConfigurationError(f"filter failed for secret {SENTINEL}")

    monkeypatch.setattr(builtins, "compute_filtered_features_to_ignore", leaky_filter)
    with caplog.at_level(logging.DEBUG, logger="calibrated_explanations.governance.feature_filter"):
        explanations = wrapper.explain_factual(x[180:182])

    assert len(explanations) == 2  # the filter falls back; explanation still works
    records = [r for r in caplog.records if getattr(r, "decision", None) == "filter_skipped"]
    assert records
    record = records[-1]
    _assert_sentinel_absent(_record_extras(record), record)
    assert record.reason == "FAST-based feature filter disabled"
    assert record.error_type == "ConfigurationError"
