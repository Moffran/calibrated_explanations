"""Tests for the shared key-based redaction policy (ADR-034, #207)."""

from __future__ import annotations

import copy
import json

import pytest

from calibrated_explanations.utils.redaction import REDACTED, is_sensitive_key, redact

SENTINEL = "SENTINEL-redaction-7f3a"


@pytest.mark.parametrize(
    "key",
    [
        "api_token",
        "API_TOKEN",
        "Api-Key",
        "client_secret",
        "DB_PASSWORD",
        "license-key",
        "Credentials",
        "dsn",
        "db_dsn",
        "passwd",
        "pwd",
        "auth",
        "auth_header",
        "bearer",
        "cookie",
        "session-cookie",
        "db.connection_string",
        "mytoken",
        "acme.tokenizer.api_token",
        "tokenizer_secret",
    ],
)
def test_should_treat_secret_like_keys_as_sensitive_whatever_their_case(key):
    assert is_sensitive_key(key) is True


@pytest.mark.parametrize(
    "key",
    [
        "identifier",
        "plugin_identifier",
        "version",
        "plugin_api_version",
        "reason_code",
        "expected",
        "actual",
        "param",
        "mode",
        "issue_count",
        "max_tokens",
        "MAX-TOKENS",
        "tokenizer",
        "acme.tokenizer",
        "author",
        "cookiecutter",
        "pwdensity",
    ],
)
def test_should_keep_legitimate_metadata_keys(key):
    assert is_sensitive_key(key) is False


def test_should_redact_nested_mappings_and_sequences_without_mutating_the_input():
    value = {
        "identifier": "tests.plugin",
        "version": "1.2.3",
        "reason_code": "checksum_validation_failed",
        "service": {"Access-Key": SENTINEL, "region": "eu"},
        "attempts": [
            {"password": SENTINEL, "attempt": 1},
            ({"nested": [{"PRIVATE_KEY": SENTINEL}]}, "plain"),
        ],
    }
    original = copy.deepcopy(value)

    result = redact(value)

    assert value == original
    assert SENTINEL not in json.dumps(result)
    assert result == {
        "identifier": "tests.plugin",
        "version": "1.2.3",
        "reason_code": "checksum_validation_failed",
        "service": {"Access-Key": REDACTED, "region": "eu"},
        "attempts": [
            {"password": REDACTED, "attempt": 1},
            [{"nested": [{"PRIVATE_KEY": REDACTED}]}, "plain"],
        ],
    }


def test_should_redact_schema_marked_keys_at_every_depth_case_insensitively():
    value = {"endpoint": SENTINEL, "options": {"Endpoint": SENTINEL, "timeout": 3}}

    result = redact(value, sensitive_keys=("ENDPOINT",))

    assert result == {"endpoint": REDACTED, "options": {"Endpoint": REDACTED, "timeout": 3}}


def test_should_use_a_stable_marker_instead_of_a_hash():
    first = redact({"token": SENTINEL})
    second = redact({"token": "another-secret"})

    assert first == second == {"token": "<redacted>"}


def test_should_return_scalars_unchanged():
    assert redact(SENTINEL) == SENTINEL  # free text is not scanned (documented limit)
    assert redact(3) == 3
    assert redact(None) is None


def test_should_keep_tokenizer_plugin_config_but_redact_secrets():
    value = {"acme.tokenizer": {"max_tokens": 128, "token": SENTINEL, "auth": {"header": SENTINEL}}}
    assert redact(value) == {
        "acme.tokenizer": {"max_tokens": 128, "token": REDACTED, "auth": REDACTED}
    }


def test_should_redact_schema_marked_tokenizer_keys():
    assert redact({"max_tokens": SENTINEL}, sensitive_keys=("MAX-TOKENS",)) == {
        "max_tokens": REDACTED
    }
