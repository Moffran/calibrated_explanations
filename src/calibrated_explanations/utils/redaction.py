"""Key-based redaction of sensitive values in diagnostics and governance events.

One internal policy (ADR-034, ADR-028, STD-005) shared by the effective-config
export and the plugin governance events. A value is replaced by
:data:`REDACTED` when its *key* looks secret-like (case-insensitive) or is
explicitly marked sensitive, for example by a plugin config schema. Nested
mappings and sequences are processed recursively and the input is never
modified.

Scope and limits: the policy only inspects keys. It does not scan free text,
exception messages or values for secrets or personal data, so callers must not
place such text in governed payloads; governed events carry controlled reason
codes instead. Secrets are never hashed, because a hash of a low-entropy secret
can be reversed by guessing.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

REDACTED = "<redacted>"

_SECRET_KEY_FRAGMENTS = (
    "secret",
    "password",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "license_key",
    "access_key",
)


# Short names match whole key parts, so e.g. auth does not match author.
_SECRET_KEY_PARTS = ("dsn", "passwd", "pwd", "auth", "bearer", "cookie", "connection_string")
_TOKEN_METADATA_KEYS = ("max_tokens", "tokenizer")


def is_sensitive_key(key: Any, sensitive_keys: Iterable[str] = ()) -> bool:
    """Return whether the value stored under ``key`` must be redacted.

    Parameters
    ----------
    key : Any
        Mapping key; compared as text, case-insensitively, with ``-`` read as ``_``.
    sensitive_keys : iterable of str, optional
        Keys explicitly marked sensitive, for example by a plugin config schema.
    """
    normalized = str(key).lower().replace("-", "_")
    if normalized in {str(item).lower().replace("-", "_") for item in sensitive_keys}:
        return True
    if any(fragment in normalized for fragment in _SECRET_KEY_FRAGMENTS):
        return True
    if any("token" in part and part not in _TOKEN_METADATA_KEYS for part in normalized.split(".")):
        return True
    parts = "_" + normalized.replace(".", "_") + "_"
    return any(f"_{part}_" in parts for part in _SECRET_KEY_PARTS)


def redact(value: Any, *, sensitive_keys: Iterable[str] = ()) -> Any:
    """Return a redacted copy of ``value``; ``value`` itself is not modified.

    Mappings become ``dict`` with ``str`` keys, lists and tuples become ``list``,
    and every value under a sensitive key (:func:`is_sensitive_key`), at any
    depth, becomes :data:`REDACTED`. Other values are returned unchanged.

    Parameters
    ----------
    value : Any
        Mapping, sequence or scalar to redact.
    sensitive_keys : iterable of str, optional
        Additional keys to redact at every depth (schema-marked values).
    """
    marked = tuple(sensitive_keys)
    if isinstance(value, Mapping):
        return {
            str(key): REDACTED
            if is_sensitive_key(key, marked)
            else redact(item, sensitive_keys=marked)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, sensitive_keys=marked) for item in value]
    return value


__all__ = ["REDACTED", "is_sensitive_key", "redact"]
