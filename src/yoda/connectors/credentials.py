"""Credential storage: OS keyring, with a 0600 JSON fallback when no keyring backend exists."""

from __future__ import annotations

import json
import os
import warnings

from yoda.config import yoda_home

SERVICE = "yoda"


def _fallback_path():
    return yoda_home() / "credentials.json"


def _keyring():
    try:
        import keyring
        from keyring.backends import fail

        kr = keyring.get_keyring()
        if isinstance(kr, fail.Keyring) or "fail" in type(kr).__module__ or "null" in type(kr).__module__.lower():
            return None
        return keyring
    except Exception:
        return None


def _load_fallback() -> dict:
    p = _fallback_path()
    if p.exists():
        return json.loads(p.read_text())
    return {}


def _save_fallback(data: dict) -> None:
    p = _fallback_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    os.chmod(p, 0o600)


def set_secret(source_name: str, secret: str) -> str:
    kr = None if os.environ.get("YODA_NO_KEYRING") == "1" else _keyring()
    if kr is not None:
        try:
            kr.set_password(SERVICE, source_name, secret)
            return "keyring"
        except Exception:
            pass
    warnings.warn("no OS keyring available; storing credential in ~/.yoda/credentials.json (mode 0600)")
    data = _load_fallback()
    data[source_name] = secret
    _save_fallback(data)
    return "file"


def get_secret(source_name: str) -> str | None:
    kr = None if os.environ.get("YODA_NO_KEYRING") == "1" else _keyring()
    if kr is not None:
        try:
            val = kr.get_password(SERVICE, source_name)
            if val is not None:
                return val
        except Exception:
            pass
    return _load_fallback().get(source_name)


def delete_secret(source_name: str) -> None:
    kr = _keyring()
    if kr is not None:
        try:
            kr.delete_password(SERVICE, source_name)
        except Exception:
            pass
    data = _load_fallback()
    if data.pop(source_name, None) is not None:
        _save_fallback(data)
