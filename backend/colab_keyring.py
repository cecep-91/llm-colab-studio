"""Encrypted file-backed keyring backend for Google Colab OAuth2 credentials.

Stores credentials in a mode-0600 Fernet-encrypted JSON file under
``$XDG_DATA_HOME/python_keyring/encrypted_keyring.bin`` (or
``~/.local/share/python_keyring/encrypted_keyring.bin``).

The symmetric encryption key is derived via HKDF-SHA256 from
``KEYRING_ENCRYPTION_KEY`` when set, or domain-separated from ``AUTH_SECRET``
as fallback. When a legacy ``PlaintextKeyring`` file (``keyring_pass.cfg``)
contains a requested credential, it is transparently read, migrated into the
encrypted store, and removed from the plaintext file.
"""

from __future__ import annotations

import base64
import configparser
import contextlib
import fcntl
import json
import logging
import os
from pathlib import Path
import secrets
import threading
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError

logger = logging.getLogger("colab_dashboard.keyring")

_HKDF_SALT = b"llm-colab-studio:encrypted-keyring:v1"
_HKDF_INFO_DEDICATED = b"colab-oauth-keyring-fernet:KEYRING_ENCRYPTION_KEY:v1"
_HKDF_INFO_AUTH_FALLBACK = b"colab-oauth-keyring-fernet:AUTH_SECRET:v1"

_THREAD_LOCK = threading.RLock()


def _keyring_dir() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "python_keyring"


def _derive_fernet_key() -> bytes:
    """Derive a URL-safe base64 32-byte Fernet key via HKDF-SHA256."""
    dedicated = os.environ.get("KEYRING_ENCRYPTION_KEY", "").strip()
    if dedicated:
        ikm = dedicated.encode("utf-8")
        info = _HKDF_INFO_DEDICATED
    else:
        auth_secret = os.environ.get("AUTH_SECRET", "").strip()
        if not auth_secret:
            raise RuntimeError(
                "EncryptedFileKeyring requires KEYRING_ENCRYPTION_KEY or AUTH_SECRET to be set."
            )
        ikm = auth_secret.encode("utf-8")
        info = _HKDF_INFO_AUTH_FALLBACK

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_HKDF_SALT,
        info=info,
    )
    return base64.urlsafe_b64encode(hkdf.derive(ikm))


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _atomic_write_0600(target: Path, data: bytes) -> None:
    _ensure_private_dir(target.parent)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


@contextlib.contextmanager
def _store_file_lock(store_path: Path):
    """Serialize multi-thread and multi-process access to the encrypted keyring file."""
    with _THREAD_LOCK:
        _ensure_private_dir(store_path.parent)
        lock_path = store_path.parent / ".encrypted_keyring.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            with contextlib.suppress(OSError):
                os.chmod(lock_path, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class EncryptedFileKeyring(KeyringBackend):
    """Fernet-encrypted JSON file keyring with one-time migration from PlaintextKeyring."""

    priority = 1.5

    @property
    def file_path(self) -> str:
        return str(_keyring_dir() / "encrypted_keyring.bin")

    @property
    def _legacy_plaintext_path(self) -> Path:
        return _keyring_dir() / "keyring_pass.cfg"

    def _fernet(self) -> Fernet:
        return Fernet(_derive_fernet_key())

    def _read_store_locked(self, store_path: Path) -> dict[str, dict[str, str]]:
        if not store_path.is_file():
            return {}
        try:
            raw = store_path.read_bytes()
        except OSError as exc:
            logger.warning("Unable to read encrypted keyring file: %s", exc)
            return {}
        if not raw.strip():
            return {}
        try:
            decrypted = self._fernet().decrypt(raw)
            parsed = json.loads(decrypted.decode("utf-8"))
        except InvalidToken:
            logger.warning(
                "Encrypted keyring could not be decrypted with current key; ignoring unreadable store."
            )
            return {}
        except (ValueError, UnicodeDecodeError) as exc:
            logger.warning("Encrypted keyring payload is corrupt (%s); ignoring.", exc)
            return {}
        if not isinstance(parsed, dict):
            return {}
        cleaned: dict[str, dict[str, str]] = {}
        for svc, entries in parsed.items():
            if isinstance(svc, str) and isinstance(entries, dict):
                cleaned[svc] = {
                    str(u): str(p)
                    for u, p in entries.items()
                    if isinstance(u, str) and isinstance(p, str)
                }
        return cleaned

    def _write_store_locked(self, store_path: Path, data: dict[str, dict[str, str]]) -> None:
        raw_json = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
        encrypted = self._fernet().encrypt(raw_json)
        _atomic_write_0600(store_path, encrypted)

    def _read_legacy_plaintext(self, service: str, username: str) -> str | None:
        legacy_path = self._legacy_plaintext_path
        if not legacy_path.is_file():
            return None
        try:
            from keyrings.alt.file import PlaintextKeyring

            legacy = PlaintextKeyring()
            legacy.file_path = str(legacy_path)
            val = legacy.get_password(service, username)
            if val is not None:
                return str(val)
        except Exception:
            pass

        # Direct INI fallback in case keyrings.alt escaping or backend lookup differs
        try:
            parser = configparser.RawConfigParser()
            parser.read(str(legacy_path), encoding="utf-8")
            if parser.has_section(service) and parser.has_option(service, username):
                return parser.get(service, username)
        except Exception:
            pass
        return None

    def _remove_legacy_plaintext(self, service: str, username: str) -> bool:
        legacy_path = self._legacy_plaintext_path
        if not legacy_path.is_file():
            return False
        removed = False
        try:
            from keyrings.alt.file import PlaintextKeyring

            legacy = PlaintextKeyring()
            legacy.file_path = str(legacy_path)
            try:
                legacy.delete_password(service, username)
                removed = True
            except PasswordDeleteError:
                pass
        except Exception:
            pass

        # Clean up empty legacy plaintext file so no stale INI remains on disk
        try:
            parser = configparser.RawConfigParser()
            parser.read(str(legacy_path), encoding="utf-8")
            if parser.has_section(service) and parser.has_option(service, username):
                parser.remove_option(service, username)
                removed = True
                if not parser.options(service):
                    parser.remove_section(service)
                if parser.sections():
                    buf_lines: list[str] = []
                    for sec in parser.sections():
                        buf_lines.append(f"[{sec}]\n")
                        for opt, val in parser.items(sec):
                            buf_lines.append(f"{opt} = {val}\n")
                    _atomic_write_0600(legacy_path, "".join(buf_lines).encode("utf-8"))
                else:
                    legacy_path.unlink(missing_ok=True)
            elif not parser.sections():
                legacy_path.unlink(missing_ok=True)
        except Exception:
            pass
        return removed

    def get_password(self, service: str, username: str) -> str | None:
        store_path = Path(self.file_path)
        with _store_file_lock(store_path):
            data = self._read_store_locked(store_path)
            existing = data.get(service, {}).get(username)
            if existing is not None:
                return existing

            legacy_val = self._read_legacy_plaintext(service, username)
            if legacy_val is None:
                return None

            # One-time migration from legacy PlaintextKeyring into encrypted store
            data.setdefault(service, {})[username] = legacy_val
            try:
                self._write_store_locked(store_path, data)
                self._remove_legacy_plaintext(service, username)
                logger.info(
                    "Migrated keyring credential for service '%s' from legacy PlaintextKeyring to EncryptedFileKeyring.",
                    service,
                )
            except Exception as exc:
                logger.warning("Failed to migrate legacy keyring credential: %s", exc)
            return legacy_val

    def set_password(self, service: str, username: str, password: str) -> None:
        store_path = Path(self.file_path)
        with _store_file_lock(store_path):
            data = self._read_store_locked(store_path)
            data.setdefault(service, {})[username] = str(password)
            self._write_store_locked(store_path, data)
            self._remove_legacy_plaintext(service, username)

    def delete_password(self, service: str, username: str) -> None:
        store_path = Path(self.file_path)
        with _store_file_lock(store_path):
            data = self._read_store_locked(store_path)
            removed_enc = False
            svc_entries: dict[str, Any] | None = data.get(service)
            if svc_entries is not None and username in svc_entries:
                del svc_entries[username]
                if not svc_entries:
                    del data[service]
                self._write_store_locked(store_path, data)
                removed_enc = True

            removed_legacy = self._remove_legacy_plaintext(service, username)
            if not removed_enc and not removed_legacy:
                raise PasswordDeleteError("Password not found")
