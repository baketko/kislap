"""Seal a GitHub Actions secret with libsodium, through ctypes.

GitHub accepts a secret value only as a libsodium **sealed box**
(``crypto_box_seal``): an ephemeral X25519 keypair against the repository's
public key, then XSalsa20-Poly1305. The value never travels in plaintext.

The official client for this is PyNaCl, which needs a compiled libsodium and
has no wheel for every platform this project runs on (this phone is arm64
Python 3.14; ``pynacl`` has no distribution there at all). libsodium itself is
a 150 kB package, so the box is made here by calling it directly instead of
adding a dependency that cannot be installed.

Everything is total in the failure direction: a missing library, a short key
or a failed seal raise, and no caller can accidentally send an unsealed value.
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.util
import os

#: libsodium's constants; asserted against the library rather than assumed.
BOX_PUBLICKEYBYTES = 32
BOX_SEALBYTES = 48


class SealError(Exception):
    pass


_lib = None
_loaded = False


def _candidate_paths():
    prefix = os.environ.get("PREFIX") or "/data/data/com.termux/files/usr"
    yield os.path.join(prefix, "lib", "libsodium.so")
    yield "libsodium.so.23"
    yield "libsodium.so"
    found = ctypes.util.find_library("sodium")
    if found:
        yield found


def libsodium():
    """The loaded library, or ``None`` when it is not installed."""
    global _lib, _loaded
    if _loaded:
        return _lib
    _loaded = True
    for candidate in _candidate_paths():
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        lib.sodium_init.restype = ctypes.c_int
        if lib.sodium_init() < 0:
            continue
        lib.crypto_box_seal.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulonglong, ctypes.c_char_p
        ]
        lib.crypto_box_seal.restype = ctypes.c_int
        if lib.crypto_box_sealbytes() != BOX_SEALBYTES:
            raise SealError(
                f"libsodium seal size is {lib.crypto_box_sealbytes()}, "
                f"expected {BOX_SEALBYTES}"
            )
        _lib = lib
        return _lib
    return None


def available() -> bool:
    return libsodium() is not None


def seal(public_key_b64: str, value: str) -> str:
    """Seal ``value`` for GitHub's ``public_key``; return base64 ciphertext.

    ``public_key_b64`` is what ``GET /actions/secrets/public-key`` returns.
    The result is exactly what the ``encrypted_value`` field wants — base64 of
    the sealed box, which is 48 bytes longer than the plaintext.
    """
    lib = libsodium()
    if lib is None:
        raise SealError(
            "libsodium is not installed; `pkg install libsodium` on Termux, or "
            "set the secret in the GitHub UI"
        )
    try:
        public_key = base64.b64decode(public_key_b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise SealError(f"public key is not base64: {exc}") from exc
    if len(public_key) != BOX_PUBLICKEYBYTES:
        raise SealError(
            f"public key is {len(public_key)} bytes, expected {BOX_PUBLICKEYBYTES}"
        )
    message = value.encode("utf-8")
    sealed = ctypes.create_string_buffer(len(message) + BOX_SEALBYTES)
    rc = lib.crypto_box_seal(sealed, message, len(message), public_key)
    if rc != 0:
        raise SealError(f"crypto_box_seal failed with code {rc}")
    return base64.b64encode(sealed.raw).decode("ascii")


def _open_for_tests(lib, sealed_b64: str, public_key_b64: str,
                    secret_key_b64: str) -> bytes:
    """Only for the round-trip test: proves the sealed box opens."""
    sealed = base64.b64decode(sealed_b64)
    public_key = base64.b64decode(public_key_b64)
    secret_key = base64.b64decode(secret_key_b64)
    out = ctypes.create_string_buffer(len(sealed) - BOX_SEALBYTES)
    rc = lib.crypto_box_seal_open(out, sealed, len(sealed), public_key, secret_key)
    if rc != 0:
        raise SealError(f"crypto_box_seal_open failed with code {rc}")
    return out.raw


def keypair_for_tests():
    """A throwaway X25519 keypair, base64, sealed/open round-trip only."""
    lib = libsodium()
    if lib is None:
        raise SealError("libsodium is not installed")
    pk = ctypes.create_string_buffer(BOX_PUBLICKEYBYTES)
    sk = ctypes.create_string_buffer(BOX_PUBLICKEYBYTES)
    if lib.crypto_box_keypair(pk, sk) != 0:
        raise SealError("crypto_box_keypair failed")
    return (base64.b64encode(pk.raw).decode("ascii"),
            base64.b64encode(sk.raw).decode("ascii"))


def decrypt_for_tests(sealed_b64: str, public_key_b64: str,
                      secret_key_b64: str) -> bytes:
    lib = libsodium()
    if lib is None:
        raise SealError("libsodium is not installed")
    return _open_for_tests(lib, sealed_b64, public_key_b64, secret_key_b64)
