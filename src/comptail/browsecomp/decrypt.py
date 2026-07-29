"""The canary-derived XOR decryption of the published BrowseComp ciphertext, kept stdlib-only."""

from __future__ import annotations

import base64
import hashlib


def derive_key(password: str, length: int) -> bytes:
    """Repeat and truncate the sha256 of `password` to exactly `length` bytes."""
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    """Recover one base64 XOR-encrypted field using that row's canary as the password."""
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key, strict=True)).decode()
