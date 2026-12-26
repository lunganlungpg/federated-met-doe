"""Sums that reveal nothing but the sum.

Each pair of partners shares a secret key. For every round both derive the same long random
mask from it; one adds the mask to its message and the other subtracts it. A single message
is then uniformly random for anyone who lacks the keys, but in the sum the masks cancel.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Mapping, Sequence

import numpy as np

SCALE = 2.0**32  # fixed point: numbers up to 2e9 with an accuracy of 1e-10


def pairwise_keys(names: Sequence[str]) -> dict[str, dict[str, bytes]]:
    """Fresh keys for all pairs. In real use each pair agrees on its key without the server."""
    keys: dict[str, dict[str, bytes]] = {a: {} for a in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            keys[a][b] = keys[b][a] = secrets.token_bytes(32)
    return keys


def _stream(key: bytes, round_: str, size: int) -> np.ndarray:
    data = hashlib.shake_256(key + round_.encode()).digest(8 * size)
    return np.frombuffer(data, np.uint64)


def mask(me: str, values: np.ndarray, keys: Mapping[str, bytes], round_: str) -> np.ndarray:
    """The message of one partner: fixed-point values plus masks, modulo 2^64."""
    x = np.asarray(values, float).ravel()
    if not np.isfinite(x).all():
        raise ValueError("a missing or infinite value cannot be masked")
    if np.abs(x).max(initial=0) * SCALE * (len(keys) + 1) >= 2.0**63:
        raise ValueError("a value is too large for the fixed-point format")
    out = np.round(x * SCALE).astype(np.int64).astype(np.uint64)
    for other, key in keys.items():
        s = _stream(key, round_, out.size)
        out = out + s if me < other else out - s
    return out


def unmask_sum(messages: Sequence[np.ndarray]) -> np.ndarray:
    """What the server learns: the sum of all messages. All partners must have answered."""
    total = np.zeros_like(messages[0])
    for m in messages:
        total = total + m
    return total.astype(np.int64) / SCALE
