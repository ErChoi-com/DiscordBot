"""DeepSeekHashV1 proof-of-work for chat.deepseek.com.

Every chat completion must carry an `x-ds-pow-response` header: the answer to
a challenge fetched from /api/v0/chat/create_pow_challenge. The browser solves
it in a WASM module; this is the same search in numpy.

DeepSeekHashV1 is SHA3-256 with the first of Keccak-f[1600]'s 24 rounds
skipped. The answer is the nonce in [0, difficulty) for which
hash(f"{salt}_{expire_at}_{nonce}") equals the challenge hex. The input is
always shorter than one 136-byte SHA3-256 block, so every candidate is a
single absorb + permutation, and a batch of candidates is one permutation
over a (25, N) lane array.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import numpy as np

RATE_BYTES = 136  # SHA3-256: 1600-bit state, 512-bit capacity

ROUND_CONSTANTS = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
# Rotation offset of lane x + 5*y.
_ROTATIONS = (
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
)
# Rho+pi move lane (x, y) to (y, 2x + 3y).
_PI_TARGET = tuple(y + 5 * ((2 * x + 3 * y) % 5) for y in range(5) for x in range(5))

#: Rounds DeepSeekHashV1 applies; standard SHA3 applies range(24).
DEEPSEEK_ROUNDS = range(1, 24)

#: Names the challenge has carried for this hash. The header echoes whichever
#: the server sent, since the signature covers it.
SUPPORTED_ALGORITHMS = frozenset({"DeepSeekHashV1", "sha3"})

#: Candidates hashed per numpy pass. 20k keeps the working set ~40 MB.
BATCH = 20_000


def _rotl(lanes: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return lanes
    return (lanes << np.uint64(shift)) | (lanes >> np.uint64(64 - shift))


def keccak_f(state: np.ndarray, rounds: range) -> np.ndarray:
    """Keccak-f[1600] over a (25, N) uint64 array, lane index x + 5*y."""
    a = state
    b = np.empty_like(a)
    for rnd in rounds:
        c = a[0:5] ^ a[5:10] ^ a[10:15] ^ a[15:20] ^ a[20:25]
        d = np.roll(c, 1, axis=0) ^ _rotl(np.roll(c, -1, axis=0), 1)
        a = a ^ np.tile(d, (5, 1))
        for src in range(25):
            b[_PI_TARGET[src]] = _rotl(a[src], _ROTATIONS[src])
        rows = b.reshape(5, 5, -1)
        a = (rows ^ (~np.roll(rows, -1, axis=1) & np.roll(rows, -2, axis=1))).reshape(25, -1)
        a[0] ^= np.uint64(ROUND_CONSTANTS[rnd])
    return a


def sha3_256_variant(messages: list[bytes], rounds: range = DEEPSEEK_ROUNDS) -> list[bytes]:
    """Single-block SHA3-256 digests of `messages` under the given rounds.

    With rounds=range(24) this is exactly hashlib.sha3_256, which is how the
    tests prove the permutation; DEEPSEEK_ROUNDS gives DeepSeekHashV1.
    """
    return [bytes(row) for row in _digest_rows(messages, rounds)]


def _digest_rows(messages: list[bytes], rounds: range) -> np.ndarray:
    blocks = np.zeros((len(messages), RATE_BYTES), dtype=np.uint8)
    for i, message in enumerate(messages):
        if len(message) >= RATE_BYTES:
            raise ValueError("message does not fit one SHA3-256 block")
        blocks[i, : len(message)] = np.frombuffer(message, dtype=np.uint8)
        blocks[i, len(message)] ^= 0x06
    blocks[:, RATE_BYTES - 1] ^= 0x80
    state = np.zeros((25, len(messages)), dtype=np.uint64)
    state[:17] = blocks.view("<u8").T
    state = keccak_f(state, rounds)
    return np.ascontiguousarray(state[:4].T).astype("<u8").view(np.uint8).reshape(len(messages), 32)


def solve(challenge: str, salt: str, expire_at: int, difficulty: int) -> int | None:
    """The nonce whose DeepSeekHashV1 digest equals `challenge`, or None."""
    target = np.frombuffer(bytes.fromhex(challenge), dtype=np.uint8)
    prefix = f"{salt}_{expire_at}_".encode()
    # [0, difficulty), exactly what DeepSeek's own wasm_solve searches.
    for start in range(0, difficulty, BATCH):
        nonces = range(start, min(start + BATCH, difficulty))
        digests = _digest_rows([prefix + str(n).encode() for n in nonces], DEEPSEEK_ROUNDS)
        hits = np.flatnonzero((digests == target).all(axis=1))
        if hits.size:
            return nonces[int(hits[0])]
    return None


@dataclass(frozen=True, slots=True)
class PowChallenge:
    algorithm: str
    challenge: str
    salt: str
    difficulty: int
    expire_at: int
    signature: str
    target_path: str

    @classmethod
    def from_payload(cls, payload: dict) -> "PowChallenge":
        return cls(
            algorithm=str(payload["algorithm"]),
            challenge=str(payload["challenge"]),
            salt=str(payload["salt"]),
            difficulty=int(payload["difficulty"]),
            expire_at=int(payload["expire_at"]),
            signature=str(payload["signature"]),
            target_path=str(payload["target_path"]),
        )


def pow_response_header(challenge: PowChallenge) -> str:
    """The base64 `x-ds-pow-response` value answering `challenge`."""
    if challenge.algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"unsupported PoW algorithm {challenge.algorithm!r}")
    answer = solve(challenge.challenge, challenge.salt, challenge.expire_at, challenge.difficulty)
    if answer is None:
        raise ValueError("no PoW nonce below the difficulty matches the challenge")
    payload = {
        "algorithm": challenge.algorithm,
        "challenge": challenge.challenge,
        "salt": challenge.salt,
        "answer": answer,
        "signature": challenge.signature,
        "target_path": challenge.target_path,
    }
    return base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
