"""DeepSeekHashV1 proof-of-work.

Two independent oracles pin the numpy permutation:

* hashlib.sha3_256 -- with all 24 rounds the variant must be plain SHA3-256,
  which proves theta/rho/pi/chi/iota, padding and lane order;
* DeepSeek's own wasm (sha3_wasm_bg.7b9ca65ddd.wasm, sha256 b3fca8cc...), the
  module chat.deepseek.com runs in the browser. The digests and planted
  challenges below were produced by its wasm_deepseek_hash_v1 / wasm_solve
  exports under node, so they check the 23-round variant against the real
  thing rather than against our own reading of it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import random

import pytest

from services.resumes import deepseek_pow as pow_mod
from services.resumes.deepseek_pow import PowChallenge, pow_response_header, sha3_256_variant, solve

# (message, wasm_deepseek_hash_v1 digest)
WASM_DIGESTS = [
    ("", "e594808bc5b7151ac160c6d39a02e0a8e261ed588578403099e3561dc40c26b3"),
    ("abc", "f841106c601ce9be9bc38525e90d4178d47f21dd8eb9f238fc55ffaa4ca94506"),
    ("2", "0a64ee40ba4011e9fdad43684bc0e76d1a4dd12a6ca32574af65a6115dee6d11"),
    (
        "jeqoz-p1ub8nimv7swxp997kqd_ugr_igbcwoibb05vwj5j3qw8w5rh",
        "9342cca8b43b3d67fd2b6ad53df3973f5c9587d5375e32080d6132fc93fd5016",
    ),
    (
        "vhzlmunbg0mvcak-i55ydp6xxqh2s6f1p1ltw940ph0xu6s0ezscvkr8roeg_2pc2a",
        "4477ad286587569d3ddbf1f73bd189852ca1abb727e554ced95ad4f4de54697d",
    ),
    # 135 bytes: the longest message that still fits one block with its pad.
    (
        "gawna--t1ifdkd0iohto2nfp6v7jpcv_0t5runfi29jt81lipe3jyj9g3frr1_pv-c9jcqu3cn8qspkhmju4ijrkw7oxx2jz"
        "ghrj9jpa8ub-lf7tg2rjyppyqtzr-_0ogohroot",
        "45b79a48876513f77789654348ca9a7cebcf00b0ac215e1d5dc7e12750ba38e5",
    ),
]

# Challenges wasm_solve answered with exactly this nonce.
WASM_SOLVED = [
    ("8bd3ec4f5d7ab91f9eb2", 1832158015491, 144000, 115557,
     "318cab0408f202f35fe79f5bf3d1645aba64258ec4b93a9b2435c8c4ba2d3c25"),
    ("3382e3a39188561a390a", 1790548488438, 144000, 2721,
     "dad0a3bea9d05572522a3ae967ff498d8eecf2f5ec46779f470d6a73b5196600"),
    ("5817bba57f21cbefacc1", 1772998466826, 1000, 442,
     "a78abe3e0b682d3c5118efe91a4fc1c876902c963b1ede930b4aa74b87047e99"),
]

# nonce == difficulty: wasm_solve reports no answer, so the browser searches
# [0, difficulty) and a server challenge never plants its nonce there.
WASM_UNSOLVED_BOUNDARY = ("abb74b41bca295ca8852", 1706329103289, 50,
                          "cfddfcee03492e0e846e7735d0272f15a701b1e9f2eb0b073b36ac874f2d7e96")


def test_all_24_rounds_is_exactly_sha3_256_at_every_single_block_length():
    rng = random.Random(7)
    messages = [bytes(rng.getrandbits(8) for _ in range(n)) for n in range(136)]
    assert sha3_256_variant(messages, range(24)) == [hashlib.sha3_256(m).digest() for m in messages]


def test_deepseek_variant_matches_the_wasm_digests():
    got = sha3_256_variant([m.encode() for m, _ in WASM_DIGESTS])
    assert [d.hex() for d in got] == [digest for _, digest in WASM_DIGESTS]


def test_deepseek_variant_is_not_plain_sha3():
    assert sha3_256_variant([b"abc"])[0] != hashlib.sha3_256(b"abc").digest()


def test_a_block_sized_message_is_refused_rather_than_mis_hashed():
    with pytest.raises(ValueError):
        sha3_256_variant([b"x" * 136])


@pytest.mark.parametrize("salt,expire_at,difficulty,nonce,challenge", WASM_SOLVED)
def test_solve_finds_the_nonce_the_wasm_found(salt, expire_at, difficulty, nonce, challenge):
    assert solve(challenge, salt, expire_at, difficulty) == nonce


def test_solve_searches_below_difficulty_like_the_wasm():
    salt, expire_at, difficulty, challenge = WASM_UNSOLVED_BOUNDARY
    assert solve(challenge, salt, expire_at, difficulty) is None
    assert solve(challenge, salt, expire_at, difficulty + 1) == difficulty


def test_solve_finds_nonces_on_both_sides_of_a_batch_edge(monkeypatch):
    monkeypatch.setattr(pow_mod, "BATCH", 64)
    for nonce in (0, 63, 64, 65, 127, 128, 199):
        challenge = sha3_256_variant([f"s_9_{nonce}".encode()])[0].hex()
        assert solve(challenge, "s", 9, 200) == nonce


def test_solve_returns_none_for_an_unanswerable_challenge():
    assert solve("ab" * 32, "s", 1, 500) is None


def _challenge(algorithm: str = "DeepSeekHashV1") -> PowChallenge:
    salt, expire_at, difficulty, _, challenge = WASM_SOLVED[1]
    return PowChallenge.from_payload({
        "algorithm": algorithm,
        "challenge": challenge,
        "salt": salt,
        "difficulty": difficulty,
        "expire_at": expire_at,
        "signature": "sig-abc",
        "target_path": "/api/v0/chat/completion",
        "extra_field_the_server_may_add": 1,
    })


@pytest.mark.parametrize("algorithm", ["DeepSeekHashV1", "sha3"])
def test_header_is_base64_json_echoing_the_challenge_with_an_int_answer(algorithm):
    decoded = json.loads(base64.b64decode(pow_response_header(_challenge(algorithm))))
    assert decoded == {
        "algorithm": algorithm,
        "challenge": WASM_SOLVED[1][4],
        "salt": WASM_SOLVED[1][0],
        "answer": 2721,
        "signature": "sig-abc",
        "target_path": "/api/v0/chat/completion",
    }
    assert isinstance(decoded["answer"], int)


def test_header_refuses_an_unknown_algorithm():
    with pytest.raises(ValueError, match="unsupported"):
        pow_response_header(_challenge("argon2"))


def test_header_refuses_when_no_nonce_matches():
    challenge = PowChallenge.from_payload({
        "algorithm": "DeepSeekHashV1", "challenge": "ab" * 32, "salt": "s",
        "difficulty": 100, "expire_at": 1, "signature": "x", "target_path": "/p",
    })
    with pytest.raises(ValueError, match="no PoW nonce"):
        pow_response_header(challenge)
