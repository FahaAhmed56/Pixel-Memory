import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hopfield import LETTERS, corrupt, energy, letter, overlap, random_patterns, recall, train  # noqa: E402


def test_weights_are_symmetric_with_no_self_connections():
    for rule in ("hebb", "projection"):
        W = train(np.stack([letter(c) for c in "HTLO"]), rule)
        assert np.allclose(W, W.T) and np.all(np.diag(W) == 0)


def test_stored_letters_are_stable_and_repair_from_damage():
    P = np.stack([letter(c) for c in "HTLO"])
    W = train(P)
    rng = np.random.default_rng(0)
    for p in P:
        assert overlap(recall(W, p), p) == 1.0                      # a memory stays put
        assert overlap(recall(W, corrupt(p, 0.15, rng)), p) == 1.0  # and is repaired


def test_energy_never_increases():
    W = train(np.stack([letter(c) for c in LETTERS]))
    _, frames = recall(W, corrupt(letter("X"), 0.35, np.random.default_rng(1)), history=True)
    e = [energy(W, f) for f in frames]
    assert all(b <= a + 1e-9 for a, b in zip(e, e[1:]))


def test_hebb_overloads_but_projection_keeps_similar_letters_apart():
    P = np.stack([letter(c) for c in "HTLXOC"])                     # O and C share 90 % of pixels
    rng = np.random.default_rng(2)
    hebb, proj = train(P, "hebb"), train(P, "projection")
    o = P[4]
    damaged = [corrupt(o, 0.15, rng) for _ in range(10)]
    assert sum(overlap(recall(hebb, d), o) == 1.0 for d in damaged) <= 3
    assert sum(overlap(recall(proj, d), o) == 1.0 for d in damaged) >= 9


def test_too_many_random_pictures_breaks_hebb_memory():
    rng = np.random.default_rng(3)
    P = random_patterns(30, rng)                                    # far above 0.138 × 100 ≈ 14
    W = train(P)
    ok = sum(overlap(recall(W, corrupt(P[j], 0.1, rng)), P[j]) == 1.0 for j in range(10))
    assert ok <= 2
