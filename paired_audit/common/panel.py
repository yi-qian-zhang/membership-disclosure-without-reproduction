"""Paired insertions with fixed endpoints and exact directed dinucleotide counts."""

import os
from pathlib import Path

import numpy as np
from pilot2.real_data import load_windows

from ..layout import save, sha
from .paths import D, R


def permute(s, rng):
    # Hierholzer walk through shuffled outgoing edges. Distribution need not be uniform.
    edges = [[] for _ in range(5)]
    for a, b in zip(s, s[1:]):
        edges[a].append(b)
    for v in edges:
        rng.shuffle(v)
    stack, path = [s[0]], []
    while stack:
        next_edges = edges[stack[-1]]
        if next_edges:
            stack.append(next_edges.pop())
        else:
            path.append(stack.pop())
    return path[::-1]


def counts(x):
    pairs = (x[:, :-1] - 1) * 4 + (x[:, 1:] - 1)
    return np.array([np.bincount(a, minlength=16) for a in pairs])


def build(k):
    if (D / f"panel{k}.json").exists():
        raise FileExistsError("Use a fresh workspace for new panels")
    old = R
    base = np.load(old / f"{k}_phased.npz")
    coarse = np.load(old / f"{k}_shuffle.npz")
    z = {key: base[key] for key in base.files}
    idx = np.arange(6200)[:, None], z["o"][:, None] + np.arange(96)
    original = z["w"][idx]
    rng = np.random.default_rng(1234)
    rng.permutation(400)
    rng.permutation(6000)
    fa = Path(os.environ["GLMEXT_DATA"]) / "human" / f"chr{k}.fa"
    hosts = load_windows(fa)
    rng.shuffle(hosts)
    assert np.array_equal(z["val"], hosts[6050:6250])
    assert np.array_equal(z["o"], rng.integers(193, size=6200))
    placements = rng.integers(193, size=1050)
    origin = np.repeat(np.arange(150), np.repeat([1, 4, 16], 50))
    insert = 5000 + np.arange(1050)[:, None], placements[:, None] + np.arange(96)
    for panel in [base, coarse]:
        w = hosts[6250:12450].copy()
        train = hosts[:6050].copy()
        q = panel["w"][idx]
        w[idx] = q
        train[insert] = q[origin]
        assert np.array_equal(w, panel["w"]) and np.array_equal(train, panel["train"])
    rng = np.random.default_rng(12282026 + k)
    q = np.array([permute(s, rng) for s in original])
    assert np.array_equal(counts(original), counts(q))
    assert np.array_equal(original[:, [0, -1]], q[:, [0, -1]])
    assert np.array_equal(np.sort(original, 1), np.sort(q, 1))
    assert len(set(map(bytes, q))) == len(q)
    z["w"][idx] = q
    z["train"][insert] = q[origin]
    # Screen calibration in all directions, and matched negatives, including reverse strands.
    arms = [base, coarse, z]
    for m in arms:
        corpus = b"|".join(m["train"].astype("u1"))
        for a in arms:
            for x in a["w"][idx][
                150 if a is m else 200 : 6200 if a is m else 3200
            ].astype("u1"):
                assert bytes(x) not in corpus and bytes(5 - x[::-1]) not in corpus
    src = D / f"{k}_dinuc.npz"
    np.savez(src, **z)
    summary = dict(
        n=len(q),
        identical=int((original == q).all(1).sum()),
        changed_nt_mean=float(np.mean(np.sum(original != q, 1))),
        dinuc=sha(src),
        phased=sha(old / f"{k}_phased.npz"),
        shuffle=sha(old / f"{k}_shuffle.npz"),
    )
    save(D / f"panel{k}.json", summary)
    print(k, summary, flush=True)


if __name__ == "__main__":
    import sys

    build(int(sys.argv[1]))
