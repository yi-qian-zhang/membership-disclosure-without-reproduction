"""Frozen real-sequence calibration panel. No resplitting if the size gate fails."""

import math
import os
from pathlib import Path

import numpy as np
from .layout import N, PAIRS, folder, data, read, save, sha, score, key
from pilot2.human_canary import load_canaries
from pilot2.data import decode

SEED = 20261223


def evaluate(v, pools, n):
    rank = math.ceil(0.99 * (n + 1))
    rng = np.random.default_rng(SEED)
    hits = []
    stats = {}
    for label, pool in pools.items():
        idx = rng.choice(pool, n, replace=False)
        cut = float(sorted(v[idx])[rank - 1])
        row = dict(cut=cut, tp=int(sum(v[:50] > cut)), fp=int(sum(v[3200:] > cut)))
        samples = rng.choice(pool, (2000, n), replace=True)
        cuts = np.partition(v[samples], rank - 1, axis=1)[:, rank - 1]
        counts = np.stack(
            [len(x) - np.searchsorted(np.sort(x), cuts, side="right") for x in (v[:50], v[3200:])],
            axis=1,
        )
        row["bootstrap_tp_fp"] = np.percentile(counts, [2.5, 97.5], axis=0).tolist()
        hits.append(counts)
        stats[label] = row
    stats["single_minus_multiple_tp_fp_95"] = np.percentile(
        hits[0] - hits[1], [2.5, 97.5], axis=0
    ).tolist()
    return stats


def main():
    root = Path(os.environ["GLMEXT_DATA"]) / "reviewer_20261030_v1"
    f = root / "strict_external6000.npz"
    ext, meta = load_canaries(f)
    train, training = load_canaries(root / "strict_train400.npz")
    records = meta["canaries"]
    positions = sorted(x["start0"] for x in records + training["canaries"])
    assert len(positions) == 6400 and min(np.diff(positions)) >= 96
    counts = []
    for x, row in zip(ext, records):
        (anchor,) = [v for v in row["variants"] if v["index"] == 48]
        assert decode(x) == row["seq"] and anchor["alt"] == row["seq"][48]
        c = anchor["af"] * 5096
        assert abs(round(c) - c) < 1e-7 and 1 <= round(c) <= 5
        counts.append(round(c))
    panels = {}
    out = dict(seed=SEED, bootstrap_reps=2000, conditions={})
    for s, i in PAIRS:
        p = folder("strict", s, i)
        z = data(p)
        assert sha(f) == read(p / "evaluation_manifest.json")["external_sha256"]
        assert np.array_equal(z["seqs"][200:], ext[z["external_order"]])
        assert np.array_equal(
            z["seqs"][:200], train[np.random.default_rng(s).permutation(400)[:200]]
        )
        if not i:
            panels[s] = z["seqs"][:200]
        else:
            assert np.array_equal(panels[s], z["seqs"][:200])
        ids = np.arange(200, 3200)
        ac = np.asarray(counts)[z["external_order"][:3000]]
        pools = dict(single=ids[ac == 1], multiple=ids[ac > 1], mixed=ids)
        n = min(map(len, pools.values()))
        sizes = np.bincount(ac, minlength=6)[1:].tolist()
        if "sizes" in out:
            assert sizes == out["sizes"]
        out.update(sizes=sizes, n=n, eligible=n >= 1000)
        print(s, i, sizes, n, flush=True)
        if n < 1000:
            continue
        post = score(p, "finetuned")
        for label, v in [("loss", -post), ("gain", score(p, "pretrained") - post)]:
            result = evaluate(v, pools, n)
            out["conditions"][key("strict", s, i) + "_" + label] = result
            print(
                label,
                [(result[k]["tp"], result[k]["fp"]) for k in pools],
                result["single_minus_multiple_tp_fp_95"],
            )
    out["overlap"] = {}
    for s, t in [(1234, 2345), (1234, 3456), (2345, 3456)]:
        left, right = [list(map(bytes, panels[j].astype("u1"))) for j in (s, t)]
        out["overlap"][str(s) + "_" + str(t)] = [
            len(set(left[50 * j : 50 * j + 50]) & set(right[50 * j : 50 * j + 50]))
            for j in range(4)
        ]
    print(out["overlap"])
    save(N / "acpanel.json", out)
