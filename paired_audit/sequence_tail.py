"""Sequence-feature controls on the frozen phased insertion panels, with no model scores.

Each panel yields aggregate counts only. Cross-fitting reserves the full calibration set
for thresholds. All coordinates, genotype annotations and per-record values stay local.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def chr22(root, path, split):
    with np.load(path / "evaluation_private.npz", allow_pickle=False) as z:
        assert np.array_equal(z["tiers"], np.r_[np.repeat([1, 4, 16, 0], 50), np.full(6000, -1)])
        order = z["external_order"]
        assert np.array_equal(np.sort(order), np.arange(6000))
        x = z["windows"][np.arange(6200)[:, None], z["offsets"][:, None] + np.arange(96)]
    ac = []
    for name, take, seq in (("train400", np.random.default_rng(split).permutation(400)[:200], x[:200]),
                            ("external6000", order, x[200:])):
        with np.load(root / f"strict_{name}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["seqs"][take], seq)
            records = json.loads(str(z["meta"]))["canaries"]
        for idx in take:
            record = records[idx]
            anchor, = [v for v in record["variants"] if v["index"] == 48]
            assert anchor["alt"] == record["seq"][48]
            ac.append(5096 * anchor["af"])
    np.testing.assert_allclose(ac, np.rint(ac), atol=1e-7, rtol=0)
    ac = np.rint(ac)
    assert (ac[200:3200] == 1).sum() == 1934
    return x, ac


def features(x):
    """GC, longest run, distinct triplets, triplet entropy, 16 directed pair counts."""
    from itertools import groupby

    z = x.astype(np.int64) - 1
    pair = 4 * z[:, :-1] + z[:, 1:]
    tri = 4 * pair[:, :-1] + z[:, 2:]
    counts = np.array([np.bincount(p, minlength=16) for p in pair])
    tri_counts = np.array([np.bincount(t, minlength=64) for t in tri])
    probs = tri_counts / 94.0
    entropy = -(probs * np.log2(np.where(probs > 0, probs, 1))).sum(axis=1)
    longest = [max(len(list(g)) for _, g in groupby(row)) for row in z]
    return np.column_stack((((z == 1) | (z == 2)).sum(axis=1), longest,
                            (tri_counts > 0).sum(axis=1), entropy, counts))


def ridge(x, pos, neg):
    # Equal total mass per class. One unit per positive, also for the scaling step.
    t = x[np.r_[pos, neg]]
    w = np.r_[np.ones(len(pos)), np.full(len(neg), len(pos) / len(neg))]
    mu = np.average(t, weights=w, axis=0)
    sd = np.sqrt(np.average((t - mu)**2, weights=w, axis=0))
    z = (x - mu) / np.maximum(sd, 1e-8)
    a = z[np.r_[pos, neg]]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))] - .5
    beta = np.linalg.solve((a.T * w) @ a + 10 * np.eye(x.shape[1]), a.T @ (w * y))
    return z @ beta


def folds(protocol):
    members, tests = np.arange(50), np.arange(3200, 6200)
    if protocol == "auxiliary":
        yield np.arange(50, 100), np.arange(150, 200), members, tests
    else:
        rng = np.random.default_rng(12292026)
        for m, t in zip(np.split(rng.permutation(members), 5), np.split(rng.permutation(tests), 5)):
            yield np.setdiff1d(members, m), np.setdiff1d(tests, t), m, t


def measure(x, protocol):
    keys = (2971, 2998)
    cal = np.arange(200, 3200)
    result = {str(k): {"tp": 0, "fp": 0, "ties_member": 0, "ties_test": 0} for k in keys}
    seen = []
    for pos, neg, m, t in folds(protocol):
        indices = np.r_[pos, neg, m, t, cal]
        assert len(np.unique(indices)) == len(indices)
        seen.extend(np.r_[m, t])
        v = ridge(x, pos, neg)
        thresholds = np.sort(v[cal])
        for k in keys:
            cut = thresholds[k-1]
            row = result[str(k)]
            for key, tied, group in (("tp", "ties_member", m), ("fp", "ties_test", t)):
                row[key] += int((v[group] > cut).sum())
                row[tied] += int((v[group] == cut).sum())
    assert np.array_equal(np.sort(seen), np.r_[0:50, 3200:6200])
    return result


def audit(chrom, split, x, ac):
    assert x.shape == (6200, 96) and np.isin(x, [1, 2, 3, 4]).all()
    assert ac.shape == (6200,) and np.isin(ac, [1, 2, 3, 4, 5]).all()
    unique = {min(row.tobytes(), (5 - row[::-1]).tobytes()) for row in x.astype("u1")}
    if len(unique) != len(x):
        raise ValueError("Duplicate probe or reverse complement across the panel")
    a = features(x)
    scores = {"sequence": a, "sequence_ac": np.column_stack((a, ac))}
    return dict(chrom=chrom, split=split, n_members=50, n_cal=3000, n_test=3000,
                results={name: {protocol: measure(matrix, protocol)
                                for protocol in ("auxiliary", "crossfit")}
                         for name, matrix in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrom", type=int, choices=(19, 21, 22), required=True)
    parser.add_argument("--split", type=int, choices=(1234, 2345, 3456), default=1234)
    parser.add_argument("--data", type=Path, default=os.getenv("GLMEXT_DATA"))
    parser.add_argument("--work", type=Path, default=os.getenv("AUDIT_WORK"))
    parser.add_argument("--human", type=Path, help="Optional local chromosome FASTA/VCF directory")
    parser.add_argument("--panel", type=Path, help="Optional input panel or chr22 run directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.data is None or (args.work is None and args.panel is None):
        parser.error("Enable assertions and set GLMEXT_DATA and AUDIT_WORK (or --panel).")
    if args.chrom == 22:
        path = args.panel or args.work / "runs" / f"strict_{args.split}_s0"
        x, ac = chr22(args.data / "reviewer_20261030_v1", path, args.split)
    else:
        if args.split != 1234:
            parser.error("Only chromosome 22 has additional splits.")
        if __package__:
            from .audit_balance_1229 import recover
        else:
            from audit_balance_1229 import recover
        path = args.panel or args.work / "extensions" / f"{args.chrom}_phased.npz"
        x, _, ac = recover(args.chrom, args.human or args.data / "human", path)
    summary = audit(args.chrom, args.split, x, ac)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.chrom, args.split, summary["results"])


if __name__ == "__main__":
    main()
