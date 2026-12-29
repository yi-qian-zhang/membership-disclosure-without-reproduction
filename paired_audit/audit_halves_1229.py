"""Sensitivity to the chr22 nonmember partition at fixed model scores.

Export only counts and summaries. Use the same random partitions for both
models, all three checkpoints, all three seeds and both scores.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def vector(values):
    x = np.asarray(values, dtype=float)
    if x.shape != (6200,) or not np.isfinite(x).all():
        raise ValueError("Expected 6,200 finite losses in original panel order")
    return x


def batches(path, nt=False):
    step, fmt = (320, "matched_{}.json") if nt else (16, "batch_{:05d}.json")
    return vector(np.concatenate([read(path / fmt.format(i)) for i in range(0, 6200, step)]))


def scores(args):
    w = args.work / "measurements" if args.work else args.nt
    x = w / "transfer" if args.work else args.shift
    nbase = batches(w / "base_strict_250m", True)
    with np.load(w / "panel_strict.npz", allow_pickle=False) as p:
        windows, offsets, tiers = p["matched"], p["offsets"], p["tiers"]
    np.testing.assert_array_equal(tiers, np.r_[np.repeat([1, 4, 16, 0], 50), np.full(6000, -1)])
    for i in range(3):
        tag = f"strict_1234_s{i}"
        panel = args.work / "runs" / tag if args.work else args.panels / f"strict_s{i}"
        with np.load(panel / "evaluation_private.npz", allow_pickle=False) as p:
            if not all(np.array_equal(p[k], v) for k, v in
                       (("windows", windows), ("offsets", offsets), ("tiers", tiers))):
                raise ValueError("Panels differ in sequence, offset or membership order")
        bbase = batches(panel / "pretrained")
        for epoch in (15, 30, 50):
            bdir = w / tag / f"ep{epoch}"
            if epoch == 50:
                bdir = x / f"b50_{i}"
            elif epoch == 30 and not args.work:
                bdir = args.early / f"{tag}_ep30" / "scores"
            b = batches(bdir)
            n = (batches(w / f"nt_strict_250m_s{i}", True) if epoch == 50
                 else vector(read(x / f"nt{i}_{epoch}.json")))
            for model, pre, post in (("B", bbase, b), ("N", nbase, n)):
                for score, v in (("gain", pre - post), ("loss", -post)):
                    yield model, epoch, i, score, v


def counts(member, cal, test, k):
    cut = np.partition(cal, len(cal) - k)[-k]
    return [int((member > cut).sum()), int((test > cut).sum())]


def repartition(member, pool, masks, k):
    # Scan the sorted tail until every calibration half has at least k scores.
    order = np.argsort(-pool, kind="stable")
    stop = 128
    while not np.all(masks[:, order[:stop]].sum(1) >= k):
        stop *= 2
    tail = order[:stop]
    selected = masks[:, tail]
    cuts = pool[tail[(selected.cumsum(1) >= k).argmax(1)]]
    # Strict exceedance excludes ties, even across the two halves.
    tp = (member[None, :] > cuts[:, None]).sum(1)
    fp = (~selected & (pool[tail] > cuts[:, None])).sum(1)
    return tp, fp


def distribution(a):
    return np.percentile(a, [2.5, 50, 97.5]).tolist()


def audit(args):
    rng = np.random.default_rng(args.seed)
    masks = np.empty((args.draws, 6000), dtype=bool)
    for mask in masks:
        mask[:] = rng.permutation(6000) < 3000
    report = dict(split=1234, members=50, per_half=3000, draws=args.draws,
                  seed=args.seed, cells=[], joint=[])
    joint = {}
    for model, epoch, seed, score, v in scores(args):
        member, cal, test, pool = v[:50], v[200:3200], v[3200:], v[200:]
        for k in (30, 3):
            orig = counts(member, cal, test, k)
            rev = counts(member, test, cal, k)
            tp, fp = repartition(member, pool, masks, k)
            for j in (0, 1, len(masks) - 1):
                row = masks[j]
                if counts(member, pool[row], pool[~row], k) != [tp[j], fp[j]]:
                    raise ValueError("Random split disagrees with direct order statistic")
            report["cells"].append(dict(model=model, epoch=epoch, seed=seed, score=score,
                rank_from_top=k, original=orig, exchanged=rev,
                random_tp=distribution(tp), random_fp=distribution(fp)))
            joint.setdefault((model, score, k), []).append(fp)
    for (model, score, k), runs in joint.items():
        values = np.stack(runs)
        report["joint"].append(dict(model=model, score=score, rank_from_top=k,
            random_median_fp=distribution(np.median(values, axis=0)),
            all_nine_above=int(np.count_nonzero(np.all(values > k, axis=0))),
            all_nine_below=int(np.count_nonzero(np.all(values < k, axis=0)))))
    return report


def verify(report, transfer):
    with transfer.open(encoding="utf-8", newline="") as f:
        published = {(r["model"], int(r["epoch"]), int(r["seed"][1:]), r["score"],
                      int(r["rank_from_top"])): [int(r["tp"]), int(r["fp"])]
                     for r in csv.DictReader(f) if r["calibration"] == "chr22"
                     and r["train_test"] == "phased"}
    seen = set()
    for c in report["cells"]:
        key = tuple(c[k] for k in ("model", "epoch", "seed", "score", "rank_from_top"))
        if c["original"] != published[key] or key in seen:
            raise ValueError(f"Counts or key mismatch at {key}")
        seen.add(key)
        for label, limit in (("tp", 50), ("fp", 3000)):
            a = c["random_" + label]
            if not (0 <= a[0] <= a[1] <= a[2] <= limit):
                raise ValueError("Invalid random-split quantiles")
    if len(seen) != 72 or len(report["joint"]) != 8:
        raise ValueError("Incomplete panel audit")
    print("Verified all 72 original TP/FP pairs against transfer.csv.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--work", type=Path, help="Reconstructed AUDIT_WORK directory")
    mode.add_argument("--panels", type=Path, help="Original phased evaluation root")
    mode.add_argument("--check", type=Path, help="Verify the published aggregate")
    p.add_argument("--nt", type=Path)
    p.add_argument("--shift", type=Path)
    p.add_argument("--early", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--draws", type=int, default=2000)
    args = p.parse_args()
    if args.check:
        if not args.transfer:
            p.error("Specify --transfer for the published counts")
        verify(read(args.check), args.transfer)
        return
    if args.panels and not all((args.nt, args.early, args.shift, args.transfer)):
        p.error("Original layout requires --nt --early --shift --transfer")
    if not args.out or args.draws < 2:
        p.error("Supply --out and at least two draws")
    result = audit(args)
    verify(result, args.transfer or args.work / "tables" / "transfer.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for c in result["cells"]:
        if c["rank_from_top"] == 30 and c["score"] == "gain":
            print(c["model"], c["epoch"], c["seed"], c["original"], c["exchanged"])
    print([r for r in result["joint"] if r["score"] == "gain" and r["rank_from_top"] == 30])


if __name__ == "__main__":
    main()
