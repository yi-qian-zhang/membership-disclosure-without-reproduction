"""Derive nine fixed-schema summary tables from private caches, never record data."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from .layout import ROOT, PAIRS, TEST, folder, data, read, gain, score
from .local_curve import nt_loss, curve


def bootstrap(x, y, group, reps=2000):
    # One group draw covers members, calibration and test, in that order.
    keys = np.unique(group, return_inverse=True)[1]
    n = len(set(keys))
    rng = np.random.default_rng(1227)
    out = []
    for _ in range(reps):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[keys]
        if not weights[:50].sum():
            continue

        def stats(v):
            c = np.repeat(v[200:3200], weights[50:3050])
            k = int(np.ceil(0.99 * (len(c) + 1))) - 1
            h = v > np.partition(c, k)[k]
            return np.array(
                [
                    np.average(h[:50], weights=weights[:50]),
                    np.average(h[3200:], weights=weights[3050:]),
                ]
            )

        out.append(stats(y) - stats(x))
    ci = np.percentile(out, [2.5, 97.5], axis=0)
    return [n, *(100 * ci[b, m] for m in range(2) for b in range(2))]


def clusters():
    from pilot2.data import decode

    base = Path(os.environ["GLMEXT_DATA"]) / "reviewer_20261030_v1"

    def meta(name):
        with np.load(base / f"strict_{name}.npz") as z:
            return json.loads(str(z["meta"]))["canaries"]

    ex = meta("external6000")
    members = {r["seq"]: r for r in meta("train400")}
    for split, i in PAIRS:
        p = folder("strict", split, i)
        z = data(p)
        q = folder("shuffle", split, i)
        assert np.array_equal(z["external_order"], data(q)["external_order"])
        x, y = gain(p), gain(q)
        records = [members[decode(v)] for v in z["seqs"][:50]] + [
            ex[j] for j in z["external_order"]
        ]
        for block in [1, 0]:
            unit = [r["start0"] // 1000000 if block else r["carrier"] for r in records]
            yield [split, i, block, *bootstrap(x, y, unit)]


def complexity(x):
    ids = (x[:, :-2] - 1) * 16 + (x[:, 1:-1] - 1) * 4 + x[:, 2:] - 1

    def entropy(row):
        c = np.bincount(row.astype(int), minlength=64)
        f = c[c > 0] / 94
        return -np.dot(f, np.log2(f))

    return np.array([entropy(row) for row in ids])


def strata(x, ac, cutpoint):
    b = np.digitize(((x == 2) | (x == 3)).sum(1), [34, 43, 53])
    return 4 * b + 2 * (ac > 1) + (complexity(x) > cutpoint)


def weighted(c, s, t):
    a, b = [np.bincount(x, minlength=16) for x in (s, t)]
    assert not ((a == 0) & (b > 0)).any()
    w = (b / np.maximum(a, 1))[s]
    assert np.isclose(w.sum(), 3000)
    idx = np.argsort(c)
    return c[idx[np.searchsorted(np.cumsum(w[idx]), 2971)]]


def local(m, i):
    if m == "B":
        p = folder("strict", 1234, i)
        return score(p, "pretrained"), score(p, "finetuned")
    return nt_loss("base_strict_250m"), nt_loss(f"nt_strict_250m_s{i}")


def sources(D):
    target = data(folder("strict", 1234, 0))["seqs"][200:3200]
    cutpoint = np.median(complexity(target))
    t = strata(target, np.load(D / "chr22/ac.npy"), cutpoint)
    for k in range(18, 22):
        base = D / f"chr{k}"
        src = np.load(base / "pool.npy")
        s = strata(src, np.load(base / "ac.npy"), cutpoint)

        def cached(name):
            if m == "B":
                v = np.concatenate(
                    [read(base / name / f"batch_{j:05d}.json") for j in range(0, 3200, 16)]
                )
            else:
                v = np.array(read(base / (name + ".json")))
            assert v.shape == (3200,) and np.isfinite(v).all()
            return v[200:]

        for m in "BN":
            pre = cached("bchr_pre" if m == "B" else "nt_pre_chr")
            for i in range(3):
                post = cached(f"bchr{i}" if m == "B" else f"nt{i}_chr")
                a, b = local(m, i)
                pre_fp = int(sum(-a[TEST] > np.sort(-pre)[-30]))
                for metric, v, c in (("loss", -b, -post), ("gain", a - b, pre - post)):
                    cuts = [np.sort(c)[-30], np.sort(v[200:3200])[-30]]
                    cuts.extend(weighted(c, s // z, t // z) for z in (4, 2, 1))
                    yield [
                        k,
                        m,
                        i,
                        metric,
                        pre_fp,
                        *(int(sum(x > cut)) for cut in cuts for x in (v[:50], v[TEST])),
                    ]


def budget(dest):
    def rows(name):
        with (dest / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    for split, i in PAIRS:

        def match(x):
            return (x["split"], x["seed"]) == (str(split), "s" + str(i))

        series = [x for x in rows("probe") if match(x)]
        assert len(series) == 4
        for b in (0, 5, 10, 20, 50):
            limit = min(float(x["bits"]) for x in series) * (1 + b / 100)
            best = max(
                (x for x in series if float(x["bits"]) <= limit), key=lambda x: int(x["epoch"])
            )
            (hit,) = [
                x
                for x in rows("scores")
                if match(x)
                and (x["model"], x["score"], x["order"], x["calibration"], x["epoch"])
                == ("B", "gain", "2971", "matched", best["epoch"])
            ]
            yield [
                split,
                i,
                b,
                int(best["epoch"]),
                float(best["bits"]),
                int(hit["tp"]),
                int(hit["fp"]),
                float(best["mcc"]),
            ]


def export(D):
    dest = ROOT / "tables"

    def emit(name, fields, values, n):
        rows = list(values)
        assert len(rows) == n
        header = fields.split()
        for row in rows:
            assert len(row) == len(header)
            for x in row:
                if isinstance(x, str):
                    assert x in {"B", "N", "phased", "shuffle", "natural", "loss", "gain"}
                else:
                    assert np.isscalar(x) and np.isfinite(x)
        tmp = dest / (name + ".csv.tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        tmp.replace(dest / (name + ".csv"))

    measurements = []
    natural = []
    insertion = []
    flank = []
    reciprocal = []
    for chrom in (19, 21, 22):
        for arm in ["natural"] if chrom == 22 else ["phased", "shuffle"]:
            for m in "B" if chrom == 22 else "BN":
                for i in range(3):
                    for e in [15, 50, 80, 150] if m == "B" else [50]:
                        report = read(D / f"{chrom}_{arm}_{m}{i}/report{e}.json")
                        assert report["epoch"] == e and report["n"] == 3000
                        if chrom == 22:
                            natural.append([i, e, report["loss"]])
                        elif m == "B":
                            insertion.append([chrom, arm, i, e, report["loss"]])
                        for mode in ("phased", "shuffle", "natural"):
                            if mode + "gain" in report:
                                measurements.append(
                                    [
                                        chrom,
                                        m,
                                        i,
                                        e,
                                        arm,
                                        mode,
                                        *report[mode + "pre"],
                                        *report[mode + "loss"],
                                        *report[mode + "gain"],
                                    ]
                                )
    for i in range(3):
        native = D / f"native{i}"
        q = read(native / "report150.json")
        keep = np.load(native / "keep150.npy")
        assert q["n"] == len(keep) == 39
        v = gain(folder("strict", 1234, i))
        cut = np.sort(v[200:3200])[-30]
        flank.append(
            [i, 150, 39, int(sum(v[keep] > cut)), int(sum(v[TEST] > cut)), q["tp"], q["fp"]]
        )
        mask = np.random.default_rng(1227).permutation(50) < 25
        for e in (15, 50, 80, 150):
            a, b = [np.load(D / f"ref{arm}{i}/diff{e}.npy") for arm in "AB"]
            x, y = np.where(mask, a, b), np.where(mask, b, a)
            assert x.shape == y.shape == (50,) and np.isfinite([x, y]).all()
            # x and y are ALT minus REF margins in the ALT- and REF-trained fits.
            events = (x > 0, y > 0, x > y, (y < 0) & (x > 0),
                      (y > 0) & (x < 0), (x == 0) | (y == 0))
            reciprocal.append([i, e, 50, *(int(t.sum()) for t in events)])
    emit("budget", "split seed allowed_pct epoch bits tp fp mcc", budget(dest), 25)
    emit(
        "replications",
        "chr model seed epoch train_test calibration pre_tp pre_fp loss_tp loss_fp gain_tp gain_fp",
        measurements,
        96,
    )
    emit("natural_loss", "seed epoch bits", natural, 12)
    emit("insertion_loss", "chr train_test seed epoch bits", insertion, 48)
    emit("reciprocal", "seed epoch n alt_when_alt alt_when_ref increased to_alt to_ref tied", reciprocal, 12)
    emit(
        "sources",
        "source model seed score pre_loss_fp source_tp source_fp target_tp target_fp gc_tp gc_fp gc_ac_tp gc_ac_fp joint_tp joint_fp",
        sources(D),
        48,
    )

    def sizes():
        for m in "BN":
            for i in range(3):
                a, b = local(m, i)
                for label, values in (("gain", a - b), ("loss", -b)):
                    for row in curve(values):
                        yield [m, i, label, *row]

    emit("local_size", "model seed score n mean_tp mean_fp mean_abs_fp_error", sizes(), 72)
    emit("flanks", "seed epoch n inserted_tp inserted_fp mixed_tp mixed_fp", flank, 3)
    emit(
        "clusters",
        "split seed by_block groups tpr_low_pp tpr_high_pp fpr_low_pp fpr_high_pp",
        clusters(),
        10,
    )
