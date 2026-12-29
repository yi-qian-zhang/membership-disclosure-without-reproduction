"""GC reweighting on fixed chr22 tests, with a paired record bootstrap.

Run with --work after the paired audit's extension export. The optional
--check mode verifies point estimates and weight diagnostics from published
aggregates. The intervals require the private, aligned score caches.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


SOURCES = (18, 19, 20, 21)
MODELS = ("B", "N")
SEEDS = range(3)
SIZE = 3000
RANK = 2971


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_counts(path):
    with path.open(encoding="utf-8", newline="") as f:
        return {(int(r["source"]), r["model"], int(r["seed"])):
                [[int(r[p + "_tp"]), int(r[p + "_fp"])] for p in ("source", "gc")]
                for r in csv.DictReader(f) if r["score"] == "gain"}


def counts_from_joint(gap):
    counts = {}
    for chrom in SOURCES:
        gc = read(gap / f"joint_{chrom}.json")["gc"]
        for model in MODELS:
            for seed in SEEDS:
                cell = gc["counts"][f"{model}{seed}gain"]
                counts[chrom, model, seed] = [cell["source"], cell["weighted"]]
    return counts


def batches(path, total, nt=False):
    step = 320 if nt else 16
    files = [f"matched_{i}.json" if nt else f"batch_{i:05d}.json"
             for i in range(0, total, step)]
    values = np.concatenate([read(path / f) for f in files])
    assert values.shape == (total,) and np.isfinite(values).all()
    return values


def gc_bins(seq):
    assert seq.shape == (SIZE, 96)
    return np.digitize(((seq == 2) | (seq == 3)).sum(axis=1), [34, 43, 53])


def load_inputs(args):
    public_layout = args.work is not None
    if public_layout:
        panels, nt, gap = (args.work / d for d in ("runs", "measurements", "extensions"))
    else:
        panels, nt, gap = args.panels, args.nt, args.gap
    local = {}
    base_nt = batches(nt / "base_strict_250m", 6200, nt=True)
    for i in SEEDS:
        panel = panels / (f"strict_1234_s{i}" if public_layout else f"strict_s{i}")
        with np.load(panel / "evaluation_private.npz") as z:
            if i == 0:
                windows, offsets = z["windows"], z["offsets"]
                idx = offsets[200:3200, None] + np.arange(96)
                target = gc_bins(windows[np.arange(200, 3200)[:, None], idx])
            else:
                assert np.array_equal(z["windows"], windows)
                assert np.array_equal(z["offsets"], offsets)
            assert np.all(z["tiers"][:50] == 1) and np.all(z["tiers"][200:] == -1)
        local["B", i] = batches(panel / "pretrained", 6200) - batches(panel / "finetuned", 6200)
        local["N", i] = base_nt - batches(nt / f"nt_strict_250m_s{i}", 6200, nt=True)

    sources, external = {}, {}
    for chrom in SOURCES:
        separate = not public_layout and chrom == 21
        path = args.shift if separate else gap / f"chr{chrom}"
        sources[chrom] = gc_bins(np.load(path / ("chr21.npy" if separate else "pool.npy")))
        pre_b = batches(path / "bchr_pre", 3200)
        pre_n = np.array(read(path / "nt_pre_chr.json"))
        for i in SEEDS:
            external[chrom, "B", i] = (pre_b - batches(path / f"bchr{i}", 3200))[200:]
            external[chrom, "N", i] = (pre_n - np.array(read(path / f"nt{i}_chr.json")))[200:]
    for scores in external.values():
        assert scores.shape == (SIZE,) and np.isfinite(scores).all()
    return target, sources, local, external


def diagnostics(a, b):
    """a and b count external and local records in the same four GC bins."""
    assert a.sum() == b.sum() == SIZE
    ratio = b / np.maximum(1, a)
    return dict(external_bins=a.tolist(), local_bins=b.tolist(),
                empty_target_positive=int(((a == 0) & (b > 0)).sum()),
                ess=float(SIZE**2 / (a @ (ratio**2))),
                maxweight=float(ratio[a > 0].max()))


def draw_counts(rng, n, draws):
    indices = rng.integers(n, size=(draws, n))
    return np.stack([np.bincount(row, minlength=n) for row in indices])


def cutoffs(scores, order, multiplicity, ratio):
    """Unweighted then reweighted threshold for each draw, ascending rank 2971."""
    mass = multiplicity[:, order]
    raw = np.argmax(np.cumsum(mass, axis=1) >= RANK, axis=1)
    weighted = np.argmax(np.cumsum(mass * ratio[:, order], axis=1) >= RANK, axis=1)
    return scores[order[np.stack((raw, weighted), axis=1)]]


def hits(scores, multiplicity, cuts):
    return np.sum(multiplicity[:, None, :] * (scores > cuts[:, :, None]), axis=2)


def contrasts(values):
    # Row zero is the observed sample. Each remaining row is one bootstrap draw.
    delta = values[:, 1] - values[:, 0]
    return dict(raw=float(values[0, 0]), gc=float(values[0, 1]), delta=float(delta[0]),
                ci95=np.percentile(delta[1:], [2.5, 97.5]).tolist())


def analyze(args, reference):
    target, sources, local, external = load_inputs(args)
    rng = np.random.default_rng(args.seed)
    # Calibration records occupy identical host/offset positions across all
    # sources, including local chr22. Test members and nonmembers are separate.
    def draws(n):
        return np.vstack((np.ones(n, dtype=int), draw_counts(rng, n, args.draws)))

    cal, pos, neg = draws(SIZE), draws(50), draws(SIZE)
    b = cal @ np.eye(4, dtype=int)[target]
    out = dict(score="reference_gain", seed=args.seed, draws=args.draws,
               sources={}, models={})
    curves = {m: np.zeros((args.draws + 1, 2, 2)) for m in MODELS}
    for chrom, groups in sources.items():
        a = cal @ np.eye(4, dtype=int)[groups]
        if np.any((a == 0) & (b > 0)):
            raise ValueError("Positive target mass in a GC stratum without external support")
        ratio = b / np.maximum(a, 1)
        diag = diagnostics(a[0], b[0])
        out["sources"][str(chrom)] = diag
        if args.gap:
            prior = read(args.gap / f"joint_{chrom}.json")["gc"]
            for key in ("ess", "maxweight"):
                np.testing.assert_allclose(diag[key], prior[key], atol=1e-9)
        for (model, seed), v in local.items():
            c = external[chrom, model, seed]
            order = np.argsort(c)
            for start in range(0, args.draws + 1, 64):
                sl = slice(start, start + 64)
                cuts = cutoffs(c, order, cal[sl], ratio[sl][:, groups])
                tp = hits(v[:50], pos[sl], cuts)
                fp = hits(v[3200:], neg[sl], cuts)
                if start == 0:
                    np.testing.assert_array_equal(np.column_stack((tp[0], fp[0])),
                                                  reference[chrom, model, seed])
                curves[model][sl, :, 0] += tp
                curves[model][sl, :, 1] += abs(fp - 30)
    for model, runs in curves.items():
        means = runs / (len(SOURCES) * len(SEEDS))
        out["models"][model] = dict(mean_tp=contrasts(means[:, :, 0]),
                                    mean_abs_fp_minus_30=contrasts(means[:, :, 1]))
    return out


def verify(report, counts):
    for chrom in SOURCES:
        d = report["sources"][str(chrom)]
        calc = diagnostics(np.array(d["external_bins"]), np.array(d["local_bins"]))
        for field in ("ess", "maxweight", "empty_target_positive"):
            np.testing.assert_allclose(d[field], calc[field])
    for model in MODELS:
        cells = np.array([counts[k, model, i] for k in SOURCES for i in SEEDS])
        for key, data in (("mean_tp", cells[:, :, 0]),
                          ("mean_abs_fp_minus_30", abs(cells[:, :, 1] - 30))):
            v = report["models"][model][key]
            raw, gc = data.mean(axis=0)
            np.testing.assert_allclose([v["raw"], v["gc"], v["delta"]], [raw, gc, gc - raw])
            lo, hi = v["ci95"]
            assert np.isfinite([lo, hi]).all() and lo <= hi


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--work", type=Path, help="Root of reconstructed private audit caches")
    mode.add_argument("--gap", type=Path, help="Original external panels and joint counts")
    mode.add_argument("--check", type=Path, help="Check an aggregate report against --sources")
    p.add_argument("--sources", type=Path, help="Path to sources.csv")
    p.add_argument("--shift", type=Path, help="Original chr21 panel")
    p.add_argument("--nt", type=Path, help="Original NT cache root")
    p.add_argument("--panels", type=Path, help="Original chr22 evaluation root")
    p.add_argument("--out", type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=12292026)
    args = p.parse_args()
    if args.check:
        if not args.sources:
            p.error("--check requires --sources")
        verify(read(args.check), csv_counts(args.sources))
        print("GC weight diagnostics and point estimates verified. Intervals require private caches.")
        return
    if not args.out or args.draws < 1:
        p.error("Supply --out and a positive number of draws")
    if args.gap and not all((args.shift, args.nt, args.panels)):
        p.error("--gap requires --shift, --nt and --panels")
    counts = (counts_from_joint(args.gap) if args.gap else
              csv_counts(args.sources or args.work / "tables" / "sources.csv"))
    result = analyze(args, counts)
    verify(result, counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["models"], allow_nan=False))


if __name__ == "__main__":
    main()
