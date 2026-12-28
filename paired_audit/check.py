"""Rebuild the numerical panels offline using only aggregate CSVs and Python 3.10+."""

import argparse
import csv
from pathlib import Path
from math import isclose, isfinite, lgamma, exp, log
from statistics import median

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
ap.add_argument("--base-only", action="store_true")
args = ap.parse_args()
if not __debug__:
    ap.error("Use Python without -O.")


def rows(f):
    with (args.data / (f + ".csv")).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


scores = rows("scores")
beams = rows("beam")
probes = rows("probe")
assert len(scores) == 124 and len(beams) == 15 and len(probes) == 20
key = lambda r: (
    r["model"],
    r["split"],
    r["seed"],
    r["epoch"],
    r["score"],
    r["order"],
    r["calibration"],
)
counts = {key(r): (int(r["tp"]), int(r["fp"])) for r in scores}
assert len(counts) == 124 and all(0 <= t <= 50 and 0 <= f <= 3000 for t, f in counts.values())
runs_b = {
    (s, i)
    for s, i in [("1234", "s0"), ("1234", "s1"), ("1234", "s2"), ("2345", "s0"), ("3456", "s0")]
}
expected = {
    (m, s, i, e, l, k, c)
    for s, i in runs_b
    for m in ("B", "N")
    if m == "B" or s == "1234"
    for e in (("15", "30", "80", "150") if m == "B" else ("50",))
    for l in ("loss", "gain")
    for k in ("2971", "2998")
    for c in (("matched", "shuffled") if e in ("150", "50") else ("matched",))
}
assert set(counts) == expected
for tab, col, vals in [
    (beams, "width", ("1", "4", "16")),
    (probes, "epoch", ("15", "30", "80", "150")),
]:
    assert {(r["split"], r["seed"], r[col]) for r in tab} == {
        (s, i, v) for s, i in runs_b for v in vals
    }


def span(xs):
    return tuple(round(x, 5) for x in (min(xs), median(xs), max(xs)))


for model, last in [("B", "150"), ("N", "50")]:
    runs = sorted({(s, i) for m, s, i, *_ in counts if m == model})
    for s, i in runs:
        print(
            model,
            s,
            i,
            *[
                counts[model, s, i, last, l, k, "matched"]
                for k in ("2971", "2998")
                for l in ("loss", "gain")
            ],
        )
    for mode in ("matched", "shuffled"):
        pairs = [counts[model, s, i, last, "loss", "2971", mode] for s, i in runs]
        print(
            model,
            mode,
            "FPR %",
            span([f / 30 for t, f in pairs]),
            "TPR %",
            span([t * 2 for t, f in pairs]),
        )
for epoch in ("15", "30", "80", "150"):
    panel = [r for r in probes if r["epoch"] == epoch]
    assert len(panel) == 5
    pairs = [counts["B", r["split"], r["seed"], epoch, "gain", "2971", "matched"] for r in panel]
    print(
        epoch,
        span([t * 2 for t, f in pairs]),
        span([f / 30 for t, f in pairs]),
        *[span([float(r[k]) for r in panel]) for k in ("bits", "mcc")],
    )
for r in beams:
    assert all(0 <= int(r["top" + t]) <= int(r["any" + t]) <= 50 for t in ("0", "1", "4", "16"))
    flagged = counts["B", r["split"], r["seed"], "150", "gain", "2971", "matched"][0]
    missed = int(r["missed1"])
    assert 0 <= missed <= flagged and 0 <= flagged - missed <= int(r["any1"])
    if args.data.resolve() == Path(__file__).resolve().parent:
        assert missed == flagged
    if int(r["any1"]):
        print("single-copy list hit", r["split"], r["seed"], r["width"], r["any1"])


def keyed(file, cols, n):
    values = rows(file)
    index = {tuple(row[t] for t in cols.split()): row for row in values}
    assert len(index) == len(values) == n, file
    return index


def rate(r):
    tp, fp = int(r["tp"]), int(r["fp"])
    assert 0 <= tp <= 50 and 0 <= fp <= 3000
    return tp, fp


cross = keyed("cross", "split seed construction score order calibration", 80)
gc = keyed("gc", "split seed score calibration", 40)
paired = keyed("paired", "split seed order", 10)
reversed_rows = keyed("reversed", "split seed construction order", 20)
base = keyed("pretrained", "model split seed order", 16)
cal = keyed("allele_calibration", "split seed score", 10)
ac = keyed("allele_detection", "split seed", 5)
for name, z in [("pretrained", base), ("reversed", reversed_rows)]:
    print(name, "TP/FP", [(k, rate(v)) for k, v in z.items()])
print("Fixed-model comparisons at nominal 1%")
for arm in ("phased", "shuffled"):
    for metric in ("loss", "gain"):
        for calibrate in ("phased", "shuffled"):
            values = []
            for s, i in sorted(runs_b):
                for order in ("2971", "2998"):
                    row = cross[s, i, arm, metric, order, calibrate]
                    assert float(row["auc"]) == float(cross[s, i, arm, metric, "2971", arm]["auc"])
                    if arm == "phased":
                        mode = "matched" if calibrate == arm else "shuffled"
                        assert rate(row) == counts["B", s, i, "150", metric, order, mode]
                row = cross[s, i, arm, metric, "2971", calibrate]
                values.append([*rate(row), float(row["auc"])])
            print(arm, metric, calibrate, "TP, FP, AUROC", [(min(z), max(z)) for z in zip(*values)])


def cdf(k, n, p):
    return sum(
        exp(lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) + j * log(p) + (n - j) * log(1 - p))
        for j in range(k + 1)
    )


def limit(k, n, q):
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if cdf(k, n, mid) > q:
            lo = mid
        else:
            hi = mid
    return 100 * (lo + hi) / 2


def interval(k, n):
    return (
        round(100 * k / n, 2),
        round(limit(k - 1, n, 0.975), 2) if k else 0,
        round(limit(k, n, 0.025), 2) if k < n else 100,
    )


for s, i in sorted(runs_b):
    for k in ("2971", "2998"):
        ds = paired[s, i, k]
        a, b = [rate(cross[s, i, arm, "gain", k, arm]) for arm in ("phased", "shuffled")]
        for metric, delta in [("tpr", (b[0] - a[0]) * 2), ("fpr", (b[1] - a[1]) / 30)]:
            assert isclose(float(ds["d" + metric]), delta, abs_tol=1e-7)
            assert float(ds["lo_" + metric]) <= float(ds["hi_" + metric])
        print(
            s,
            i,
            k,
            "paired changes (pp)",
            *[ds[v] for v in ("dtpr", "lo_tpr", "hi_tpr", "dfpr", "lo_fpr", "hi_fpr")],
        )
        print(
            "  counts and conditional TPR/FPR intervals (%)",
            [(v, interval(v[0], 50), interval(v[1], 3000)) for v in (a, b)],
        )
    for m in ("loss", "gain"):
        cells = [rate(gc[s, i, m, t]) for t in ("full", "rand", "low", "high")]
        assert cells[0] == counts["B", s, i, "150", m, "2971", "matched"]
        print(s, i, m, "GC full/random/lower/upper", cells)
        r = cal[s, i, m]
        assert int(r["single_fp"]) - int(r["multiple_fp"]) == int(r["delta_fp"])
        print("  allele-count FP difference", r["delta_fp"], r["lo_fp"], r["hi_fp"])
    t = ac[s, i]
    assert sum(int(t["ac" + str(j)]) for j in range(1, 6)) == 50
    assert int(t["ac1"]) == int(t["singleton_n"]) == 50 - int(t["multiple_n"])
    assert (
        int(t["singleton_tp"]) + int(t["multiple_tp"])
        == counts["B", s, i, "150", "gain", "2971", "matched"][0]
    )

for n, keys, total in [
    ("ranking", "construction seed tier", 12),
    ("conditional", "construction seed tier", 12),
    ("search", "construction split seed tier", 32),
    ("crossfit", "seed score", 9),
    ("sequence", "construction", 2),
]:
    v = keyed(n, keys, total)
    for k, t in v.items():
        assert all(isfinite(float(x)) for key, x in t.items() if key not in keys.split())
        print(n, k, *[x for key, x in t.items() if key not in keys.split()])
    if n == "search":
        for t in v.values():
            assert int(t["n"]) == 50
            assert 0 <= int(t["randomized"]) <= int(t["randomized_any"]) <= 50
            assert 0 <= int(t["weak_n"]) <= 50

pre = keyed("pretrained_fpr", "model split order", 4)
assert set(pre) == {("B", s, "2971") for s, _ in runs_b} | {("N", "1234", "2971")}
for (m, s, k), row in pre.items():
    n, mf, sf = [int(row[z]) for z in ("n", "matched_fp", "shuffled_fp")]
    assert n == 3000 and 0 <= sf <= n
    assert {rate(v)[1] for (model, split, _, order), v in base.items()
            if (model, split, order) == (m, s, k)} == {mf}
    print("Pretraining FPR %", m, s, round(100 * mf / n, 2), round(100 * sf / n, 2))

pref = keyed("anchor_preference", "split seed tier", 6)
composition = keyed("composition", "split tier", 2)
assert set(composition) == {("1234", "0"), ("1234", "1")}
for (s, tier), row in composition.items():
    n, one, matches, total = [int(row[z]) for z in ("n", "one_variant", "hidden_matches", "hidden_total")]
    # Every anchor is the first hidden position and differs from the reference.
    assert n == 50 and 0 <= one <= n and total == 48 * n
    assert 47 * one <= matches <= 47 * n
    print("One variant / n, reference matches per 48", tier, one, n, matches / n)
    for seed in ("s0", "s1", "s2"):
        cell = pref[s, seed, tier]
        assert int(cell["n"]) == n
        for phase in ("pre", "final"):
            alt, tie, ref = (int(cell[phase + "_" + name]) for name in ("alt", "tie", "ref"))
            assert min(alt, tie, ref) >= 0 and alt + tie + ref == n
            print("ALT > REF, ties, REF > ALT", seed, tier, phase, alt, tie, ref, 100 * alt / n)

w = keyed("within_record", "seed", 1)["s0",]
n, up, ties, down = (int(w[k]) for k in ("n", "increased", "tied", "decreased"))
delta = float(w["median_change_bits_nt"])
assert 0 < n <= 150 and min(up, ties, down) >= 0 and up + ties + down == n and isfinite(delta)
assert (up <= n / 2 or delta > 0) and (down <= n / 2 or delta < 0)
print("Same sequence at both doses: up, tied, down, median change (bits/nt)", up, ties, down, delta)

order = keyed("rank_order", "split seed fold", 15)
for seed in ("s0", "s1", "s2"):
    diff = [order["1234", seed, str(f)] for f in range(5)]
    assert all(int(z["n"]) == 610 and 0 <= int(z["changed"]) <= 610 for z in diff)
    print("Held-out rank changes per fold", seed, [int(z["changed"]) for z in diff])
def key(row):
    return row["split"], row["seed"]


gc_fp = {(key(x), x["score"], x["calibration"]): int(x["fp"]) for x in rows("gc")}
null = rows("gc_null")
assert len({(key(x), x["score"]) for x in null}) == len(null) == 10
for x in null:
    k, m = key(x), x["score"]
    assert int(x["draws"]) == 4000 and 0 <= float(x["abs_gap_p95"]) <= 3000
    assert gc_fp[k, m, "high"] - gc_fp[k, m, "low"] == int(x["fp_high_minus_low"])
for m in ("loss", "gain"):
    print(m, "absolute GC gap above random p95",
          sum(abs(int(x["fp_high_minus_low"])) > float(x["abs_gap_p95"])
              for x in null if x["score"] == m))
joint = rows("joint_order")
assert len({(key(x), x["fold"]) for x in joint}) == len(joint) == 15
assert all(x["n"] == "2610" and 0 <= int(x["changed"]) <= 2610
           and 0 <= int(x["decisions_changed"]) <= 610 for x in joint)
print("Joint rankings and flags changed by fold", [(x["changed"], x["decisions_changed"]) for x in joint])
if args.data.resolve() == Path(__file__).resolve().parent:
    assert all(x["changed"] == x["decisions_changed"] == "0" for x in joint)
hidden = rows("hidden_composition")
assert len(hidden) == 2 and {x["tier"] for x in hidden} == {"0", "1"}
assert all(int(x["anchor_only_hidden"]) == 46 and int(x["n"]) == 50 for x in hidden)
overlap = rows("beam_overlap")
assert len({key(x) for x in overlap}) == len(overlap) == 5
for x in overlap:
    a, b, both, union, detected = [int(x[f]) for f in ("any4", "any16", "both", "union", "detected_in_union")]
    assert [a, b] == [int(next(t["any1"] for t in beams if key(t) == key(x) and t["width"] == w))
                      for w in ("4", "16")]
    assert 0 <= both <= min(a, b) and a + b - both == union <= 50 and 0 <= detected <= union
print("Single-copy union and detected overlap", [(x["union"], x["detected_in_union"]) for x in overlap])
# The base release is independently reproducible before the transfer stages.
if not args.base_only:
    transfer, pop = rows("transfer"), rows("population")
    assert len(transfer) == len(pop) == 120
    idx = {(x["model"],x["seed"],x["epoch"],x["train_test"],x["calibration"],
            x["score"],x["rank_from_top"]):(int(x["tp"]),int(x["fp"])) for x in transfer}
    seeds = ("s0","s1","s2")
    conditions = [(m,e,"phased","chr22") for m in "BN" for e in ("15","30","50")]
    conditions += [("B","150","phased","chr21"),("N","50","phased","chr21"),
                   ("N","50","shuffled","chr22"),("N","50","shuffled","shuffled")]
    assert set(idx)=={(m,s,e,t,c,l,k) for m,e,t,c in conditions for s in seeds
                      for l in ("gain","loss") for k in ("30","3")}
    for key_, pair in idx.items():
        assert 0<=pair[0]<=50 and 0<=pair[1]<=3000
        if key_[-1]=="3":
            assert all(a<=b for a,b in zip(pair,idx[key_[:-1]+("30",)]))
    overlap=0
    for row in scores:
        if row["split"]!="1234" or row["calibration"]!="matched":
            continue
        k = (row["model"],row["seed"],row["epoch"],"phased","chr22",
             row["score"],str(3001-int(row["order"])))
        if row["epoch"] in ("15","30","50"):
            overlap+=1
            assert idx[k]==(int(row["tp"]),int(row["fp"]))
    assert overlap==36
    groups=("AFR","AMR","EAS","EUR","SAS")
    assert {(x["seed"],x["score"],x["target"],x["source"]) for x in pop}=={
        (s,l,a,b) for s in seeds for l in ("gain","loss") for a in groups for b in groups if a!=b}
    limits=rows("paired_limits")
    assert len(limits)==9 and {(q["model"],q["seed"],q["endpoint"]) for q in limits}=={
        (m,s,t) for m,t in [("B","fp"),("N","fp"),("N","tp")] for s in seeds}
    for q in limits:
        m,s=q["model"],q["seed"]
        e="150" if m=="B" else "50"
        fp=q["endpoint"]=="fp"
        t,c=("phased","chr21") if fp else ("shuffled","shuffled")
        a=counts[m,"1234",s,e,"gain","2971","matched"][int(fp)]
        b=idx[m,s,e,t,c,"gain","30"][int(fp)]
        assert (a,b)==(int(q["baseline"]),int(q["alternative"]))
        assert abs(float(q["delta_pp"])-(b-a)*100/(3000 if fp else 50))<0.000051
        assert -100<=float(q["lo_pp"])<=float(q["hi_pp"])<=100
    assert all(0<=float(x["other_fp"])<=int(x["n_test"]) and 0<=float(x["same_fp"])<=int(x["n_test"])
               and 200<=int(x["n_cal"])<=3000 and float(x["q025_pp"])<=float(x["q50_pp"])<=float(x["q975_pp"])
               for x in pop)
    print("PASS: 27 aggregate tables, 716 rows including transfer checks.")
else:
    print("Base only: 24 tables, 467 rows. Run transfer stages before drawing.")
