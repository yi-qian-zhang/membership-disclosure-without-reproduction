"""Summarize complete pairs only, with raw counts in seed order and no individual records."""

import csv
import json
import os
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

R = Path(os.environ.get("COMMON_INPUT", Path(__file__).resolve().parent / "aggregates"))
arms = ("phased", "dinuc", "shuffle")
models = ("B", "N")
pairs = list(product(("19", "21"), "012"))


def load(name):
    with (R / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def summary():
    support = load("support")
    print("Joint spread minima", [round(float(q["min_spread"]), 4) for q in support])
    joint = {(x["chrom"], x["seed"]) for x in support if x["available"] == "1"}
    traj = load("trajectory")
    records = {
        (
            q["chrom"],
            q["seed"],
            q["model"],
            q["train_test"],
            q["epoch"],
            q["calibration"],
            q["score"],
        ): q
        for q in traj
    }
    assert len(records) == len(traj) == 1512
    sel = load("selected")
    for q in sel:
        ix = (q["chrom"], q["seed"], q["model"], q["train_test"])
        pts = [
            p
            for k, p in records.items()
            if k[:4] == ix and k[-2:] == (ix[3], q["score"])
        ]
        assert len(pts) == 7
        raw = records[ix + (q["epoch"], ix[3], q["score"])]
        assert all(raw[key] == q[key] for key in ("tp", "fp", "dev_mcc"))
        if q["rule"] in ("10", "5"):
            limit = min(float(t["bits"]) for t in pts) * (1 + int(q["rule"]) / 100)
            assert int(q["epoch"]) == max(
                int(t["epoch"]) for t in pts if float(t["bits"]) <= limit
            )
    for m in models:
        for rule in ("epoch50", "10", "5", "joint"):
            keys = [p for p in pairs if rule != "joint" or p in joint]
            if not keys:
                continue
            a = [
                q
                for q in sel
                if q["rule"] == rule and q["model"] == m and q["score"] == "gain"
            ]
            print(m, rule, "epochs", dict(Counter(x["epoch"] for x in a)))
            for arm in arms:
                v = [q for q in a if q["train_test"] == arm]
                assert [(q["chrom"], q["seed"]) for q in v] == keys
                print(
                    arm,
                    [int(t["tp"]) for t in v],
                    "FP",
                    [int(t["fp"]) for t in v],
                    "mean MCC",
                    round(mean(float(t["test_mcc"]) for t in v), 4),
                )
            for metric in ("gain", "loss"):

                def counts(a, b, f):
                    return [int(records[k + (m, a, "50", b, metric)][f]) for k in keys]

                if rule == "epoch50":
                    print(
                        metric, "P fixed, FP", [counts("phased", b, "fp") for b in arms]
                    )
                    print(
                        metric, "P fixed, TP", [counts("phased", b, "tp") for b in arms]
                    )
                for arm in ("dinuc", "shuffle"):
                    delta = [
                        int(q["delta_tp"])
                        for q in load("contrasts")
                        if q["rule"] == rule
                        and q["model"] == m
                        and q["score"] == metric
                        and q["contrast"] == arm + "-phased"
                    ]
                    assert len(delta) == len(keys)
                    print(
                        metric,
                        arm,
                        "delta TP",
                        delta,
                        "mean pp",
                        round(2 * mean(delta), 2),
                    )


def population():
    pop = json.loads((R / "population_summary.json").read_text())
    assert len(pop) == 12 and all(len(x) == 25 for x in pop.values())
    for m, score in product(models, ("gain", "loss")):
        groups = {}
        crosses = 0
        for seed in "012":
            for t in pop[m + seed + "_" + score]:
                if t["source"] == t["target"]:
                    continue
                groups.setdefault(t["source"] + "->" + t["target"], []).append(
                    t["delta_pp"][0]
                )
                crosses += t["delta_pp"][1] <= 0 <= t["delta_pp"][3]
        assert len(groups) == 20 and all(len(x) == 3 for x in groups.values())
        order = sorted((round(mean(v), 4), k) for k, v in groups.items())
        print(
            m,
            score,
            "positive",
            sum(x > 0 for x, k in order),
            "range",
            order[0],
            order[-1],
            "covers zero",
            crosses,
        )


def verify_pairs():

    s = load("selected")
    t = load("trajectory")
    idx = {
        (x["model"], x["chrom"], x["seed"], x["train_test"], x["rule"], x["score"]): x
        for x in s
    }
    assert len(idx) == len(s)
    for x in load("contrasts"):
        k = x["model"], x["chrom"], x["seed"]
        l, h = [idx[k + (z, x["rule"], x["score"])] for z in x["contrast"].split("-")]
        for m in ("tp", "fp"):
            assert int(l[m]) - int(h[m]) == int(x["delta_" + m])
    for c, i in pairs:
        z = [
            x
            for x in s
            if x["chrom"] == c
            and x["seed"] == i
            and x["rule"] == "joint"
            and x["score"] == "gain"
        ]
        if not z:
            continue
        print(
            c,
            i,
            *[
                round(max(float(x[j]) for x in z) - min(float(x[j]) for x in z), 5)
                for j in ("dev_mcc", "test_mcc")
            ],
        )
        assert len(z) == 6
        dev = [float(x["dev_mcc"]) for x in z]
        assert max(dev) - min(dev) <= 0.02
        assert max(float(x["loss_increase"]) for x in z) <= 0.10
    for m in "BN":
        for rule in ["epoch50", "joint", "5"]:
            z = [
                x
                for x in s
                if x["rule"] == rule and x["score"] == "gain" and x["model"] == m
            ]
            if not z:
                continue
            print(
                m,
                rule,
                [
                    [
                        round(
                            mean(int(x[key]) for x in z if x["train_test"] == a1)
                            / denom
                            * 100,
                            3,
                        )
                        for a1 in arms
                    ]
                    for key, denom in [("tp", 50), ("fp", 3000)]
                ],
            )
            for score in ["gain", "loss"]:

                def fp(c):
                    return [
                        int(x["fp"])
                        for x in t
                        if x["train_test"] == "phased"
                        and x["calibration"] == c
                        and x["score"] == score
                        and x["model"] == m
                        and x["epoch"]
                        == idx[m, x["chrom"], x["seed"], "phased", rule, score]["epoch"]
                    ]

                print(
                    score,
                    [round(mean(fp(b)) / 30, 3) for b in arms],
                    sum(y > x for x, y in zip(fp("phased"), fp("dinuc"))),
                )
    print(set(x["test_n"] for x in s))


if __name__ == "__main__":
    population()
    summary()
    verify_pairs()
