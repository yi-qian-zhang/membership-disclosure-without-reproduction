"""Validate the aggregate release and export the numerical tables."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "neighbors"


def table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def load(name):
    return json.loads((BASE / (name + ".json")).read_bytes())


def close(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-9), (a, b)


def cell(row):
    return tuple(
        row[k]
        for k in (
            "chrom",
            "seed",
            "model",
            "train_test",
            "epoch",
            "calibration",
            "score",
        )
    )


def common():
    summary = load("summary")
    trajectory = table(BASE / "trajectory.csv")
    selected = table(BASE / "selected.csv")
    pairs = table(BASE / "paired.csv")
    old = table(ROOT / "common" / "aggregates" / "trajectory.csv")
    lookup = {(cell(r), r["policy"]): r for r in trajectory}
    assert len(lookup) == len(trajectory) == len(selected) == 15120
    gold = {cell(r): (r["tp"], r["fp"]) for r in old}
    assert len(gold) == len(old) == 1512
    assert gold == {
        cell(r): (r["tp"], r["fp"]) for r in trajectory if r["policy"] == "raw"
    }
    counts = load("utility_counts")
    for name, rec in counts.items():
        assert summary["kept"][name] == rec["kept"]
    for r in trajectory:
        n = int(r["n_cal"])
        assert int(r["k"]) == n + 1 - (n + 1) // 100
        for metric, denom in [("tp", "n_member"), ("fp", "n_test")]:
            close(100 * int(r[metric]) / int(r[denom]), r[metric + "r_pct"])

    def picked_key(r):
        return tuple(r[k] for k in ("chrom", "seed", "rule", "policy"))

    rates = defaultdict(dict)
    for r in selected:
        rule = r["rule"]
        e = 50
        if rule != "epoch50":
            screen, budget = rule.split("_")
            choices = summary["selection"][r["chrom"] + "_" + r["seed"]]
            e = choices[screen][budget][r["model"] + "_" + r["train_test"]]
        assert e == int(r["epoch"])
        assert r == dict(lookup[cell(r), r["policy"]], rule=rule)
        if r["train_test"] == "phased":
            rates[picked_key(r)][r["model"], r["score"], r["calibration"]] = r
    groups = defaultdict(list)
    assert len(pairs) == len({(*picked_key(r), r["calibration"]) for r in pairs}) == 840
    for p in pairs:
        panel = rates[picked_key(p)]
        assert len(panel) == 12
        diff = {}
        for m in "BN":
            for score in ("gain", "loss"):
                a = panel[m, score, "phased"]
                b = panel[m, score, p["calibration"]]
                assert a["epoch"] == b["epoch"] == p[m + "_epoch"]
                assert a["n_test"] == b["n_test"]
                for metric in ("tpr", "fpr"):
                    v = float(b[metric + "_pct"]) - float(a[metric + "_pct"])
                    close(v, p[f"{m}_{score}_{metric}_pp"])
                    diff[m, score, metric] = v
        gain = diff["N", "gain", "fpr"] - diff["B", "gain", "fpr"]
        loss = diff["B", "loss", "fpr"] - diff["N", "loss", "fpr"]
        close(gain, p["gain_N_minus_B_pp"])
        close(loss, p["loss_B_minus_N_pp"])
        assert int(p["fpr_reversal"]) == int(gain > 0 and loss > 0)
        if p["calibration"] == "dinuc":
            groups[p["rule"], p["policy"]].append(int(p["fpr_reversal"]))
    assert len(groups) == 70 and all(len(g) == 6 for g in groups.values())
    print(
        "Original count pairs",
        len(gold),
        "paired contrasts",
        len(pairs),
        "dinucleotide settings with 6/6 FPR reversals",
        sum(sum(g) == 6 for g in groups.values()),
    )

    # Keep the utility screen distinct from the nonmember filtering policy.
    for screen, policy in [
        ("original", "raw"),
        ("clean", "raw"),
        ("clean", "blast95"),
        ("clean", "blast95_all_arms"),
        ("loose90", "blast90"),
    ]:
        for rule in ("5", "joint"):
            totals = defaultdict(int)
            reverse = []
            for pair, settings in summary["selection"].items():
                chrom, seed = pair.split("_")
                delta = {}
                for model in "BN":
                    for arm in ("phased", "dinuc"):
                        ep = str(settings[screen][rule][model + "_" + arm])
                        key = chrom, seed, model, arm, ep, arm, "gain"
                        row = lookup[key, policy]
                        assert int(row["n_member"]) == 50
                        totals[model + "_" + arm] += int(row["tp"])
                    e = str(settings[screen][rule][model + "_phased"])
                    for score in ("gain", "loss"):
                        a, b = [
                            lookup[
                                (chrom, seed, model, "phased", e, cal, score), policy
                            ]
                            for cal in ("phased", "dinuc")
                        ]
                        delta[model, score] = float(b["fpr_pct"]) - float(a["fpr_pct"])
                reverse.append(
                    delta["N", "gain"] > delta["B", "gain"]
                    and delta["N", "loss"] < delta["B", "loss"]
                )
            print(
                screen,
                policy,
                rule,
                "FPR reversals",
                sum(reverse),
                "TP/300",
                dict(totals),
            )


def intervention():
    contrast = load("contrast")
    cuts = load("thresholds")["counts"]
    calib = load("calib")
    fit = contrast["fits"]
    assert len(cuts) == 18
    for r in cuts:
        seed, score, arm = r["seed"], r["score"], r["arm"]
        assert r["ties_at_cut"] >= 1
        for policy, threshold in [("refit", arm), ("fixed_original", "original")]:
            x = fit[f"{seed}_{score}_{policy}_{arm}"]
            y = r[threshold + "_threshold"]
            assert (x["tp"], x["fp"]) == (y["tp"], y["fp"])
            g = x["groups"]
            assert y["removed_one"] + y["persistent_one"] == g["one"]["fp"]
            assert y["distant"] == g["far"]["fp"]
            assert y["removed_one"] == g["removed_one"]["fp"]
            assert sum(r["cal_top30"].values()) == 30
            if arm == "original":
                base = calib["strata"][f"1234_B{seed}_{score}"]["raw"]
                assert (x["tp"], x["fp"]) == (base["tp"], base["fp"])
    for key, estimates in contrast["paired"].items():
        prefix, group = split_contrast(key)
        values = []
        for i, individual in enumerate(estimates["seed"]):
            a, b = [
                fit[f"{i}_{prefix}_{arm}"]["groups"][group] for arm in ("sham", "near")
            ]
            assert a["test_n"] == b["test_n"]
            diff = 100 * (b["fp"] - a["fp"]) / a["test_n"]
            close(diff, individual["diff_pp"])
            values.append(diff)
        close(mean(values), estimates["mean"]["diff_pp"])
    print(
        "Reconciled threshold exchanges",
        len(cuts),
        "paired intervention outcomes",
        len(contrast["paired"]),
    )


def split_contrast(key):
    for policy in ("refit", "fixed_original"):
        head, sep, group = key.partition("_" + policy + "_")
        if sep:
            return head + "_" + policy, group
    raise ValueError(key)


def write(out, name, header, records):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        csv.writer(f, lineterminator="\n").writerows([header.split(), *records])
    print(name, len(records), "rows")


def schematic(out):
    # Numeric labels only. The illustration itself is an editable author asset.
    from .draw_current import Inputs, recovery

    vals = recovery(
        Inputs(
            ROOT, ROOT / "common/aggregates", ROOT.parent / "results/figure_data.csv"
        )
    )
    cells = [
        r
        for r in table(ROOT / "replications.csv")
        if (r["chr"], r["model"], r["seed"], r["epoch"]) == ("19", "B", "0", "150")
    ]
    assert {
        (r["train_test"], r["calibration"]): (int(r["gain_tp"]), int(r["gain_fp"]))
        for r in cells
    } == {
        ("phased", "phased"): (21, 30),
        ("phased", "shuffle"): (48, 585),
        ("shuffle", "phased"): (38, 0),
        ("shuffle", "shuffle"): (48, 36),
    }
    write(
        out,
        "figure1c",
        "fit_test calibration tp fp",
        [
            [r[k] for k in ("train_test", "calibration", "gain_tp", "gain_fp")]
            for r in cells
        ],
    )
    write(
        out,
        "figure1d",
        "width aligned_steps own_pct fresh_pct",
        [[k, 48 // k, mean(vals["train", k]), mean(vals["fresh", k])] for k in (2, 6)],
    )


def main_tables(out):
    rows = []
    for r in table(ROOT / "scores.csv"):
        if (r["order"], r["calibration"]) != ("2971", "matched"):
            continue
        if r["epoch"] == {"B": "150", "N": "50"}.get(r["model"]):
            rows.append([r[k] for k in ["model", "split", "seed", "score", "tp", "fp"]])
    assert len(rows) == 16
    for split in (1234, 2345, 3456):
        seq = json.loads((ROOT / "audit_1229" / f"tail_22_{split}.json").read_bytes())
        for protocol, cells in seq["results"]["sequence"].items():
            r = cells["2971"]
            rows.append(["ridge", split, "NA", protocol, r["tp"], r["fp"]])
    write(out, "table1", "method split seed score_or_protocol tp fp", rows)
    selected = table(BASE / "selected.csv")
    rows = []
    for rule in ["original_5", "original_joint"]:
        for m in "BN":
            for arm, cal in [
                ("phased", "phased"),
                ("phased", "dinuc"),
                ("dinuc", "dinuc"),
            ]:
                rates = []
                for score in ["gain", "loss"]:
                    six = [
                        r
                        for r in selected
                        if (
                            r["rule"],
                            r["policy"],
                            r["model"],
                            r["train_test"],
                            r["calibration"],
                            r["score"],
                        )
                        == (rule, "raw", m, arm, cal, score)
                    ]
                    assert len(six) == 6
                    epochs = sorted({int(r["epoch"]) for r in six})
                    for num, den, d in [("tp", "n_member", 1), ("fp", "n_test", 2)]:
                        rates.append(
                            round(mean(100 * int(r[num]) / int(r[den]) for r in six), d)
                        )
                rows.append([rule, m, arm, cal, "/".join(map(str, epochs)), *rates])
    write(
        out,
        "table2",
        "selection model train_test cal epochs gain_tpr gain_fpr loss_tpr loss_fpr",
        rows,
    )


def screening(out):
    sc = load("summary")["selection"]
    util = load("selected_utility")
    for rule in ("5", "joint"):
        diffs = []
        changed = 0
        for model, values in util["clean"][rule].items():
            for pair, v in values.items():
                old = util["original"][rule][model][pair]
                changed += v["epoch"] != old["epoch"]
                diffs.append(abs(v["test_mcc"] - old["test_mcc"]))
        assert len(diffs) == 36 and changed == {"5": 4, "joint": 0}[rule]
        print(
            "Changed checkpoints, mean absolute MCC change", rule, changed, mean(diffs)
        )
    for policy, epochs in load("summary")["chr22"].items():
        for e in ("15", "150"):
            print(
                "chr22 medians",
                policy,
                e,
                *(
                    round(median(r[k] for r in epochs[e].values()), 4)
                    for k in ("bits", "test_mcc")
                ),
            )
    traj = {(cell(r), r["policy"]): r for r in table(BASE / "trajectory.csv")}
    rows = []
    for rule, policy in [
        ("epoch50", "raw"),
        ("epoch50", "blast95"),
        ("clean_5", "blast95"),
        ("clean_joint", "blast95"),
        ("clean_5", "blast95_paired"),
        ("loose90_5", "blast90"),
        ("loose90_joint", "blast90"),
    ]:
        pairs = []
        for pair, setting in sc.items():
            chrom, seed = pair.split("_")
            delta = []
            for score in ("gain", "loss"):
                for m in "BN":
                    epoch = "50"
                    if rule != "epoch50":
                        screen, budget = rule.split("_")
                        epoch = str(setting[screen][budget][m + "_phased"])
                    ph, sh = [
                        traj[(chrom, seed, m, "phased", epoch, cal, score), policy]
                        for cal in ("phased", "dinuc")
                    ]
                    assert ph["n_test"] == sh["n_test"]
                    delta.append(
                        100 * (int(sh["fp"]) - int(ph["fp"])) / int(ph["n_test"])
                    )
            pairs.append(delta)
        reversals = sum(b < n and l > t for b, n, l, t in pairs)
        assert len(pairs) == reversals == 6
        rows.append(
            [rule, policy, *[round(mean(x), 2) for x in zip(*pairs)], reversals]
        )
    write(out, "S35", "rule panel gain_B gain_N loss_B loss_N reversals", rows)


def transfer(out):
    z = load("calib")
    bins = ("one", "two_four", "five_nine", "ten_plus")
    assert list(z["external_d1"].values()) == [0] * 4
    rows = []
    for model in "BN":
        v = z["transfer"]["results"][model + "_gain"]
        assert len(v["cells"]) == 12
        for policy, stats in v["mean"].items():
            for key, x in stats.items():
                close(x, mean(c["metrics"][policy][key] for c in v["cells"]))
            rows.append([model, policy, stats["tp"], stats["fpr_pct"], stats["mae_pp"]])
        hits = []
        for s in range(3):
            g = z["strata"][f"1234_{model}{s}_gain"]
            assert sum(g["groups"][k]["n_test"] for k in bins) == 3000
            counts = [g["groups"][k]["fp"] for k in bins]
            assert sum(counts) == g["raw"]["fp"]
            hits.append(counts)
        print(model, "FP by distance", list(map(sum, zip(*hits))))
    write(out, "transfer", "model panel mean_tp fpr_pct mae_pp", rows)
    assert len(rows) == 10
    for r in load("continuous"):
        _, n, _ = r["n"]
        diff = mean(
            100 * (b[1] - a[1]) / n for a, b in r["per_seed_local_external_tp_fp"]
        )
        close(diff, r["external_minus_local_pp"][1])
        print("Continuous", r["policy"], diff, r["ci95_delta_pp"][1])
    rows = []
    deleted = load("equal_size")
    assert deleted["random_draws"] == 5000
    for model in "BN":
        for seed in range(3):
            v = z["strata"][f"1234_{model}{seed}_gain"]
            d = deleted["results"][f"{model}{seed}_gain"]
            assert v["raw"]["fp"] == d["original"]["fp"]
            rows.extend(
                [
                    [model, seed, "raw", 3000, 3000, v["raw"]["fp"]],
                    [model, seed, "remove_one", 2919, 3000, d["targeted"]["fp"]],
                ]
            )
            if model == "B":
                assert d["random"]["fp"]["at_least_target"] == 0
                for policy, x in v["filtered"].items():
                    rows.append([model, seed, policy, x["n_cal"], x["n_test"], x["fp"]])
    assert len(rows) == 21
    write(out, "S36", "model seed screen n_cal n_test fp", rows)


def replacement(out):
    x = load("contrast")
    rows = []
    for group in ("one", "far", "all"):
        for score in ("gain", "loss"):
            v = x["paired"][f"{score}_refit_{group}"]["mean"]
            rows.append(
                [
                    group,
                    score,
                    round(v["diff_pp"], 2),
                    *[round(t, 2) for t in v["ci95"]],
                ]
            )
    write(out, "S37", "original_group score delta_pp saved_lower saved_upper", rows)
    for policy in ("refit", "fixed_original"):
        for arm in ("sham", "near"):
            f = [x["fits"][f"{s}_gain_{policy}_{arm}"] for s in range(3)]
            print(
                policy,
                arm,
                "mean TP, FP",
                mean(r["tp"] for r in f),
                mean(r["fp"] for r in f),
            )
    shared = load("heldout")["fits"]
    print(
        "Shared loss",
        *[
            mean(shared[f"{arm}{s}"]["150"]["shared"] for s in range(3))
            for arm in ("sham", "near")
        ],
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reproduced/tables"))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    common()
    intervention()
    schematic(out)
    main_tables(out)
    screening(out)
    transfer(out)
    replacement(out)
    print(
        "Intervals and resampling summaries are saved aggregates. No individual scores are loaded."
    )
