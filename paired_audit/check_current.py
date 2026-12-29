"""Check aggregate results against the paper, including on a local replay.

This comparison expects the published values. A new fit can differ. Use
draw_current with the same paths to plot its measurements independently.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from math import isclose, sqrt
from statistics import mean, median

from . import audit_gc_1229 as gc
from . import audit_halves_1229 as halves
from .draw_current import calibration, common, continuous_changes, parse_inputs, recovery, rows


def report(tables, name):
    return json.loads((tables / "audit_1229" / (name + ".json")).read_text(encoding="utf-8"))


def headline(tables):
    """Check the same five chr22 fits in detection and both beam lists."""
    def key(r):
        return r["split"], r["seed"]

    scores = [r for r in rows(tables / "scores.csv")
              if (r["model"], r["epoch"], r["score"], r["order"], r["calibration"])
              == ("B", "150", "gain", "2971", "matched")]
    runs = [("1234", "s0"), ("1234", "s1"), ("1234", "s2"), ("2345", "s0"), ("3456", "s0")]
    assert sorted(map(key, scores)) == runs
    tp = {key(r): int(r["tp"]) for r in scores}
    assert [tp[k] for k in runs] == [24, 24, 23, 23, 26] and median(tp.values()) == 24
    beams = [r for r in rows(tables / "beam.csv") if r["width"] in ("4", "16")]
    overlap = rows(tables / "beam_overlap.csv")
    assert sorted(map(key, overlap)) == runs
    assert len(beams) == 10
    hits = {(key(r), r["width"]): int(r["any1"]) for r in beams}
    assert all(int(r["missed1"]) == tp[key(r)] and int(r["top1"]) == 0 for r in beams)
    for r in overlap:
        k = key(r)
        a, b = hits[k, "4"], hits[k, "16"]
        assert (a, b) == (int(r["any4"]), int(r["any16"]))
        assert int(r["n"]) == 50 and int(r["detected_in_union"]) == 0
        assert a == b == int(r["both"]) == int(r["union"]) == int(k == ("2345", "s0"))
    print("chr22 single-copy TP across five fits:", [tp[k] for k in runs],
          "median", median(tp.values()), "beam union", sum(int(r["union"]) for r in overlap),
          "detected", sum(int(r["detected_in_union"]) for r in overlap))

    example = {(r["train_test"], r["calibration"]): (int(r["gain_tp"]), int(r["gain_fp"]))
               for r in rows(tables / "replications.csv")
               if (r["chr"], r["model"], r["seed"], r["epoch"]) == ("19", "B", "0", "150")}
    assert example["phased", "phased"] == (21, 30)
    assert example["phased", "shuffle"] == (48, 585)
    assert example["shuffle", "shuffle"] == (48, 36)
    nt = {(r["chr"], r["seed"], r["calibration"]): (int(r["gain_tp"]), int(r["gain_fp"]))
          for r in rows(tables / "replications.csv")
          if (r["model"], r["epoch"], r["train_test"]) == ("N", "50", "phased")}
    assert nt["19", "0", "phased"] == (3, 21) and nt["19", "0", "shuffle"] == (24, 989)
    for chrom in ("19", "21"):
        assert sorted(nt[chrom, k, "phased"][0] for k in "012") == [2, 3, 3]
    print("Verified chr19 threshold examples and NT reference-gain detections on chr19/21.")


def epoch50(inputs):
    """Compare both Figure 2 metrics for six pairs per model and score."""
    data = common(inputs)
    # Total FP and TP over the six fits. Phased is shared between panels.
    conditions = ((0, "phased"), (0, "dinuc"), (0, "shuffle"), (1, "dinuc"), (1, "shuffle"))
    totals = {
        ("B", "gain"): [(165, 30), (1620, 135), (1917, 159), (128, 108), (190, 193)],
        ("N", "gain"): [(142, 18), (4664, 110), (4852, 115), (145, 14), (199, 28)],
        ("B", "loss"): [(143, 14), (6924, 204), (8009, 235), (172, 76), (194, 162)],
        ("N", "loss"): [(148, 15), (5339, 123), (6465, 139), (170, 8), (162, 21)],
    }
    for (model, score), expected in totals.items():
        assert data[0, model, "phased", score] == data[1, model, "phased", score]
        rates = []
        for (panel, arm), (fp, tp) in zip(conditions, expected):
            fpr, tpr = map(mean, zip(*data[panel, model, arm, score].values()))
            assert isclose(fpr, fp / 180) and isclose(tpr, tp / 3), (model, score, panel, arm, fpr, tpr)
            rates.append(f"{fpr:.2f}%")
        print(model, score, "epoch 50, fixed phased tests, FPR (phased/dinuc/shuffle):", *rates[:3])


def checkpoints(records):
    """Replay selection from loss and development MCC alone for one chromosome and seed."""
    epochs = (5, 10, 15, 20, 30, 40, 50)
    fits = list(product("BN", ("phased", "dinuc", "shuffle")))
    minima, early, eligible = {}, {}, []
    for fit in fits:
        table = {e: records[fit, e, fit[1], "gain"] for e in epochs}
        bits = {e: float(r["bits"]) for e, r in table.items()}
        minima[fit] = min(bits.values())
        assert 0 < minima[fit] < float("inf")
        early[fit] = max(e for e in epochs if bits[e] <= 1.05 * minima[fit])
        eligible.append([(e, float(table[e]["dev_mcc"])) for e in epochs
                         if bits[e] <= 1.10 * minima[fit]])
    # Same tie breaks as common.select, without importing its private workspace.
    best = None
    for option in product(*eligible):
        chosen, mcc = zip(*option)
        spread = max(mcc) - min(mcc)
        key = (sum(chosen), -spread, chosen)
        if spread <= .02 and (best is None or key > best):
            best = key
    assert best is not None
    return minima, {"epoch50": dict.fromkeys(fits, 50), "joint": dict(zip(fits, best[2])), "5": early}


def paired_changes(folder):
    """Pair calibration shifts at each selected phased fit across both scores."""
    trajectory = defaultdict(dict)
    for r in rows(folder / "trajectory.csv"):
        subset = trajectory[r["chrom"], r["seed"]]
        key = (r["model"], r["train_test"]), int(r["epoch"]), r["calibration"], r["score"]
        assert key not in subset, key
        subset[key] = r
    selected = {}
    for r in rows(folder / "selected.csv"):
        key = (r["chrom"], r["seed"]), (r["model"], r["train_test"]), r["rule"], r["score"]
        assert key not in selected, key
        selected[key] = r
    pairs = list(product(("19", "21"), "012"))
    assert set(trajectory) == set(pairs) and len(selected) == 288
    epochs, costs = defaultdict(list), defaultdict(list)
    shifts, early, detections = defaultdict(list), defaultdict(list), defaultdict(list)
    for pair in pairs:
        table = trajectory[pair]
        assert len(table) == 6 * 7 * 3 * 2
        minima, choices = checkpoints(table)
        for rule, choice in choices.items():
            for fit, epoch in choice.items():
                model, arm = fit
                measured = table[fit, epoch, arm, "gain"]
                excess = float(measured["bits"]) / minima[fit] - 1
                if arm == "phased":
                    epochs[rule, model].append(epoch)
                    costs[rule, model].append(100 * excess)
                for score in ("gain", "loss"):
                    sel = selected[pair, fit, rule, score]
                    local = table[fit, epoch, arm, score]
                    assert int(sel["epoch"]) == epoch and isclose(float(sel["loss_increase"]), excess)
                    assert all(sel[k] == local[k] for k in ("tp", "fp", "dev_mcc"))
                    if arm == "phased":
                        fp = int(local["fp"])
                        other = int(table[fit, epoch, "dinuc", score]["fp"])
                        shifts[rule, score, model].append(other - fp)
                        detections[rule, score, model].append(
                            int(table[fit, epoch, "dinuc", score]["tp"]) - int(local["tp"]))
                        if rule == "5" and score == "gain":
                            early[model].append((fp, other))
    for model, expected in (("B", [0.96, 10.36]), ("N", [0.69, 31.24])):
        rates = [round(mean(col) / 30, 2) for col in zip(*early[model])]
        assert rates == expected
        print(model, "5% rule, reference gain FPR (phased/dinuc), %:", *rates)
    # All rules reuse the same six pairs. Report excess over the seven-epoch minimum.
    reference = {
        "epoch50": ([50] * 6, [50] * 6, [8.08, 25.12], [37.67, 28.84]),
        "joint": ([40] * 3 + [50] * 3, [30] * 6, [8.35, 27.87], [38.19, 31.01]),
        "5": ([30] * 6, [20] * 6, [9.40, 30.55], [39.15, 33.41]),
    }
    # Sum of additional detections across six panels of 50 in each column.
    expected_tp = {
        "epoch50": {"gain": [105, 92], "loss": [190, 108]},
        "joint": {"gain": [98, 101], "loss": [183, 107]},
        "5": {"gain": [64, 97], "loss": [149, 105]},
    }
    for rule, (ep_b, ep_n, gain, loss) in reference.items():
        for model, expected in (("B", ep_b), ("N", ep_n)):
            assert epochs[rule, model] == expected
            values = costs[rule, model]
            print(rule, model, "phased epochs", epochs[rule, model],
                  f"excess loss {min(values):.2f}% to {max(values):.2f}%")
        for score, expected in (("gain", gain), ("loss", loss)):
            b, n = (shifts[rule, score, m] for m in "BN")
            assert len(b) == len(n) == 6
            small, large = (b, n) if score == "gain" else (n, b)
            assert all(0 < x < y for x, y in zip(small, large)), (rule, score, b, n)
            observed = [round(mean(delta) / 30, 2) for delta in (b, n)]
            assert observed == expected, (rule, score, observed)
            print(rule, score, "paired mean FPR increase (B, N), pp:", *(f"{v:.2f}" for v in observed))
            totals = [sum(detections[rule, score, model]) for model in "BN"]
            assert totals == expected_tp[rule][score], (rule, score, totals)
            print(rule, score, "paired mean TPR increase (B, N), pp:", *(f"{n/3:.2f}" for n in totals))


def sequence_tail(tables):
    """Check the five panel exports at both thresholds, without loading any sequences."""
    # Rows follow sequence then sequence + AC, each with auxiliary then crossfit.
    # Each tuple holds TP, FP at rank 2971 followed by TP, FP at rank 2998.
    reference = {
        (19, 1234): [(1, 23, 0, 4), (1, 24, 0, 2), (1, 22, 0, 4), (1, 28, 1, 2)],
        (21, 1234): [(1, 26, 0, 1), (2, 29, 0, 1), (1, 26, 0, 1), (1, 37, 0, 3)],
        (22, 1234): [(1, 36, 0, 3), (0, 24, 0, 2), (1, 27, 0, 4), (0, 17, 0, 2)],
        (22, 2345): [(0, 30, 0, 2), (0, 35, 0, 0), (2, 31, 0, 4), (0, 41, 0, 0)],
        (22, 3456): [(2, 29, 0, 3), (1, 30, 0, 3), (2, 25, 0, 4), (1, 33, 0, 3)],
    }
    features, protocols = ("sequence", "sequence_ac"), ("auxiliary", "crossfit")
    for (chrom, split), expected in reference.items():
        name = f"tail_{chrom}_{split}"
        data = report(tables, name)
        meta = dict(chrom=chrom, split=split, n_members=50, n_cal=3000, n_test=3000)
        assert set(data) == set(meta) | {"results"}, name
        assert all(type(data[k]) is int and data[k] == v for k, v in meta.items()), name
        results = data["results"]
        assert set(results) == set(features), name
        assert all(set(results[f]) == set(protocols) for f in features), name
        for (feature, protocol), counts in zip(product(features, protocols), expected):
            cells = results[feature][protocol]
            assert set(cells) == {"2971", "2998"}, (name, feature, protocol)
            for rank, (tp, fp) in (("2971", counts[:2]), ("2998", counts[2:])):
                row = cells[rank]
                assert row == dict(tp=tp, fp=fp, ties_member=0, ties_test=0), (name, feature, protocol, rank)
                assert all(type(v) is int for v in row.values())
                assert 0 <= row["tp"] <= data["n_members"] and 0 <= row["fp"] <= data["n_test"]
    print("Sequence controls: verified 40 TP/FP pairs, denominators and zero ties across five panels.")


def verify_balance(data):
    """Recompute the signed differences from group summaries only."""
    groups = data["groups"]
    features = {"gc_count", "anchor_ac", "variant_sites", "alt_bases", "trinucleotide_entropy_bits"}
    assert set(groups) == {"member", "calibration", "test"}
    assert [groups[g]["n"] for g in ("member", "calibration", "test")] == [50, 3000, 3000]
    assert set(data["comparisons"]) == {"member_minus_calibration", "member_minus_test", "calibration_minus_test"}
    for pair, comp in data["comparisons"].items():
        a, b = (groups[k] for k in pair.split("_minus_"))
        assert set(a["features"]) == set(b["features"]) == set(comp["smd"]) == features
        shared = comp["shared_carriers"]
        for side, group in (("left", a), ("right", b)):
            overlap = comp[side + "_records_with_shared_carrier"]
            assert 0 <= shared <= group["distinct_carriers"] <= group["n"]
            assert shared <= overlap <= shared + group["n"] - group["distinct_carriers"]
        for f, val in comp["smd"].items():
            x, y = a["features"][f], b["features"][f]
            sd = sqrt((x["sd"]**2 + y["sd"]**2) / 2)
            assert isclose((x["mean"] - y["mean"]) / sd, val, abs_tol=1e-10)


def balance(tables):
    for chrom, overlap, records, feature, peak in ((19, 33, 33, "gc_count", .20),
                                                  (21, 38, 39, "alt_bases", .29)):
        data = report(tables, f"balance{chrom}")
        assert data["panel_replay_verified"] and data["chromosome"] == chrom
        verify_balance(data)
        mt = data["comparisons"]["member_minus_test"]
        assert mt["shared_carriers"] == overlap and mt["left_records_with_shared_carrier"] == records
        assert max(mt["smd"], key=lambda f: abs(mt["smd"][f])) == feature
        assert round(mt["smd"][feature], 2) == peak
    print("Verified chr19 and chr21 standardized differences and reported carrier overlaps.")


def balance22(tables):
    data = report(tables, "balance22")
    assert data["chromosome"] == 22 and data["evaluation_panels_checked"] == 5
    splits = data["splits"]
    expected = {"1234": (50, 34, 34, 35, 35), "2345": (48, 35, 36, 37, 38), "3456": (49, 37, 37, 37, 38)}
    assert set(splits) == set(expected)
    for split, panel in splits.items():
        verify_balance(panel)
        counts = [panel["groups"]["member"]["distinct_carriers"]]
        for group in ("calibration", "test"):
            assert panel["groups"][group] == splits["1234"]["groups"][group]
            pair = panel["comparisons"]["member_minus_" + group]
            counts.extend([pair["shared_carriers"], pair["left_records_with_shared_carrier"]])
        assert tuple(counts) == expected[split]
        ct = panel["comparisons"]["calibration_minus_test"]
        assert ct == splits["1234"]["comparisons"]["calibration_minus_test"]
        assert ct["shared_carriers"] == 1168 and round(max(map(abs, ct["smd"].values())), 3) == .051
    comp = splits["3456"]["comparisons"]
    assert round(comp["member_minus_calibration"]["smd"]["anchor_ac"], 3) == -.268
    assert round(comp["member_minus_test"]["smd"]["anchor_ac"], 3) == -.263
    print("Verified chr22 composition and carrier counts for three splits and their shared nonmembers.")


def sensitivity(tables):
    data = report(tables, "halves")
    halves.verify(data, tables / "transfer.csv")
    assert data["draws"] == 2000
    def select(c):
        return c["model"] == "N" and c["score"] == "gain" and c["rank_from_top"] == 30
    nt = [c for c in data["cells"] if select(c)]
    assert len(nt) == 9 and all(c["exchanged"][1] < 30 < c["original"][1] for c in nt)
    [joint] = [c for c in data["joint"] if select(c)]
    assert (joint["all_nine_above"], joint["all_nine_below"]) == (323, 385)
    data = report(tables, "gc_bootstrap")
    gc.verify(data, gc.csv_counts(tables / "sources.csv"))
    assert data["draws"] == 2000
    for model, expected in (("B", [2.75, -2.50, 7.00]), ("N", [-16.08, -21.50, -.75])):
        err = data["models"][model]["mean_abs_fp_minus_30"]
        assert [round(x, 2) for x in [err["delta"], *err["ci95"]]] == expected
    print("Split results and GC contrasts checked. Fresh resampling requires private scores.")


def figures(inputs):
    v, curves = calibration(inputs)
    for kind, pairs in (("inserts", [(23, 24), (61, 32)]), ("continuous", [(29, 48), (17, 45)])):
        assert [tuple(map(median, zip(*v[kind, i]))) for i in (0, 1)] == pairs
    assert all(curves[m, 500][0] < curves[m, 0][0] for m in ("B", "N"))
    fp_change, tp_change = continuous_changes(inputs, v)
    assert [round(x, 4) for x in fp_change] == [-.4333, -1.0231, .0111]
    assert [round(x, 4) for x in tp_change] == [-5.3333, -14.6667, 0]
    rates = recovery(inputs)
    assert round(mean(rates["train", 6]), 2) == 91.92 and max(rates["train", 2]) == 0
    assert [round(mean(rates["fresh", k]), 2) for k in range(2, 7)] == [0, 0, .31, .19, .33]
    print("Chromosome transfer, local calibration and matched-loss recovery verified.")


if __name__ == "__main__":
    args, inputs = parse_inputs(ArgumentParser(description=__doc__))
    headline(inputs.tables)
    epoch50(inputs)
    paired_changes(inputs.common)
    balance(inputs.tables)
    if args.tables is None or (inputs.tables / "audit_1229/balance22.json").exists():
        balance22(inputs.tables)
    else:
        print("SKIPPED balance22: local audit_1229/balance22.json is missing.")
    sensitivity(inputs.tables)
    figures(inputs)
    # Earlier local replays may predate sequence controls. Never fill gaps with bundled data.
    if args.tables is None or any((inputs.tables / "audit_1229").glob("tail_*.json")):
        sequence_tail(inputs.tables)
    else:
        print("SKIPPED sequence_tail: no local audit_1229/tail_*.json files.")
