"""Export aggregate cells from locally regenerated summaries, never from record dumps."""

import csv
import json
import os
from pathlib import Path
from collections import defaultdict
import argparse

RUNS = [("1234", f"s{i}") for i in range(3)] + [("2345", "s0"), ("3456", "s0")]
HEADER = {
    "gc_null": "split seed score draws fp_high_minus_low abs_gap_p95",
    "joint_order": "split seed fold n changed decisions_changed",
    "hidden_composition": "split tier n anchor_only_hidden",
    "beam_overlap": "split seed n any4 any16 both union detected_in_union",
    "pretrained_fpr": "model split order n matched_fp shuffled_fp",
    "anchor_preference": "split seed tier n pre_alt pre_tie pre_ref final_alt final_tie final_ref",
    "composition": "split tier n one_variant hidden_matches hidden_total",
    "within_record": "seed n increased tied decreased median_change_bits_nt",
    "rank_order": "split seed fold n changed",
    "scores": "model split seed epoch score order calibration tp fp",
    "pretrained": "model split seed order tp fp",
    "probe": "split seed epoch bits mcc",
    "beam": "split seed width top0 any0 top1 any1 top4 any4 top16 any16 short1 missed1",
    "cross": "split seed construction score order calibration tp fp auc",
    "paired": "split seed order dtpr lo_tpr hi_tpr dfpr lo_fpr hi_fpr",
    "reversed": "split seed construction order tp fp",
    "gc": "split seed score calibration tp fp",
    "ranking": "construction seed tier before after nearest redraw_mean",
    "conditional": "construction seed tier anchor_loss_pre anchor_margin_pre anchor_loss_post anchor_margin_post ref_loss_pre ref_loss_post",
    "search": "construction split seed tier n icm randomized randomized_any weak_n weak_icm weak_randomized",
    "crossfit": "seed score mean_auc tp fp",
    "sequence": "construction auc lo hi p_upper",
    "allele_calibration": "split seed score single_tp single_fp multiple_tp multiple_fp mixed_tp mixed_fp delta_fp lo_fp hi_fp",
    "allele_detection": "split seed singleton_tp singleton_n multiple_tp multiple_n ac1 ac2 ac3 ac4 ac5",
}


def aggregate(reader):
    rows = defaultdict(list)

    def add(name, *items):
        assert len(items) == len(HEADER[name].split())
        assert all(
            isinstance(x, (int, float))
            or (
                isinstance(x, str)
                and x
                in {
                    "1234",
                    "2345",
                    "3456",
                    "s0",
                    "s1",
                    "s2",
                    "B",
                    "N",
                    "15",
                    "30",
                    "50",
                    "80",
                    "150",
                    "gain",
                    "loss",
                    "gaussian",
                    "matched",
                    "shuffled",
                    "phased",
                    "original",
                    "2971",
                    "2998",
                    "low",
                    "high",
                    "rand",
                    "full",
                    "0",
                    "1",
                    "4",
                    "16",
                }
            )
            for x in items
        )
        rows[name].append(items)

    diagnostics = reader("diagnostics/diagnostic_counts.json")
    for table in ("gc_null", "joint_order", "hidden_composition", "beam_overlap"):
        for row in diagnostics["extra"][table]:
            add(table, *row)
    for tier in ("1", "0"):
        c = diagnostics["composition"][tier]
        add("composition", "1234", tier, c["n"], c["one_variant"], c["matches"], 48 * c["n"])
    w = diagnostics["within"]
    add("within_record", "s0", w["n"], w["gain_up"], w["ties"],
        w["n"] - w["gain_up"] - w["ties"], w["median_gain_difference"])
    # A single pretrained checkpoint per model, with identical inputs across model seeds.
    baseline = {}

    def pretrained(model, split, matched, shuffled):
        row = matched, shuffled
        assert baseline.setdefault((model, split), row) == row

    ac = reader("diagnostics/acpanel.json")["conditions"]
    af = reader("diagnostics/af.json")["detection"]
    for s, i in RUNS:
        key = f"strict_{s}_{i}"
        run = reader(f"diagnostics/paired_{s}_{i}.json")
        base = run["strict"]["base"]["2971"]
        pretrained("B", s, base["matched"][1], base["crossed"][1])
        for order in ("2971", "2998"):
            b = run["bootstrap"][order]
            add(
                "paired",
                s,
                i,
                order,
                *[
                    round(100 * n, 8)
                    for v in ("delta_tpr", "delta_fpr")
                    for n in (b[v]["observed"], *b[v]["percentile95"])
                ],
            )
            for side, a, c in [("strict", "phased", "shuffled"), ("shuffle", "shuffled", "phased")]:
                for m in ("loss", "gain"):
                    value = run[side][m]
                    for mode, cal in [("matched", a), ("crossed", c)]:
                        add(
                            "cross",
                            s,
                            i,
                            a,
                            m,
                            order,
                            cal,
                            *value[order][mode],
                            round(value["auc"], 10),
                        )
                add("reversed", s, i, a, order, *run[side]["gain"][order]["halves_reversed"])
        for m in ("loss", "gain"):
            v = run["strict"][m]
            for k in ("low", "high", "rand"):
                add("gc", s, i, m, k, *v["halves"][k])
            add("gc", s, i, m, "full", *v["2971"]["matched"])
            a = ac[key + "_" + m]
            add(
                "allele_calibration",
                s,
                i,
                m,
                *[a[t][k] for t in ("single", "multiple", "mixed") for k in ("tp", "fp")],
                a["single"]["fp"] - a["multiple"]["fp"],
                *[round(z[1], 5) for z in a["single_minus_multiple_tp_fp_95"]],
            )
        f = af[key]
        add("allele_detection", s, i, *f["singleton"], *f["multiple"], *f["n_by_ac1_to_5"])
        for epoch in ("15", "30", "80", "150"):
            c = reader(f"measurements/{key}/curve_{epoch}.json")
            add("probe", s, i, epoch, c["heldout_bits"], c["probe"]["mcc"])
            for m in ("loss", "gain"):
                for k in ("2971", "2998"):
                    cell = c["metrics"][m][k]
                    add("scores", "B", s, i, epoch, m, k, "matched", cell["counts"][0], cell["fp"])
                    if epoch == "150":
                        assert run["strict"][m][k]["matched"] == [cell["counts"][0], cell["fp"]]
                        add(
                            "scores",
                            "B",
                            s,
                            i,
                            epoch,
                            m,
                            k,
                            "shuffled",
                            *run["strict"][m][k]["crossed"],
                        )
            if epoch == "150":
                for k in ("2971", "2998"):
                    cell = c["metrics"]["base"][k]
                    add("pretrained", "B", s, i, k, cell["counts"][0], cell["fp"])
        for width in ("1", "4", "16"):
            b = reader(f"measurements/{key}/beam/summary_w{width}.json")
            add(
                "beam",
                s,
                i,
                width,
                *[b[t][k] for t in ("0", "1", "4", "16") for k in ("selected", "any")],
                b["1"]["selected_short"],
                b["1"]["detected_no_any"],
            )
        for arm, lab in [("strict", "phased"), ("historical", "original")]:
            if arm == "historical" and s != "1234":
                continue
            parts = reader(f"runs/search_{arm}_{s}_{i}.json")
            for tier in (0, 1, 4, 16):
                all_, weak = [
                    next(t for t in parts if t["tier"] == tier and t["group"] == g)
                    for g in ("all", "weak")
                ]
                add(
                    "search",
                    lab,
                    s,
                    i,
                    tier,
                    all_["n"],
                    all_["icm"]["selected"],
                    all_["randomized"]["selected"],
                    all_["randomized"]["any_exact"],
                    weak["n"],
                    weak["icm"]["selected"],
                    weak["randomized"]["selected"],
                )
            if s != "1234":
                continue
            pre, post = (reader(f"runs/pool_{arm}{i[1:]}_{p}.json") for p in ("base", "final"))
            for tier in ("1", "0"):
                add(
                    "ranking",
                    lab,
                    i,
                    tier,
                    pre[tier]["original_hits"],
                    post[tier]["original_hits"],
                    post[tier]["matched_hits"],
                    post[tier]["redraw_hits_mean"],
                )
                v = reader(f"runs/variant_{arm}{i[1:]}_{tier}.json")
                add("conditional", lab, i, tier, *v["anchor"], v["reference"][0], v["reference"][2])
                if arm == "strict":
                    pref = diagnostics["preference"][f"{i}_{tier}"]
                    for phase, col in (("base", 1), ("final", 3)):
                        assert abs(pref[phase]["mean"] - v["anchor"][col]) < 1e-9
                    add("anchor_preference", s, i, tier, 50,
                        *[pref[phase][k] for phase in ("base", "final")
                          for k in ("higher", "tied", "lower")])
            if i == "s0":
                u = reader(f"runs/content_{arm}.json")
                add("sequence", lab, u["auc"], u["null"][0], u["null"][2], u["p_upper"])
        if s == "1234":
            cf = reader("runs/comparison_strict" + i[1:] + ".json")["crossfit"]
            for fold in range(5):
                add("rank_order", s, i, fold, 610, diagnostics["rank_changes"][f"{i}_{fold}"])
            for m in ("loss", "gaussian", "gain"):
                add(
                    "crossfit",
                    i,
                    m,
                    sum(v[m]["auc"] for v in cf) / 5,
                    *[sum(v[m][field]["hits"] for v in cf) for field in ("tpr", "fpr")],
                )
    for s, i in RUNS[:3]:
        n = reader(f"measurements/nt_strict_250m_{i}/result.json")["counts"]
        b = n["base"]["2971"]
        pretrained("N", s, b["matched"]["fp"], b["swapped"]["fp"])
        for m in ("loss", "gain", "base"):
            for k in ("2971", "2998"):
                v = n[m][k]["matched"]
                if m == "base":
                    add("pretrained", "N", s, i, k, v["hits"][0], v["fp"])
                    continue
                for mode, cal in [("matched", "matched"), ("swapped", "shuffled")]:
                    val = n[m][k][mode]
                    add("scores", "N", s, i, "50", m, k, cal, val["hits"][0], val["fp"])
    for (model, split), values in sorted(baseline.items()):
        add("pretrained_fpr", model, split, 2971, 3000, *values)
    return rows


def write_csv(out, rows):
    assert set(rows) == set(HEADER)
    out.mkdir(parents=True, exist_ok=True)
    for name, columns in HEADER.items():
        with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(columns.split())
            w.writerows(rows[name])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O to enable all checks.")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Use an empty output directory.")
    data = Path(os.environ["AUDIT_WORK"]).resolve()

    def reader(name):
        return json.loads((data / name).read_text())

    write_csv(args.out, aggregate(reader))


if __name__ == "__main__":
    main()
