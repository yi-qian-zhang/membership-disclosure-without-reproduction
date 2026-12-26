"""Export fixed aggregate fields only. No record or sample identifiers."""
import argparse
import csv
import json
from pathlib import Path


def export(src, dst):
    def get(k):
        return json.loads((src / f"report_{k}.json").read_text())

    measurements = []
    for model in "BN":
        for seed in range(3):
            groups = [(str(e), "phased", "chr22", get(f"{model}{seed}_{e}")) for e in (15, 30, 50)]
            groups.append(("150" if model == "B" else "50", "phased", "chr21", get(f"chr{model}{seed}")))
            if model == "N":
                nt = get(f"shuffle{seed}")
                groups.extend([("50", "shuffled", lab, nt[k]) for lab, k in
                               (("shuffled", "matched"), ("chr22", "cross"))])
            for ep, train_test, cal, result in groups:
                for score in ("loss", "gain"):
                    for rank in (30, 3):
                        tp, fp = map(int, result[score][str(rank)])
                        assert 0 <= tp <= 50 and 0 <= fp <= 3000
                        measurements.append([model, f"s{seed}", ep, train_test, cal, score, rank, tp, fp])
    pop = get("pop")
    excluded = list(map(int, pop["excluded"]))
    assert len(excluded) == 2
    shifts = []
    for k, v in sorted(pop.items()):
        if k == "excluded":
            continue
        i, score, target, other = k.split("_")
        assert i in ("0", "1", "2") and score in ("loss", "gain")
        assert {target, other} <= {"AFR", "AMR", "EAS", "EUR", "SAS"} and target != other
        assert len(v["mean_fp"]) == 2 and len(v["delta_pp_quantiles"]) == 3
        shifts.append([f"s{i}", score, target, other, int(v["n"]), int(v["test"]),
                       *map(float, v["mean_fp"]), *map(float, v["delta_pp_quantiles"]), *excluded])
    assert len(shifts) == len(measurements) == 120
    dst.mkdir(parents=True, exist_ok=True)
    for name, header, records in [
        ("transfer", "model seed epoch train_test calibration score rank_from_top tp fp", measurements),
        ("population", "seed score target source n_cal n_test same_fp other_fp q025_pp q50_pp q975_pp excluded_cal excluded_test", shifts)
    ]:
        with (dst / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    export(args.source, args.dest)
