"""Tabulate paired chromosome shifts from aggregate counts and bootstrap intervals."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def rows(data):
    """Keep the reported percentile limits, including for the mean across fits."""
    estimates = {(r["score"], r["epoch"], r["seed"]): r for r in data["estimates"]}
    pooled = {
        (r["score"], r["epoch"], r["outcome"]): r for r in data["mean_contrasts"]
    }
    if len(estimates) != len(data["estimates"]) or len(pooled) != len(data["mean_contrasts"]):
        raise ValueError("Duplicate result row")

    yield [
        "score", "epoch", "seed",
        "tp22", "tp21", "tpr_delta_pp", "tpr_low_pp", "tpr_high_pp",
        "fp22", "fp21", "fpr_delta_pp", "fpr_low_pp", "fpr_high_pp",
    ]
    for score in ("pre", "gain", "loss"):
        for epoch in ((0,) if score == "pre" else (15, 50, 80, 150)):
            seeds = (None,) if score == "pre" else (0, 1, 2, "mean")
            for seed in seeds:
                row = [score, epoch, seed]
                average = seed == "mean"
                fits = [estimates[score, epoch, s] for s in (range(3) if average else [seed])]
                for index, (metric, n, digits) in enumerate((("tp", 50, 2), ("fp", 3000, 3))):
                    local, external = (
                        mean(fit[panel][index] for fit in fits) for panel in ("chr22", "chr21")
                    )
                    if average:
                        stat = pooled[score, epoch, metric]
                        delta, limits = stat["delta_pp"], stat["ci95_pp"]
                    else:
                        delta = fits[0][metric + "_delta_pp"]
                        limits = fits[0][metric + "_ci95_pp"]
                    if abs(delta - 100 * (external - local) / n) > 0.00011:
                        raise ValueError(f"Incorrect rate change for {score}, {epoch}, {seed}")
                    row.extend(f"{v:.1f}" if average else v for v in (local, external))
                    row.extend(f"{v:.{digits}f}" for v in (delta, *limits))
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("aggregate.json"))
    args = parser.parse_args()
    csv.writer(sys.stdout, lineterminator="\n").writerows(rows(json.loads(args.input.read_text())))
