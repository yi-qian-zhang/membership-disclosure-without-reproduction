"""Recompute local_size.csv from private chr22 loss caches. Only aggregates go to stdout."""
import csv
import sys
from pathlib import Path

import numpy as np

from .layout import CAL, TEST, W, folder, read, score


def nt_loss(name):
    return np.concatenate([read(W / name / f"matched_{j}.json") for j in range(0, 6200, 320)])


def curve(values):
    if values.shape != (6200,) or not np.isfinite(values).all():
        raise ValueError("Expected 6,200 finite scores in paired-panel order")
    rng = np.random.default_rng(1228)
    for n in (100, 250, 500, 1000, 2000, 3000):
        rank = int(np.ceil(.99 * (n + 1))) - 1
        cuts = np.array([np.sort(rng.choice(values[CAL], n, replace=False))[rank]
                         for _ in range(1000)])
        tp, fp = [len(a) - np.searchsorted(np.sort(a), cuts, side="right")
                  for a in (values[:50], values[TEST])]
        yield n, tp.mean(), fp.mean(), np.abs(fp - 30).mean()


def main():
    if W.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Set AUDIT_WORK to a private directory outside this checkout.")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("model seed score n mean_tp mean_fp mean_abs_fp_error".split())
    for model in "BN":
        for i in range(3):
            if model == "B":
                p = folder("strict", 1234, i)
                pre, final = score(p, "pretrained"), score(p, "finetuned")
            else:
                pre = nt_loss("base_strict_250m")
                final = nt_loss(f"nt_strict_250m_s{i}")
            for metric, values in (("gain", pre - final), ("loss", -final)):
                for row in curve(values):
                    writer.writerow([model, i, metric, *row])


if __name__ == "__main__":
    main()
