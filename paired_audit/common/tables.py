"""Derive the two common-schedule tables in percent, in the display order."""

from statistics import mean
from .summary import load, arms, models


def tables():
    traj, sel = load("trajectory"), load("selected")
    for model in models:
        for score in ("gain", "loss"):

            def cell(b):
                v = [
                    q
                    for q in traj
                    if q["epoch"] == "50"
                    and q["model"] == model
                    and q["train_test"] == "phased"
                    and q["score"] == score
                    and q["calibration"] == b
                ]
                assert len(v) == 6
                return mean(int(x["fp"]) for x in v) / 30

            yield ["calibration", model, score, *[f"{cell(b):.2f}" for b in arms]]
    for model in models:
        for rule in ("epoch50", "joint", "5"):
            row = ["matched", model, rule]
            for arm in arms:
                v = [
                    q
                    for q in sel
                    if q["rule"] == rule
                    and q["model"] == model
                    and q["train_test"] == arm
                    and q["score"] == "gain"
                ]
                row.extend(
                    [
                        str(len(v)),
                        f"{mean(int(x['tp']) for x in v) * 2:.1f}" if v else "NA",
                        f"{mean(int(x['fp']) for x in v) / 30:.2f}" if v else "NA",
                        f"{mean(float(x['test_mcc']) for x in v):.4f}" if v else "NA",
                    ]
                )
            yield row


if __name__ == "__main__":
    for row in tables():
        print(",".join(row))
