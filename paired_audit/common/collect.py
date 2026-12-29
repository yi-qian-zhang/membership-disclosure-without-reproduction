"""Export only aggregate results from the fixed paired panel design, after all six selections."""

import csv
import json
import math
from itertools import product

from .select import D, choose, fitdir, labels

epochs = (5, 10, 15, 20, 30, 40, 50)
arms = ("phased", "dinuc", "shuffle")


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def write(name, data):
    path = D / (name + ".csv")
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    path.with_suffix(".tmp").replace(path)
    print(name, len(data))


def collect():
    trajectory, selected, changes, joint = [], [], [], []
    for k, i in product((19, 21), range(3)):
        panel = read(D / f"panel{k}.json")
        records = {}
        for label in labels:
            m, a = label.split("_")
            d = fitdir(k, i, label)
            info = read(d / "done.json")
            assert info["steps"] == 18900 and info["panel"] == panel[a]
            check = read(d / "eval_done.json")
            assert tuple(check["epochs"]) == epochs and (check["neg"], check["n"]) == (
                3000,
                50,
            )
            seq = []
            for e in epochs:
                r = read(d / f"report{e}.json")
                assert (
                    r["epoch"] == e
                    and 0 < r["bits"] < math.inf
                    and -1 <= r["dev_mcc"] <= 1
                )
                seq.append(r)
                for c, score in product(arms, ("gain", "loss")):
                    tp, fp = r[f"{c}_{score}"]
                    assert 0 <= tp <= 50 and 0 <= fp <= 3000
                    trajectory.append(
                        dict(
                            chrom=k,
                            seed=i,
                            model=m,
                            train_test=a,
                            epoch=e,
                            calibration=c,
                            score=score,
                            tp=tp,
                            fp=fp,
                            bits=r["bits"],
                            dev_mcc=r["dev_mcc"],
                        )
                    )
            records[label] = seq

        plan = read(D / f"selection_{k}_{i}.json")
        assert choose(records) == plan
        joint.append(
            dict(
                chrom=k,
                seed=i,
                available=int(plan["joint"] is not None),
                min_spread=plan["min_spread"],
                selected_spread=plan["matched_spread"],
            )
        )
        for rule in ("epoch50", "10", "5", "joint"):
            if rule == "joint" and plan[rule] is None:
                continue
            for m in "BN":
                by_arm = {}
                for a in arms:
                    label = f"{m}_{a}"
                    e = 50 if rule == "epoch50" else plan[rule][label]
                    report = records[label][epochs.index(e)]
                    test = read(fitdir(k, i, label) / f"test{e}.json")
                    assert test["epoch"] == e and -1 <= test["test_mcc"] <= 1
                    cost = report["bits"] / min(x["bits"] for x in records[label]) - 1
                    limit = {"10": 0.10, "5": 0.05, "joint": 0.10}.get(rule, math.inf)
                    assert cost <= limit + 1e-12
                    by_arm[a] = report
                    for score in ("gain", "loss"):
                        tp, fp = report[f"{a}_{score}"]
                        selected.append(
                            dict(
                                chrom=k,
                                seed=i,
                                model=m,
                                train_test=a,
                                rule=rule,
                                epoch=e,
                                score=score,
                                tp=tp,
                                fp=fp,
                                loss_increase=cost,
                                dev_mcc=report["dev_mcc"],
                                test_mcc=test["test_mcc"],
                                test_n=test["n"],
                            )
                        )
                for score in ("gain", "loss"):
                    for a, b in (
                        ("dinuc", "phased"),
                        ("shuffle", "phased"),
                        ("dinuc", "shuffle"),
                    ):
                        ta, fa = by_arm[a][f"{a}_{score}"]
                        tb, fb = by_arm[b][f"{b}_{score}"]
                        changes.append(
                            dict(
                                chrom=k,
                                seed=i,
                                model=m,
                                rule=rule,
                                score=score,
                                contrast=a + "-" + b,
                                delta_tp=ta - tb,
                                delta_fp=fa - fb,
                            )
                        )
    assert len(trajectory) == 1512 and len(joint) == 6
    assert (
        len(changes) == len(selected) == 216 + 12 * sum(x["available"] for x in joint)
    )
    write("trajectory", trajectory)
    write("selected", selected)
    write("contrasts", changes)
    write("support", joint)


if __name__ == "__main__":
    collect()
