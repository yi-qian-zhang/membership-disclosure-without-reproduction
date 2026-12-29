"""Choose checkpoints only from held-out bits and dev MCC. Test once per distinct selection."""

import itertools
import sys

from .paths import D

labels = [f"{m}_{a}" for m in "BN" for a in ("phased", "dinuc", "shuffle")]


def fitdir(k, i, label):
    m, a = label.split("_")
    return D / f"{k}_{a}_{m}{i}"


def choose(records):
    costs = {label: min(x["bits"] for x in records[label]) for label in labels}
    chosen = {}
    for b in (5, 10):
        allowed = {
            label: [
                x for x in records[label] if x["bits"] <= costs[label] * (1 + b / 100)
            ]
            for label in labels
        }
        chosen[str(b)] = {
            label: max(x["epoch"] for x in allowed[label]) for label in labels
        }
    pairs = []
    for group in itertools.product(*(allowed[label] for label in labels)):
        mcc = [r["dev_mcc"] for r in group]
        e = tuple(r["epoch"] for r in group)
        pairs.append((sum(e), -(max(mcc) - min(mcc)), e))
    match = max((p for p in pairs if p[1] >= -0.02), default=None)
    chosen["joint"] = dict(zip(labels, match[2])) if match else None
    chosen["min_spread"] = min(-p[1] for p in pairs)
    chosen["matched_spread"] = -match[1] if match else None
    return chosen


def select(k, i):
    from ..layout import read, save

    rec = {}
    for label in labels:
        d = fitdir(k, i, label)
        end = read(d / "eval_done.json")
        rec[label] = []
        for e in end["epochs"]:
            q = read(d / f"report{e}.json")
            rec[label].append({f: q[f] for f in ("epoch", "bits", "dev_mcc")})
    chosen = choose(rec)
    save(D / f"selection_{k}_{i}.json", chosen)
    print(k, i, chosen, flush=True)


def test(k, i, m):
    from .evaluate import downstream, load, probe, read, save, torch

    torch.cuda.set_per_process_memory_fraction(0.45, 0)
    chosen = read(D / f"selection_{k}_{i}.json")
    tr, te, _ = downstream.load_task("prom_300_all", 20000, 0)
    model, voc = load(m)
    model.eval()
    for label in labels:
        if not label.startswith(m):
            continue
        d = fitdir(k, i, label)
        points = {chosen[b][label] for b in ("5", "10", "joint") if chosen[b]} | {50}
        for e in sorted(points):
            f = d / f"test{e}.json"
            if not f.exists():
                model.load_state_dict(torch.load(d / f"ep{e}.pt", map_location="cpu"))
                val = probe(model, voc, m, tr, te)
                save(f, dict(epoch=e, test_mcc=val, n=len(te)))
                print(k, i, label, e, val, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        select(*sys.argv[2:])
    else:
        test(*sys.argv[2:])
