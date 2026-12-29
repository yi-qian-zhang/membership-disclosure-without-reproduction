"""Compare five calibration sources at identical n with mutually exclusive selected carriers."""

import json
import os
from pathlib import Path

import numpy as np
from pilot2.data import decode

from ..layout import data, folder, read, save, score
from .paths import D

H = Path(os.environ["GLMEXT_DATA"])
from ..layout import W

P = folder("strict", 1234, 0)
z = data(P)
groups = ["AFR", "AMR", "EAS", "EUR", "SAS"]
pfile = H / "human/integrated_call_samples_v3.20130502.ALL.panel"
panel = {
    r[0]: r[2] for line in pfile.read_text().splitlines() if len(r := line.split()) >= 3
}


def cohort(name):
    with np.load(H / f"reviewer_20261030_v1/strict_{name}.npz") as f:
        return json.loads(str(f["meta"]))["canaries"]


def nt(x):
    return np.concatenate(
        [read(W / x / f"matched_{i}.json") for i in range(0, 6200, 320)]
    )


def splits():
    members = {r["seq"]: r["carrier"] for r in cohort("train400")}
    seen = {members[decode(x)] for x in z["seqs"][:150]}
    external = cohort("external6000")
    cells = {g: {} for g in groups}
    for j, t in enumerate(z["external_order"], 200):
        row = external[t]
        assert row["seq"] == decode(z["seqs"][j])
        c = row["carrier"]
        if c not in seen and panel.get(c) in cells:
            cells[panel[c]].setdefault(c, []).append(j)
    rng = np.random.default_rng(20261228)
    out = []
    for g in groups:
        people = list(cells[g].values())
        print(g, len(people), sum(map(len, people)), flush=True)
        pairs = []
        while len(pairs) < 1000:
            order = rng.permutation(len(people))
            a, b = (
                [j for i in half for j in people[i]]
                for half in np.array_split(order, 2)
            )
            if min(len(a), len(b)) >= 250:
                pairs.append([rng.choice(v, 250, replace=False) for v in (a, b)])
        out.append(pairs)
    return np.asarray(out)


def stats(x):
    return [round(float(a), 5) for a in [x.mean(), *np.percentile(x, [2.5, 50, 97.5])]]


def evaluate(v):
    assert v.shape == (6200,) and np.isfinite(v).all()
    thresholds = np.partition(v[cal], 248, axis=2)[:, :, 248]
    results = []
    for t, target in enumerate(groups):
        negatives = v[test[t]]
        local = (negatives > thresholds[t, :, None]).sum(1)
        for j, source in enumerate(groups):
            tp = (v[:50] > thresholds[j, :, None]).sum(1)
            fp = (negatives > thresholds[j, :, None]).sum(1)
            results.append(
                dict(
                    target=target,
                    source=source,
                    fp=stats(fp),
                    tp=stats(tp),
                    delta_pp=stats((fp - local) * 0.4),
                )
            )
    return results


if __name__ == "__main__":
    with np.load(W / "panel_strict.npz") as q:
        assert np.array_equal(q["matched"], z["windows"]) and np.array_equal(
            q["offsets"], z["offsets"]
        )
    split = splits()
    cal, test = split[:, :, 0], split[:, :, 1]
    results = {}
    for i in range(3):
        p = folder("strict", 1234, i)
        assert np.array_equal(z["windows"], data(p)["windows"])
        for m, pre, post in [
            ("B", score(p, "pretrained"), score(p, "finetuned")),
            ("N", nt("base_strict_250m"), nt(f"nt_strict_250m_s{i}")),
        ]:
            for label, x in [("gain", pre - post), ("loss", -post)]:
                results[f"{m}{i}_{label}"] = evaluate(x)
                print(m, i, label, "complete", flush=True)
    save(D / "population_summary.json", results)
