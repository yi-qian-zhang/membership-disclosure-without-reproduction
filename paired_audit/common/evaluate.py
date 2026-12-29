"""Measure selection utility on dev, then score the audit panels. All individual values stay local."""

import csv
import sys
from statistics import mean

import numpy as np
import torch
from pilot2 import dnabert2 as bpe
from pilot2 import downstream
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import StandardScaler

from ..evaluation import losses
from ..layout import read, save, sha
from ..nt_eval import pll
from .fit import EPOCHS, D, dev, load, source

ARMS = ["phased", "dinuc", "shuffle"]


def probe_data():
    # Match the earlier probe's ACGT filter, 300-nt rows and training permutation.
    def samples(split):
        with (downstream.GUE_DIR / f"prom_300_all_{split}.csv").open() as f:
            for row in csv.DictReader(f):
                s = row["sequence"].strip().upper()
                if (
                    len(s) == 300
                    and set(s) <= set("ACGT")
                    and row.get("label") not in (None, "")
                ):
                    yield s, int(row["label"])

    train = list(samples("train"))
    ix = np.random.default_rng(0).permutation(len(train))[:20000]
    tr = [train[j] for j in ix]
    dv = list(samples("dev"))
    assert len(tr) == 20000 and len(dv) > 0
    return tr, dv


def features(model, voc, m, rows):
    bb = downstream._Backbone("nt" if m == "N" else "bpe", model, voc, False)
    return downstream._features(bb, [s for s, y in rows], dev), [y for s, y in rows]


def probe(model, voc, m, tr, dv):
    x, y = features(model, voc, m, tr)
    a, b = features(model, voc, m, dv)
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(x), y)
    return float(matthews_corrcoef(b, clf.predict(sc.transform(a))))


def measure(model, voc, m, w, o):
    fn = pll if m == "N" else lambda model, voc, w, o: losses(model, voc, w, o, dev)
    v = np.concatenate(
        [fn(model, voc, w[j : j + 16], o[j : j + 16]) for j in range(0, len(w), 16)]
    )
    assert v.shape == (len(w),) and np.isfinite(v).all()
    return v


def validation(model, voc, m, val):
    assert len(val) == 200
    if m == "B":
        return float(
            bpe.heldout_floor(model, voc, val, dev, 200, "mlm")["bits_per_nt_mean"]
        )
    # Three consecutive 96-nt spans cover the 48 aligned 6-mer tokens once each.
    return mean(
        float(measure(model, voc, m, val, np.full(len(val), off)).mean())
        for off in (0, 96, 192)
    )


def audit_scores(model, voc, m, panels, arm):
    x = panels[arm]
    v = measure(model, voc, m, x["w"], x["o"])
    out = {"member": v[:50], "test": v[3200:], arm: v[200:3200]}
    for a in ARMS:
        if a != arm:
            out[a] = measure(model, voc, m, panels[a]["w"][200:3200], x["o"][200:3200])
    return out


def thresholds(pre, post):
    result = {}
    for score, fn in [
        ("gain", lambda t: pre[t] - post[t]),
        ("loss", lambda t: -post[t]),
    ]:
        for a in ARMS:
            c = np.sort(fn(a))[2970]
            result[a + "_" + score] = [
                int((fn(t) > c).sum()) for t in ("member", "test")
            ]
    return result


def run(k, arm, m, i):
    d = D / f"{k}_{arm}_{m}{i}"
    assert read(d / "done.json")["final"] == sha(d / "ep50.pt")
    panels = {}
    for a in ARMS:
        panel = source(k, a)
        assert read(D / f"panel{k}.json")[a] == sha(panel)
        with np.load(panel) as f:
            panels[a] = {t: f[t] for t in ("val", "w", "o")}
        assert np.array_equal(panels[a]["o"], panels["phased"]["o"])
    model, voc = load(m)
    model.eval()
    tr, dv = probe_data()
    print("baseline", d.name, len(tr), len(dv), flush=True)
    pre = audit_scores(model, voc, m, panels, arm)
    for e in EPOCHS:
        report = d / f"report{e}.json"
        if report.exists():
            continue
        model.load_state_dict(torch.load(d / f"ep{e}.pt", map_location="cpu"))
        model.eval()
        a = validation(model, voc, m, panels[arm]["val"])
        b = probe(model, voc, m, tr, dv)
        post = audit_scores(model, voc, m, panels, arm)
        v = dict(epoch=e, bits=a, dev_mcc=b, **thresholds(pre, post))
        save(report, v)
        print(d.name, e, v, flush=True)
    save(d / "eval_done.json", dict(epochs=list(EPOCHS), n=50, neg=3000, dev=len(dv)))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.45, 0)
    run(*sys.argv[1:])
