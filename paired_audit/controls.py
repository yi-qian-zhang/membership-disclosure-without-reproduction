"""Aggregate-only controls. Use previously frozen external split; no threshold tuning."""

import json
import itertools
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from .evaluation import fraction, threshold, atomic_json
from pilot2.data import decode
from .layout import D, folder, data


def scores(folder):
    def read(which):
        x = np.concatenate(
            [json.loads(f.read_text()) for f in sorted((folder / which).glob("batch_*.json"))]
        )
        assert len(x) == 6200 and np.isfinite(x).all()
        return x

    x = read("finetuned")
    return {"loss": -x, "gain": read("pretrained") - x}


def metrics(v, cal, pos, neg):
    cut = threshold(v[cal], 0.01)[0]
    return dict(
        tpr=fraction(v[pos] > cut),
        fpr=fraction(v[neg] > cut),
        auc=roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], v[np.r_[pos, neg]]),
    )


def compare(folder, seqs):
    sc = scores(folder)
    pos = np.arange(50)
    cal = np.arange(200, 3200)
    neg = cal + 3000
    gc = np.isin(seqs, [2, 3]).sum(1)
    ix = cal[np.argsort(gc[cal], kind="stable")]
    result = {
        name: {
            cond: metrics(v, ids, pos, neg)
            for cond, ids in [
                ("full", cal),
                ("random_half", np.random.default_rng(123).permutation(cal)[:1500]),
                ("low_gc", ix[:1500]),
                ("high_gc", ix[1500:]),
            ]
        }
        for name, v in sc.items()
    }
    # Five folds; auxiliary negatives disjoint from threshold calibration and test.
    folds = []
    x = -sc["loss"]
    for i in range(5):
        fit = x[pos[pos % 5 != i]]
        aux = x[cal[:1000]]
        llr = norm.logpdf(x, fit.mean(), fit.std()) - norm.logpdf(x, aux.mean(), aux.std())
        folds.append(
            {
                k: metrics(v, cal[1000:], pos[pos % 5 == i], neg[neg % 5 == i])
                for k, v in dict(sc, gaussian=llr).items()
            }
        )
    result["crossfit"] = folds
    return result


def feature(x):
    s = decode(x)
    return [
        s.count("G") + s.count("C"),
        max(len(list(g)) for _, g in itertools.groupby(s)),
        len(set(s[i : i + 3] for i in range(94))),
    ] + [sum(s[i : i + 2] == a + b for i in range(95)) for a in "ACGT" for b in "ACGT"]


def cv(x):
    # Fixed ridge least squares; all scaling fitted on training records.
    y = np.repeat([1, 0], 50)

    def auc(y):
        pred = np.zeros((10, 100))
        for j in range(10):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=50 + j).split(x, y):
                z = (x - x[tr].mean(0)) / np.maximum(x[tr].std(0), 1.0e-8)
                a = z[tr]
                pred[j, te] = z[te] @ np.linalg.solve(
                    a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (y[tr] - 0.5)
                )
        return roc_auc_score(y, pred.mean(0))

    a = auc(y)
    rng = np.random.default_rng(1222)
    null = np.array([auc(rng.permutation(y)) for _ in range(499)])
    return dict(
        auc=a,
        null=np.quantile(null, [0.025, 0.5, 0.975]).tolist(),
        p_upper=(1 + int(sum(null >= a))) / 500,
    )


def main():
    for arm in ("strict", "historical"):
        for i in range(3):
            p = folder(arm, 1234, i)
            seqs = data(p)["seqs"]
            atomic_json(compare(p, seqs), D / f"comparison_{arm}{i}.json")
            if i == 0:
                x = np.array([feature(v) for v in seqs[np.r_[0:50, 150:200]]])
                atomic_json(cv(x), D / f"content_{arm}.json")
