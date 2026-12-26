"""Conditional percentile intervals from frozen scores. No model calls."""
import csv
from pathlib import Path
import numpy as np


def compare(a, b, kind, rng):
    assert a.shape == b.shape == (6200,) and np.isfinite([a, b]).all()
    # Rows 200:3200 supply thresholds. Members and test negatives are disjoint.
    sample = slice(3200, 6200) if kind == "fp" else slice(0, 50)
    def rate(x):
        return int((x[sample] > np.sort(x[200:3200])[-30]).sum())
    counts = [rate(x) for x in (a, b)]
    delta = []
    if kind == "fp":
        for _ in range(20):
            cal = rng.integers(3000, size=(100, 3000))
            test = rng.integers(3000, size=(100, 3000))
            def hits(x):
                threshold = np.partition(x[200:3200][cal], -30, axis=1)[:, [-30]]
                return (x[sample][test] > threshold).sum(axis=1)
            delta.extend(hits(b) - hits(a))
    else:
        for _ in range(2000):
            cal = rng.integers(3000, size=3000)
            test = rng.integers(50, size=50)
            def hits(x):
                return (x[test] > np.partition(x[200:3200][cal], -30)[-30]).sum()
            delta.append(hits(b) - hits(a))
    scale = 100 / len(a[sample])
    limits = np.percentile(delta, [2.5, 97.5]) * scale
    return counts + [f"{v:.4f}" for v in [(counts[1]-counts[0])*scale, *limits]]


def collect(W, X, folder, score, read):
    def nt(path):
        return np.concatenate([read(path/f"matched_{j}.json") for j in range(0,6200,320)])
    def block(path):
        return np.concatenate([read(X/path/f"batch_{j:05d}.json") for j in range(0,3200,16)])[200:]
    def vec(name):
        return np.array(read(X/(name+".json")))
    rng = np.random.default_rng(1226)
    for i in range(3):
        p = folder("strict",1234,i)
        base = score(p,"pretrained") - score(p,"finetuned")
        ntbase = nt(W/"base_strict_250m") - nt(W/f"nt_strict_250m_s{i}")
        for model,a,c in [("B",base,block("bchr_pre")-block(f"bchr{i}")),
                          ("N",ntbase,(vec("nt_pre_chr")-vec(f"nt{i}_chr"))[200:])]:
            b = a.copy()
            b[200:3200] = c
            yield [model,f"s{i}","fp",*compare(a,b,"fp",np.random.default_rng(1226))]
        shuffled = vec("nt_pre_shuffle") - vec(f"nt{i}_shuffle")
        yield ["N",f"s{i}","tp",*compare(ntbase,shuffled,"tp",rng)]


header = "model seed endpoint baseline alternative delta_pp lo_pp hi_pp".split()
if __name__ == "__main__":
    from .layout import W, folder, score, read
    if not __debug__ or W.is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Use a private external AUDIT_WORK and enable assertions.")
    output = list(collect(W,W/"transfer",folder,score,read))
    with (W.parent/"tables"/"paired_limits.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerows([header,*output])
