"""Local directory layout and validation of score caches."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Keep the reconstruction, scores and checkpoints outside the source tree.
ROOT = Path(os.environ.get("AUDIT_WORK", "outputs/paired")).expanduser().resolve()
D, N, W = ROOT / "runs", ROOT / "diagnostics", ROOT / "measurements"
PAIRS = [(1234, i) for i in range(3)] + [(2345, 0), (3456, 0)]
MAIN = [(a, s, i) for s, i in PAIRS for a in ("strict", "shuffle")]
CAL, TEST = slice(200, 3200), slice(3200, 6200)
TIERS = (1, 4, 16, 0)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**22), b""):
            h.update(part)
    return h.hexdigest()


def key(a, s, i):
    return f"{a}_{s}_s{i}"


def folder(a, s, i):
    return D / key(a, s, i)


def run_dir(p):
    return p


def data(p):
    with np.load(p / "evaluation_private.npz") as z:
        q = {k: z[k] for k in z.files}
    w, o = q["windows"], q["offsets"]
    identity = read(p / "evaluation_manifest.json")
    assert (
        hashlib.sha256(w.astype("u1").tobytes() + o.astype("<i8").tobytes()).hexdigest()
        == identity["window_sha256"]
    )
    assert w.shape == (6200, 288) and ((o >= 0) & (o <= 192)).all()
    assert np.array_equal(q["tiers"], np.r_[np.repeat(TIERS, 50), np.full(6000, -1)])
    assert np.unique(q["host_ids"]).size == 6200
    assert np.array_equal(np.sort(q["external_order"]), np.arange(6000))
    idx = (np.arange(len(w))[:, None], o[:, None] + np.arange(96))
    q["seqs"] = w[idx]
    assert len(set(map(bytes, q["seqs"].astype("u1")))) == 6200
    tmp = q["hosts"].copy()
    tmp[idx] = q["seqs"]
    assert np.array_equal(tmp, w)
    return q


def score(p, kind):
    ident = read(p / kind / "identity.json")
    assert all(ident[k] == v for k, v in read(p / "evaluation_manifest.json").items())
    x = np.concatenate([read(p / kind / f"batch_{j:05d}.json") for j in range(0, 6200, 16)])
    assert x.shape == (6200,) and np.isfinite(x).all()
    return x


def gain(p):
    return score(p, "pretrained") - score(p, "finetuned")


def cutoff(v, rank=2971):
    return float(np.sort(v[CAL])[rank - 1])
