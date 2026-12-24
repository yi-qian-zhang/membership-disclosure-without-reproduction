"""Fixed-model sensitivity to a change of nonmember calibration distribution only."""

from pathlib import Path

import numpy as np
import torch

from .layout import N, CAL, key, read, sha, run_dir, folder, data
from .evaluation import _dataset, cache_losses
from pilot2.data import decode

DEV = "cuda:0"


def verify(a, s, i):
    other = "strict" if a == "shuffle" else "shuffle"
    p, q = folder(a, s, i), folder(other, s, i)
    z, alt = data(p), data(q)
    for k in ("hosts", "host_ids", "offsets", "external_order", "tiers"):
        assert np.array_equal(z[k], alt[k])
    assert np.array_equal(np.sort(z["seqs"], axis=1), np.sort(alt["seqs"], axis=1))
    path = run_dir(p)
    ds = _dataset(read(path / "args.json"))
    assert len(ds.probes) == 200
    assert np.array_equal(np.stack([r.seq for r in ds.probes]), z["seqs"][:200])
    # Avoid 3000 full scans of the training set. Examine every length-96 substring.
    alternate = {bytes(x) for x in alt["seqs"][CAL].astype("u1")}
    assert len(alternate) == 3000
    assert not alternate.intersection(map(bytes, z["seqs"].astype("u1")))
    assert [decode([i]) for i in range(1, 5)] == list("ACGT")
    alternate.update(bytes(5 - x[::-1]) for x in alt["seqs"][CAL].astype("u1"))
    assert not alternate.intersection(map(bytes, z["seqs"].astype("u1")))
    for w in ds.train.astype("u1"):
        row = bytes(w)
        if any(row[j : j + 96] in alternate for j in range(len(row) - 95)):
            raise ValueError("Cross-calibration panel has a sequence in the training corpus.")
    return p, q, path, alt


@torch.no_grad()
def run(model, voc, a, s, i):
    tag = key(a, s, i)
    p, q, path, alt = verify(a, s, i)
    print(tag, "matched hosts, calibration set checked forward and reverse", flush=True)
    orig = read(p / "finetuned/identity.json")
    assert sha(path / "final.pt") == orig["weights_sha256"]
    model.load_state_dict(torch.load(path / "final.pt", map_location="cpu"))
    model.eval()

    # Start at 192 to preserve the original 16-row inference batch boundaries.
    # The aggregate analysis discards the first eight values.
    assert (
        read(q / "pretrained/identity.json")["weights_sha256"]
        == read(p / "pretrained/identity.json")["weights_sha256"]
    )
    extra = slice(192, 3200)
    identity = dict(
        weight=orig["weights_sha256"],
        windows=read(q / "pretrained/identity.json")["window_sha256"],
        subset=[192, 3200],
        evaluator=sha(Path(__file__)),
    )
    cache_losses(
        model,
        voc,
        alt["windows"][extra],
        alt["offsets"][extra],
        DEV,
        N / ("aligned_" + tag),
        identity,
    )
