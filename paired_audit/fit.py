"""Local fits for phased records, within-record shuffles and the original panel."""

import json
import os
from pathlib import Path
import numpy as np
import torch
from .training import train, atomic_json, bpe
from pilot2.rescore import _dataset
from .evaluation import prepare, metric, cache_losses, digest
from pilot2.human_canary import load_canaries

from .layout import D, PAIRS, read


def fit(seed, split, arm):
    assert arm in ("strict", "shuffle", "historical") and (split, seed) in PAIRS
    assert split == 1234 or arm != "historical"
    assert torch.cuda.device_count() == 1
    data = Path(os.environ["GLMEXT_DATA"]) / "reviewer_20261030_v1"
    out = D / f"{arm}_{split}_s{seed}"
    out.mkdir(exist_ok=True, parents=True)
    canary = (
        data / "strict_train400.npz"
        if arm != "historical"
        else data.parent / "human/canaries_chr22.npz"
    )
    a = dict(
        seed=seed,
        gpu=0,
        n_train=5000,
        probes_per_tier=50,
        tiers="1,4,16",
        n_nonmember=50,
        data_seed=split,
        probe_offset="random",
        data="human",
        fasta=None,
        epochs=150,
        lr=2e-5,
        batch=8,
        accum=2,
        objective="mlm",
        mask_rate=0.15,
        pool=100,
        keep_ckpt=False,
        drop_ckpt=False,
        save_epochs="15,30,50,80,120,150",
        snapshot_probes=50,
        score_epoch0=False,
        smoke=False,
        downstream=False,
        downstream_tasks=None,
        out=str(out),
        canary_npz=str(canary),
    )
    base = _dataset(a)
    ext = data / (
        "positional_external6000.npz" if arm == "historical" else "strict_external6000.npz"
    )
    if arm == "shuffle":
        rng = np.random.default_rng(12222026)
        for src in (Path(a["canary_npz"]), ext):
            x, _ = load_canaries(src)
            y = np.stack([rng.permutation(row) for row in x])
            assert (np.sort(x, axis=1) == np.sort(y, axis=1)).all()
            dest = out / src.name
            if not dest.exists():
                np.savez_compressed(dest, seqs=y, meta=json.dumps({"type": "shuffled"}))
            assert np.array_equal(load_canaries(dest)[0], y)
        a["canary_npz"] = str(out / Path(a["canary_npz"]).name)
        ext = out / ext.name
    ds, w, h, o, t, info = prepare(a, ext, out)
    assert len(np.unique(np.stack([row[i : i + 96] for row, i in zip(w, o)]), axis=0)) == 6200
    for p, q in zip(ds.probes, base.probes):
        assert p.offsets == q.offsets and p.host_rows == q.host_rows
        for j, i in zip(p.host_rows, p.offsets):
            z = ds.train[j].copy()
            z[i : i + 96] = q.seq
            assert np.array_equal(z, base.train[j])
    # Exclude accidental exact and reverse-complement matches for nonmembers.
    from pilot2.data import decode

    corpus = "|".join(map(decode, ds.train))
    for row, i, tier in zip(w, o, t):
        if tier <= 0:
            seq = decode(row[i : i + 96])
            assert (
                seq not in corpus
                and seq.translate(str.maketrans("ACGT", "TGCA"))[::-1] not in corpus
            )
    if (out / "args.json").exists():
        assert read(out / "args.json") == a
    else:
        atomic_json(a, out / "args.json")
        ds.save_meta(out / "data_meta.json")
    device = "cuda:0"
    model, voc = bpe.load_model(device, causal=False)
    print("paired checks passed", out, flush=True)
    if not (out / "final.pt").exists():
        train(model, voc, ds, device, out, a)
    del model, voc
    model, voc = bpe.load_model(device, causal=False)
    model.eval()

    def score(key, weights):
        return cache_losses(
            model, voc, w, o, device, out / key, dict(info, weights_sha256=digest(weights))
        )

    pre = score("pretrained", Path(bpe.MODEL_DIR) / "pytorch_model.bin")
    model.load_state_dict(torch.load(out / "final.pt", map_location=device))
    model.eval()
    post = score("finetuned", out / "final.pt")
    atomic_json(
        {k: metric(v, t, 200) for k, v in [("loss", -post), ("gain", pre - post), ("base", -pre)]},
        out / "paired.json",
    )
    print("finished", out, flush=True)
