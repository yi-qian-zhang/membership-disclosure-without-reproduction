"""Join chr22 / frozen promoter utility to the same strict checkpoint and panel."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .layout import PAIRS, TIERS, CAL, TEST, read, save, sha, folder, data, score, run_dir, key
from pilot2 import downstream
from .evaluation import bpe, cache_losses, _dataset

from .layout import W

DEV = "cuda:0"
EPOCHS = (15, 30, 80, 150)


def describe(x, tiers):
    out = {}
    assert x.shape == (6200,) and np.isfinite(x).all()
    for rank in [2971, 2998]:
        cut = float(np.sort(x[CAL])[rank - 1])
        out[str(rank)] = dict(
            threshold=cut,
            fp=int((x[TEST] > cut).sum()),
            counts=[int((x[tiers == t] > cut).sum()) for t in TIERS],
        )
    return out


def batches(d):
    x = np.concatenate([read(d / f"batch_{i:05d}.json") for i in range(0, 6200, 16)])
    assert len(x) == 6200 and np.isfinite(x).all()
    return x


def post_dir(s, i, e):
    if e == 150:
        return folder("strict", s, i) / "finetuned"
    return W / key("strict", s, i) / f"ep{e}"


def inputs(s, i):
    p = folder("strict", s, i)
    d = run_dir(p)
    a = read(d / "args.json")
    z = data(p)
    info = read(p / "evaluation_manifest.json")
    assert (a["data_seed"], a["seed"], a["epochs"]) == (s, i, 150)
    assert sha(Path(a["canary_npz"])) == info["canary_sha256"]
    assert read(d / "train_summary.json")["provenance"]["canary_sha256"] == info["canary_sha256"]
    assert (
        sha(Path(bpe.MODEL_DIR) / "pytorch_model.bin")
        == read(p / "pretrained/identity.json")["weights_sha256"]
    )
    return p, d, a, z, info


def load_checked(model, d, e):
    path = d / f"ep{e}.pt"
    sd = torch.load(path, map_location="cpu")
    if e == 150:
        final = torch.load(d / "final.pt", map_location="cpu")
        assert sd.keys() == final.keys() and all(torch.equal(sd[k], final[k]) for k in sd)
        del final
        path = d / "final.pt"
    model.load_state_dict(sd)
    model.eval()
    return sha(path)


def trajectory(index, model, voc):
    s, i = PAIRS[index]
    tag = key("strict", s, i)
    p, d, a, z, info = inputs(s, i)
    work = W / tag
    work.mkdir(exist_ok=True)
    ds = _dataset(a)
    assert np.array_equal(np.stack([q.seq for q in ds.probes]), z["seqs"][:200])
    assert len(ds.test) == len(ds.val) == 200 and len(ds.train) == 6050
    pre = score(p, "pretrained")
    extra = dict(
        script=sha(Path(__file__)),
        evaluator=sha(Path(downstream.__file__)),
        heldout_sha256=hashlib.sha256(ds.test.astype("u1").tobytes()).hexdigest(),
        gue=[sha(downstream.GUE_DIR / f"prom_300_all_{split}.csv") for split in ["train", "test"]],
    )
    print("START", tag, flush=True)
    for e in EPOCHS:
        wsha = load_checked(model, d, e)
        dst = work / f"curve_{e}.json"
        identity = dict(extra, epoch=e, weights_sha256=wsha, window_sha256=info["window_sha256"])
        if dst.exists():
            assert read(dst)["identity"] == identity
            continue
        cache = post_dir(s, i, e)
        if e != 150:
            post = cache_losses(
                model,
                voc,
                z["windows"],
                z["offsets"],
                DEV,
                cache,
                dict(info, weights_sha256=wsha, scorer=sha(Path(bpe.__file__))),
            )
        else:
            post = batches(cache)
        meta = read(cache / "identity.json")
        assert meta["weights_sha256"] == wsha and meta["window_sha256"] == info["window_sha256"]
        metrics = {
            k: describe(v, z["tiers"])
            for k, v in [("base", -pre), ("loss", -post), ("gain", pre - post)]
        }
        print("SCORED", tag, e, metrics["gain"]["2971"], flush=True)
        floor = bpe.heldout_floor(model, voc, ds.test, DEV, 200, "mlm")
        assert floor["n_windows"] == 200 and floor["positions"] == 288
        probe = downstream.evaluate(
            "bpe", model, voc, DEV, seed=0, tasks=("prom_300_all",), n_train=20000, finetune=False
        )["linear_probe"]
        assert probe["n_train"] == 20000 and probe["n_test"] > 0 and abs(probe["mcc"]) <= 1
        result = dict(
            identity=identity,
            metrics=metrics,
            heldout_bits=floor["bits_per_nt_mean"],
            heldout_sd=floor["bits_per_nt_std"],
            probe=probe,
        )
        save(dst, result)
        print("DONE", tag, e, "PLL", result["heldout_bits"], "MCC", probe["mcc"], flush=True)
    print("COMPLETE", tag, flush=True)
