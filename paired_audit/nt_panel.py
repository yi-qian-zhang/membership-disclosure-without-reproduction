"""Recreate the NT 250M panel on exactly the phased DNABERT-2 records."""

import os
from pathlib import Path

import numpy as np

from .layout import read, save, sha, folder, run_dir, data
from .layout import W
from pilot2.data import decode
from pilot2.human_canary import load_canaries
from pilot2.real_data import load_windows, DATA_PATHS
from pilot2.rescore import _dataset

ROOT = Path(os.environ["GLMEXT_DATA"]) / "reviewer_20261030_v1"


def runpath(arm, size, seed):
    return W / f"nt_{arm}_{size}_s{seed}"


def config(arm, size, seed):
    assert arm == "strict" and size == "250m" and seed in range(3)
    return dict(
        size=size,
        objective="mlm",
        mask_rate=0.15,
        data="human",
        fasta=None,
        n_train=5000,
        n_val=200,
        n_test=200,
        tiers="1,4,16",
        probes_per_tier=50,
        n_nonmember=50,
        data_seed=1234,
        probe_offset="random",
        pool=100,
        floor_n=200,
        epochs=50,
        batch=8,
        accum=2,
        lr=2e-5,
        seed=seed,
        gpu=0,
        save_epochs="15,30,50",
        save_ckpt=True,
        score_epoch0=False,
        canary_npz=str(ROOT / "strict_train400.npz"),
        out=str(runpath(arm, size, seed)),
    )


def compare_meta(ds, path):
    meta = read(path / "data_meta.json")
    assert [meta[k] for k in ["n_train", "n_val", "n_test"]] == [
        len(ds.train),
        len(ds.val),
        len(ds.test),
    ]
    assert len(meta["probes"]) == len(ds.probes) == 200
    for p, r in zip(ds.probes, meta["probes"]):
        assert p.probe_id == r["probe_id"] and p.repetitions == r["repetitions"]
        assert (
            decode(p.seq) == r["seq"]
            and p.host_rows == r["host_rows"]
            and p.offsets == r["offsets"]
        )


def build(arm):
    a = config(arm, "250m", 0)
    ds = _dataset(a)
    meta = read(ROOT / "manifest.json")
    common = ROOT / (
        "strict_external6000.npz" if arm == "strict" else "positional_external6000.npz"
    )
    assert sha(common) == meta["pools"][arm + "_external"]["sha256"]
    assert sha(Path(a["canary_npz"])) == (
        meta["pools"]["strict_training"]["sha256"]
        if arm == "strict"
        else meta["source"]["historical_canary_sha256"]
    )
    assert sha(Path(DATA_PATHS["human"])) == meta["source"]["fasta_sha256"]
    for i in range(3):
        compare_meta(ds, run_dir(folder("strict", 1234, i)))
    ext, _ = load_canaries(common)
    seqs = np.stack([p.seq for p in ds.probes])
    assert len(ds.train) == 6050 and seqs.shape == (200, 96) and ext.shape == (6000, 96)
    all_w = load_windows(DATA_PATHS["human"])
    rng = np.random.default_rng(a["data_seed"])
    rng.permutation(400)
    perm = rng.permutation(len(all_w))
    boundary = a["n_train"] + len(ds.val) + len(ds.test) + sum(p.repetitions for p in ds.probes)
    forbidden = {bytes(row) for row in all_w[perm[:boundary]].astype("u1")}
    eligible = [j for j in perm[boundary:] if bytes(all_w[j].astype("u1")) not in forbidden]
    ev = np.random.default_rng(20261030)
    order = ev.permutation(len(ext))
    hosts = all_w[ev.choice(eligible, 6200, replace=False)].copy()
    offsets = ev.integers(0, 193, size=6200)
    records = np.concatenate((seqs, ext[order]))
    tiers = np.array([p.repetitions for p in ds.probes] + [-1] * 6000)
    assert np.array_equal(tiers, np.r_[np.repeat([1, 4, 16, 0], 50), np.full(6000, -1)])
    # Use a full 6200-row ordering for both scoring batches. Only 3000
    # calibration records change. Unchanged rows are checked after replay.
    rng = np.random.default_rng(12222026)
    pool, _ = load_canaries(a["canary_npz"])
    assert pool.shape == (400, 96)
    for seq in pool:
        rng.permutation(seq)
    shuffled = np.stack([rng.permutation(seq) for seq in ext])[order[:3000]]
    assert np.array_equal(np.sort(shuffled, 1), np.sort(records[200:3200], 1))
    if arm == "strict":
        for f in [folder("strict", 1234, 0), folder("shuffle", 1234, 0)]:
            ref = data(f)
            assert all(
                np.array_equal(ref[k], v)
                for k, v in [("hosts", hosts), ("offsets", offsets), ("tiers", tiers)]
            )
            if f == folder("strict", 1234, 0):
                assert np.array_equal(ref["seqs"], records)
            else:
                assert np.array_equal(ref["seqs"][200:3200], shuffled)
    assert len(set(map(bytes, np.concatenate((records, shuffled)).astype("u1")))) == 9200
    negatives = np.concatenate((records[150:], shuffled)).astype("u1")
    excluded = set(map(bytes, negatives)) | set(map(bytes, 5 - negatives[:, ::-1]))
    assert not excluded.intersection(map(bytes, records[:150].astype("u1")))
    for row in ds.train.astype("u1"):
        b = bytes(row)
        assert not any(b[i : i + 96] in excluded for i in range(193))
    idx = (np.arange(6200)[:, None], offsets[:, None] + np.arange(96))
    w = hosts.copy()
    w[idx] = records
    swap = w.copy()
    swap[idx[0][200:3200], idx[1][200:3200]] = shuffled
    info = dict(
        boundary=boundary,
        canary=sha(Path(a["canary_npz"])),
        external=sha(common),
        source=sha(Path(__file__)),
        n_train=len(ds.train),
        n_val=len(ds.val),
        n_test=len(ds.test),
    )
    dest = W / f"panel_{arm}.npz"
    if not dest.exists():
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, matched=w.astype("u1"), swapped=swap.astype("u1"), offsets=offsets, tiers=tiers
        )
        tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        for k, x in [("matched", w), ("swapped", swap), ("offsets", offsets), ("tiers", tiers)]:
            assert np.array_equal(z[k], x)
    info["panel"] = sha(dest)
    save(W / f"panel_{arm}.json", info)
    print("VERIFIED", arm, info, flush=True)
