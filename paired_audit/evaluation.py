"""Independent-threshold membership audit on strictly held-out hosts.

Raw records and scores stay in the local run directory. Summary files contain aggregates
only. Reference scores are an additional attack, not a correction assumed to work.
"""

import hashlib
import json
import math

import numpy as np
import torch
from scipy.stats import beta, rankdata

from pilot2 import dnabert2 as bpe
from pilot2.human_canary import load_canaries
from pilot2.real_data import load_windows, DATA_PATHS
from pilot2.rescore import _dataset
from .records import digest
from .training import atomic_json


def prepare(a, external, out):
    ds = _dataset(a)
    seqs, _ = load_canaries(external)
    assert len(seqs) == 6000
    all_w = load_windows(a.get("fasta") or DATA_PATHS["human"])
    pool, _ = load_canaries(a["canary_npz"])
    rng = np.random.default_rng(a["data_seed"])
    rng.permutation(len(pool))
    perm = rng.permutation(len(all_w))
    n_selected = a["n_train"] + 400 + sum(p.repetitions for p in ds.probes)
    # Exclude by original window identity AND sequence, including planted host origins.
    forbidden = {w.astype(np.uint8).tobytes() for w in all_w[perm[:n_selected]]}
    eligible = [
        i for i in perm[n_selected:] if all_w[i].astype(np.uint8).tobytes() not in forbidden
    ]
    ev = np.random.default_rng(20261030)
    external_order = ev.permutation(len(seqs))
    probes = np.stack([p.seq for p in ds.probes])
    records = np.concatenate((probes, seqs[external_order]))
    host_ids = ev.choice(eligible, len(records), replace=False)
    hosts = all_w[host_ids].copy()
    offsets = ev.integers(0, 288 - 96 + 1, size=len(records))
    windows = hosts.copy()
    for w, seq, off in zip(windows, records, offsets):
        w[off : off + 96] = seq
    tiers = np.asarray([p.repetitions for p in ds.probes] + [-1] * 6000)
    payload = windows.astype(np.uint8).tobytes() + offsets.astype("<i8").tobytes()
    key = hashlib.sha256(payload).hexdigest()
    info = {
        "window_sha256": key,
        "n_probes": len(probes),
        "n_calibration": 3000,
        "n_test_nonmember": 3000,
        "eval_seed": 20261030,
        "host_condition": "reference windows disjoint from base/val/test/planted host selections",
        "external_sha256": digest(external),
        "canary_sha256": digest(a["canary_npz"]),
        "source_hashes": {p: digest(p) for p in [__file__, bpe.__file__, "pilot2/real_data.py"]},
    }
    if (out / "evaluation_manifest.json").exists():
        assert json.loads((out / "evaluation_manifest.json").read_text()) == info
    else:
        atomic_json(info, out / "evaluation_manifest.json")
        np.savez_compressed(
            out / "evaluation_private.npz",
            windows=windows,
            hosts=hosts,
            offsets=offsets,
            tiers=tiers,
            host_ids=host_ids,
            external_order=external_order,
        )
    return ds, windows, hosts, offsets, tiers, info


@torch.no_grad()
def losses(model, voc, windows, offsets, device):
    enc = [voc.encode_nt(w) for w in windows]
    selected = [bpe._probe_tokens(e[1], int(o))[0] for e, o in zip(enc, offsets)]
    lp = bpe.token_logprobs_pll(
        model, voc, [e[0] for e in enc], device, selected, rows_per_batch=128
    )
    values = []
    for e, tokens, logp, off in zip(enc, selected, lp, offsets):
        total = 0.0
        for token, value in zip(tokens, logp):
            lo, hi = e[1][token]
            total -= float(value) * max(0, min(hi, int(off) + 96) - max(lo, int(off))) / (hi - lo)
        values.append(total / 96.0)
    values = np.asarray(values)
    assert np.isfinite(values).all()
    return values


def cache_losses(model, voc, windows, offsets, device, folder, identity):
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "identity.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == identity, "Score cache drift"
    else:
        atomic_json(identity, meta)
    all_values = []
    for start in range(0, len(windows), 16):
        count = min(16, len(windows) - start)
        p = folder / f"batch_{start:05d}.json"
        if p.exists():
            values = np.asarray(json.loads(p.read_text()))
        else:
            values = losses(
                model, voc, windows[start : start + count], offsets[start : start + count], device
            )
            atomic_json(values.tolist(), p)
        assert len(values) == count and np.isfinite(values).all()
        all_values.extend(values.tolist())
        if start % 320 == 0:
            print(folder.name, "scored", start + count, "/", len(windows), flush=True)
    return np.asarray(all_values)


def interval(k, n):
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def fraction(mask):
    n = len(mask)
    k = int(np.sum(mask))
    return {"hits": k, "n": n, "rate": k / n, "clopper_pearson_95": interval(k, n)}


def threshold(calibration, alpha):
    # Exchangeability yields a marginal exceedance bound, NOT a guarantee on
    # the conditional population FPR of this realized calibrated threshold.
    k = math.ceil((len(calibration) + 1) * (1 - alpha))
    assert 1 <= k <= len(calibration)
    return float(np.sort(calibration)[k - 1]), k


def metric(score, tiers, n_probes):
    calibration = score[n_probes : n_probes + 3000]
    negative = score[n_probes + 3000 :]
    assert len(negative) == 3000
    rows = []
    for alpha in (0.01, 0.001):
        cut, k = threshold(calibration, alpha)
        row = {
            "nominal_fpr": alpha,
            "threshold": cut,
            "order_statistic_1based": k,
            "positive_rule": "score > threshold; ties negative",
            "calibration_fpr": fraction(calibration > cut),
            "test_fpr": fraction(negative > cut),
            "tiers": {},
        }
        for tier in (0, 1, 4, 16):
            positive = score[tiers == tier]
            assert len(positive) == 50
            ranks = rankdata(np.concatenate((positive, negative)), method="average")
            auc = (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (
                len(positive) * len(negative)
            )
            row["tiers"][str(tier)] = dict(
                fraction(positive > cut), auc_against_test_nonmembers=float(auc)
            )
        rows.append(row)
    return rows
