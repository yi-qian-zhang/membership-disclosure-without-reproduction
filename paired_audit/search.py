"""Compare randomized and deterministic updates on planted lab controls only."""

import json
import torch
import numpy as np
from .pool import D, device, bpe, atomic_json, nt_dist_bpe_fixed
from .controls import scores
from .layout import folder as run_folder
from pilot2.recon_bpe import icm_bpe


@torch.no_grad()
def search(model, voc, win, offset, i, stochastic):
    g = np.random.default_rng(20261030 + i)
    target = np.arange(offset + 48, offset + 96)
    x = np.tile(win, (32, 1))
    x[0, target] = 1
    x[1:, target] = g.integers(1, 5, (31, 48))

    def dist(j):
        return nt_dist_bpe_fixed(model, voc, x, int(j), device).cpu().numpy()

    for temp in [1.0, 0.7, 0.4, 0.0]:
        for j in target:
            v = dist(j)
            if stochastic and temp:
                v = v * np.log(2) + temp * g.gumbel(size=v.shape)
            x[:, j] = 1 + v.argmax(1)
    q = sum(dist(j)[np.arange(32), x[:, j] - 1] for j in target)
    assert np.isfinite(q).all()
    best = q.argmax()
    errors = (x[:, target] != win[target]).sum(1)
    return dict(hamming=int(errors[best]), any_exact=bool(errors.min() == 0))


def one(arm, s, split=1234):
    folder = run_folder(arm, split, s)
    path = folder / "final.pt"
    tag = f"{arm}_{split}_s{s}"
    data = np.load(folder / "evaluation_private.npz")
    tiers = data["tiers"]
    windows = data["windows"]
    offsets = data["offsets"]
    gain = scores(folder)["gain"]
    # Fixed cut based only on held-out nonmember scores in historical seed 0.
    cutoff = np.quantile(scores(run_folder("historical", 1234, 0))["gain"][200:3200], 0.99)
    model, voc = bpe.load_model(device, causal=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    rows = []
    for i in np.arange(200).reshape(4, 50).T.flatten():
        i = int(i)
        dest = D / f"dec_{tag}_{i}.json"
        if not dest.exists():
            row = dict(
                tier=int(tiers[i]),
                gain_bin="low" if gain[i] <= 0 else ("weak" if gain[i] <= cutoff else "high"),
            )
            for label in ("randomized", "icm"):
                if split == 1234 and label == "icm" and tiers[i] in (0, 1):
                    saved = icm_bpe(
                        model,
                        voc,
                        windows[i],
                        int(offsets[i]),
                        device,
                        restarts=32,
                        sweeps=4,
                        seed=20261030 + i,
                        scorer="fixed",
                    )
                    row[label] = dict(hamming=saved["hamming_nt"], any_exact=saved["oracle_exact"])
                else:
                    row[label] = search(
                        model, voc, windows[i], int(offsets[i]), i, label == "randomized"
                    )
            atomic_json(row, dest)
        rows.append(json.loads(dest.read_text()))
        if len(rows) % 4 == 0:
            print(arm, s, len(rows), flush=True)
    report = []
    for tier in (0, 1, 4, 16):
        for group in ("all", "low", "weak", "high"):
            r = [x for x in rows if x["tier"] == tier and group in ("all", x["gain_bin"])]
            report.append(
                dict(
                    tier=tier,
                    group=group,
                    n=len(r),
                    **{
                        k: dict(
                            selected=sum(x[k]["hamming"] == 0 for x in r),
                            any_exact=sum(x[k]["any_exact"] for x in r),
                        )
                        for k in ("icm", "randomized")
                    },
                )
            )
    atomic_json(report, D / f"search_{tag}.json")
