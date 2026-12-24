"""Phased NT audit. Only calibration negatives change. No record-level exports."""

from pathlib import Path
import numpy as np
import torch
from pilot2 import nt
from pilot2.score import score_pll
from .nt_panel import W, runpath, config, sha, read, save
from .layout import CAL, TEST, TIERS


@torch.no_grad()
def pll(model, voc, w, offset):
    # Mask one overlapping token per forward row. Include BOS in model indices.
    tokens = voc.encode(w.astype("i8"))
    assert np.array_equal(w, voc.decode(tokens))
    total = []
    for start in range(0, len(w), 16):
        x = tokens[start : start + 16]
        o = offset[start : start + 16, None]
        pos = np.arange(48) * 6
        overlap = (np.minimum(o + 96, pos + 6) - np.maximum(o, pos)).clip(min=0)
        assert np.all(overlap.sum(1) == 96)
        rows, k = np.nonzero(overlap)
        ids = torch.as_tensor(np.column_stack([np.full(len(x), voc.bos_id), x]), device="cuda")
        row = torch.arange(len(rows), device="cuda")
        col = torch.as_tensor(k + 1, device="cuda")
        inp = ids[rows].clone()
        truth = inp[row, col].clone()
        inp[row, col] = voc.mask_id
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(inp)[row, col].float()
        bits = -torch.log_softmax(y, dim=-1)[row, truth].cpu().numpy() / np.log(2.0)
        total.extend(np.bincount(rows, weights=bits * overlap[rows, k] / 576.0))
    out = np.array(total)
    assert len(out) == len(w) and np.isfinite(out).all()
    return out


def cache(d, model, voc, panel, info):
    d.mkdir(exist_ok=True)
    meta = d / "score_identity.json"
    if meta.exists():
        assert read(meta) == info
    else:
        save(meta, info)
    m = panel["matched"]
    alt = panel["swapped"]
    o = panel["offsets"]
    # Check the 16-token aligned scoring rule against the existing implementation.
    idx = np.where(o % 6 == 0)[0][0]
    a = int(o[idx] // 6)
    ref = (
        -score_pll(
            model,
            voc,
            torch.as_tensor(voc.encode(m[idx : idx + 1].astype("i8")), device="cuda"),
            slice(a, a + 16),
        ).item()
        / 96
    )
    assert abs(pll(model, voc, m[idx : idx + 1], o[idx : idx + 1])[0] - ref) < 1e-5
    vals = []
    for label, w, lo, hi in [("matched", m, 0, 6200), ("swapped", alt, 192, 3200)]:
        scores = []
        for j in range(lo, hi, 320):
            end = min(j + 320, hi)
            path = d / f"{label}_{j}.json"
            if not path.exists():
                save(path, pll(model, voc, w[j:end], o[j:end]).tolist())
            v = read(path)
            assert len(v) == end - j and np.isfinite(v).all()
            scores.extend(v)
            if (j - lo) % 1600 == 0:
                print(d.name, label, end, flush=True)
        vals.append(np.array(scores))
    assert np.array_equal(vals[0][192:200], vals[1][:8])
    return vals[0], vals[1][8:]


def counts(pre, post, tiers):
    result = {}
    for name, pair in [
        ("base", [-x for x in pre]),
        ("loss", [-x for x in post]),
        ("gain", [x - y for x, y in zip(pre, post)]),
    ]:
        x, alt = pair
        result[name] = {}
        for k in (2971, 2998):
            result[name][str(k)] = {}
            for label, c in [("matched", x[CAL]), ("swapped", alt)]:
                assert len(c) == 3000
                cut = float(sorted(c)[k - 1])
                result[name][str(k)][label] = dict(
                    cut=cut,
                    fp=int(sum(x[TEST] > cut)),
                    hits=[int(sum(x[tiers == t] > cut)) for t in TIERS],
                )
    return result


def evaluate(arm, size, seeds):
    path = Path(nt.ROOT) / nt.SIZES[size]
    panelpath = W / f"panel_{arm}.npz"
    fp = sha(panelpath)
    assert fp == read(W / f"panel_{arm}.json")["panel"]
    with np.load(panelpath, allow_pickle=False) as z:
        panel = {k: z[k] for k in z.files}
    model, _ = nt.load(size, False, "cuda:0")
    model.eval()
    voc = nt.NTVocab(path).to("cuda:0")
    ident = dict(
        panel=fp,
        model=sha(path / "pytorch_model.bin"),
        vocab=sha(path / "vocab.txt"),
        scorer=sha(Path(__file__)),
        nt=sha(Path(nt.__file__)),
    )
    pre = cache(W / f"base_{arm}_{size}", model, voc, panel, ident)
    for i in seeds:
        d = runpath(arm, size, i)
        a = config(arm, size, i)
        wd = d
        assert read(wd / "args.json") == a
        ck = wd / "final.pt"
        wh = sha(ck)
        if arm == "strict":
            assert wh == read(d / "train_done.json")["weights_sha256"]
            assert read(d / "identity.json")["pretrained"] == ident["model"]
        model.hf.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        post = cache(d, model, voc, panel, dict(ident, final=wh))
        r = counts(pre, post, panel["tiers"])
        out = dict(
            arm=arm,
            size=size,
            seed=i,
            epoch=a["epochs"],
            batch=a["batch"],
            accum=a["accum"],
            tiers=list(TIERS),
            weights=wh,
            panel=fp,
            counts=r,
        )
        save(d / "result.json", out)
        print("COMPLETE", d.name, r["gain"]["2971"], flush=True)
