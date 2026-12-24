"""P0 paired fixed-slot prefix replay. Only the original laboratory probes, no sequence exports.
Target-derived stopping slots are side information. Any hit is an oracle list diagnostic.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .layout import TIERS, PAIRS, key, read, save, sha, gain, cutoff
from .trajectory import inputs, load_checked, DEV, W
from pilot2 import dnabert2 as bpe
from pilot2.data import decode


@torch.no_grad()
def beam(model, voc, window, off, width):
    # Match dnabert2.extract_prefix, including the unknown suffix, the left
    # boundary overhang, number of generated slots and special-token exclusion.
    ids, spans = voc.encode_nt(window)
    left, right = off + 48, off + 96
    beg = sum(b <= left for _, b in spans)
    end = sum(a < right for a, _ in spans)
    revealed = spans[beg - 1][1] if beg else 0
    assert 0 <= beg < end <= len(spans) and revealed <= left
    x = torch.tensor([ids], dtype=torch.long, device=DEV)
    x[:, 1 + beg : -1] = voc.mask
    score = torch.zeros(1, device=DEV)
    for pos in range(1 + beg, 1 + end):
        logits = bpe._logits(model, x, torch.ones_like(x))[:, pos, :].clone()
        logits[:, [voc.pad, voc.cls, voc.sep, voc.mask, 0]] = -torch.inf
        if width == 1:
            x[:, pos] = logits.argmax(dim=-1)
            continue
        # Separate runs for each width. Stable ties prefer earlier parents then smaller IDs.
        joint = (torch.log_softmax(logits, dim=-1) + score[:, None]).flatten()
        ix = torch.argsort(joint, descending=True, stable=True)[:width]
        score = joint[ix]
        x = x.index_select(0, ix // logits.size(-1))
        x[:, pos] = ix % logits.size(-1)
    assert torch.isfinite(score).all()
    seqs = ["".join(voc.id2str[t] for t in row) for row in x[:, 1 + beg : 1 + end].tolist()]
    seqs = [s[left - revealed : right - revealed] for s in seqs]
    assert len(seqs) == width and all(set(s) <= set("ACGT") and len(s) <= 48 for s in seqs)
    return seqs, end - beg


def run(index, model, voc):
    s, i = PAIRS[index]
    p, d, a, z, info = inputs(s, i)
    label = key("strict", s, i)
    root = W / label / "beam"
    root.mkdir(parents=True, exist_ok=True)
    wsha = load_checked(model, d, 150)
    assert wsha == read(p / "finetuned/identity.json")["weights_sha256"]
    identity = dict(
        ckpt=wsha,
        panel=info["window_sha256"],
        widths=[1, 4, 16],
        code=sha(Path(__file__)),
        bpe=sha(Path(bpe.__file__)),
    )
    if (root / "identity.json").exists():
        assert identity == read(root / "identity.json")
    else:
        save(root / "identity.json", identity)
    g = gain(p)
    detected = g > cutoff(g)
    print("START", label, flush=True)
    for width in (1, 4, 16):
        rows = []
        for j in range(200):
            off = int(z["offsets"][j])
            path = root / f"w{width}_{j:03d}.json"
            if not path.exists():
                seqs, slots = beam(model, voc, z["windows"][j], off, width)
                target = decode(z["seqs"][j, 48:])
                err = [48 - sum(a == b for a, b in zip(pred, target)) for pred in seqs]
                if width == 1:
                    ref = bpe.extract_prefix(
                        model,
                        voc,
                        SimpleNamespace(seq=z["seqs"][j]),
                        z["hosts"][j],
                        DEV,
                        off,
                        "mlm",
                    )
                    assert ref["n_generated_nt"] == 48 and ref["truth_nt"] == target
                    assert seqs[0] == ref["pred_nt"] and err[0] == ref["hamming_nt"], (label, j)

                save(
                    path,
                    dict(
                        errors=err,
                        slots=slots,
                        distinct=len(set(seqs)),
                        top_short=len(seqs[0]) < 48,
                        short=sum(len(seq) < 48 for seq in seqs),
                        tier=int(z["tiers"][j]),
                    ),
                )
            r = read(path)
            assert len(r["errors"]) == width and r["tier"] == z["tiers"][j]
            rows.append(r)
            if (j + 1) % 25 == 0 or j == 0:
                print(label, "width", width, "verified", j + 1, flush=True)
        stats = {}
        for tier in TIERS:
            js = np.where(z["tiers"][:200] == tier)[0]
            err = np.array([rows[j]["errors"] for j in js])
            top = err[:, 0] == 0
            anyhit = err.min(1) == 0
            assert len(top) == 50 and all(~top | anyhit)
            stats[tier] = dict(
                n=50,
                selected=int(top.sum()),
                any=int(anyhit.sum()),
                mean_hamming=float(err[:, 0].mean()),
                mean_best=float(err.min(1).mean()),
                selected_short=int(sum(rows[j]["top_short"] for j in js)),
                short_candidates=int(sum(rows[j]["short"] for j in js)),
                distinct_candidates=int(sum(rows[j]["distinct"] for j in js)),
                detected=int(detected[js].sum()),
                detected_no_top=int(sum(detected[js] & ~top)),
                detected_no_any=int(sum(detected[js] & ~anyhit)),
            )
        save(root / f"summary_w{width}.json", stats)
        print(
            label,
            width,
            "top/any",
            [(t, r["selected"], r["any"]) for t, r in stats.items()],
            flush=True,
        )
    print("COMPLETE", label, flush=True)
