"""Restartable DNABERT-2 replication, additive to the historical training code."""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from pilot2 import dnabert2 as bpe
from .records import digest


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def provenance(a):
    files = [
        __file__,
        bpe.__file__,
        "pilot2/real_data.py",
        "pilot2/data.py",
        "pilot2/human_canary.py",
        "pilot2/rescore.py",
    ]
    return {
        "args": a,
        "source_hashes": {str(p): digest(p) for p in files},
        "canary_sha256": digest(a["canary_npz"]),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def train(model, voc, ds, device, out, a, stop_after=None):
    """Same updates as dnabert2.train; epoch-boundary optimizer/RNG persistence."""
    seed, epochs, lr, batch, accum = (a[k] for k in ("seed", "epochs", "lr", "batch", "accum"))
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = [voc.encode_nt(w)[0] for w in ds.train]
    warm = int(0.1 * math.ceil(len(enc) / batch / accum) * epochs)
    lr_at = lambda s: lr * (0.1 + 0.9 * (s + 1) / max(1, warm)) if s < warm else lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    current = out / "resume.pt"
    previous = out / "resume_previous.pt"
    prov = provenance(a)
    step = start = 0
    elapsed = 0.0
    if current.exists() or previous.exists():
        state = None
        for p in (current, previous):
            if p.exists():
                try:
                    state = torch.load(p, map_location="cpu")
                    break
                except (RuntimeError, EOFError, OSError) as e:
                    print("Unreadable resume file:", p, repr(e), flush=True)
        assert state is not None, "No readable restart state"
        assert state["provenance"] == prov, "Resume configuration/code/input drift"
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, step, elapsed = state["epoch"], state["step"], state["elapsed"]
        rng.bit_generator.state = state["numpy_rng"]
        gen.set_state(state["mask_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print("Resumed epoch", start, "step", step, flush=True)
    model.train()
    t0 = time.time()
    saves = {int(x) for x in a["save_epochs"].split(",")}
    with open(out / "train_log.jsonl", "a") as log:
        for ep in range(start + 1, epochs + 1):
            order = rng.permutation(len(enc))
            total_loss = n = 0
            for i in range(0, len(order), batch * accum):
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                opt.zero_grad(set_to_none=True)
                for k in range(accum):
                    ix = order[i + k * batch : i + (k + 1) * batch]
                    if not len(ix):
                        continue
                    ids, am = voc.pad_batch([enc[j] for j in ix], device)
                    loss = bpe.mlm_loss(model, voc, ids, am, a["mask_rate"], gen)
                    assert torch.isfinite(loss), "Nonfinite training loss"
                    (loss / accum).backward()
                    total_loss += loss.item()
                    n += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
            entry = {
                "epoch": ep,
                "train_loss": total_loss / max(1, n),
                "lr": lr_at(step),
                "sec": elapsed + time.time() - t0,
                "step": step,
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)
            if ep in saves:
                atomic_save(model.state_dict(), out / f"ep{ep}.pt")
            if ep % 5 == 0 or ep in saves or ep == epochs or ep == stop_after:
                value = {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "epoch": ep,
                    "step": step,
                    "elapsed": entry["sec"],
                    "numpy_rng": rng.bit_generator.state,
                    "mask_rng": gen.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device),
                    "provenance": prov,
                }
                # Write the new state completely before rotating the last good state.
                staging = out / "resume_next.pt"
                atomic_save(value, staging)
                if current.exists():
                    os.replace(current, previous)
                os.replace(staging, current)
            if ep == stop_after:
                return
    model.eval()
    atomic_save(model.state_dict(), out / "final.pt")
    atomic_json(
        {
            "epochs": epochs,
            "steps": step,
            "train_sec": elapsed + time.time() - t0,
            "n_params": sum(p.numel() for p in model.parameters()),
            "provenance": prov,
        },
        out / "train_summary.json",
    )
