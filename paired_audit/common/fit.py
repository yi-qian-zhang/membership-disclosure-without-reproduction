"""Common update schedule for both families. Each invocation owns one private run."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from pilot2 import dnabert2 as bpe
from pilot2 import nt

from ..layout import read, save, sha
from ..training import atomic_save
from .paths import D, R

EPOCHS = (5, 10, 15, 20, 30, 40, 50)
dev = "cuda:0"


def source(k, arm):
    return (D if arm == "dinuc" else R) / f"{k}_{arm}.npz"


def load(m):
    if m == "B":
        return bpe.load_model(dev, False)
    model, _ = nt.load("250m", False, dev)
    return model, nt.NTVocab(Path(nt.ROOT) / nt.SIZES["250m"]).to(dev)


def fit(k, arm, m, i):
    d = D / f"{k}_{arm}_{m}{i}"
    d.mkdir(exist_ok=True)
    if (d / "done.json").exists():
        return
    assert torch.cuda.device_count() == 1 and m in "BN"
    torch.cuda.set_per_process_memory_fraction(0.45, 0)
    torch.manual_seed(i)
    src = source(k, arm)
    assert read(D / f"panel{k}.json")[arm] == sha(src)
    train = np.load(src)["train"]
    cfg = dict(
        panel=sha(src),
        code=sha(Path(__file__)),
        model=m,
        seed=i,
        epochs=50,
        lr=2e-5,
        warmup=5,
        mask=0.15,
        batch=8,
        accum=2,
        steps=378,
    )
    save(d / "settings.json", cfg)
    model, voc = load(m)
    if m == "B":
        enc = [voc.encode_nt(w)[0] for w in train]
    else:
        tok = voc.encode(train)
        assert np.array_equal(voc.decode(tok), train)
        ids = torch.from_numpy(
            np.column_stack([np.full(len(tok), voc.bos_id), tok])
        ).to(dev)
    rng = np.random.default_rng(i)
    gen = torch.Generator(device=dev).manual_seed(i)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    ck = d / "resume.pt"
    start = 0
    if ck.exists():
        r = torch.load(ck, map_location="cpu")
        assert r["cfg"] == cfg
        model.load_state_dict(r["weights"])
        opt.load_state_dict(r["opt"])
        rng.bit_generator.state = r["rng"]
        gen.set_state(r["gen"])
        torch.set_rng_state(r["cpu"])
        torch.cuda.set_rng_state(r["cuda"])
        start = r["epoch"]
        del r
    print("start", d.name, start, flush=True)
    for e in range(start + 1, 51):
        tick = time.monotonic()
        model.train()
        total = 0.0
        indices = rng.permutation(len(train))[: 378 * 16].reshape(378, 2, 8)
        for j, pair in enumerate(indices):
            lr = cfg["lr"] * min(1.0, 0.1 + 0.9 * ((e - 1) * 378 + j + 1) / (5 * 378))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            for batch in pair:
                if m == "B":
                    x, am = voc.pad_batch([enc[a] for a in batch], dev)
                    loss = bpe.mlm_loss(model, voc, x, am, cfg["mask"], gen)
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = nt.mlm_loss(model, voc, ids[batch], cfg["mask"], gen)
                (loss / 2).backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if e == start + 1 and j in (0, 100):
                print(
                    "update",
                    j + 1,
                    "loss",
                    total / (2 * (j + 1)),
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
        if e in EPOCHS:
            atomic_save(model.state_dict(), d / f"ep{e}.pt")
        if e % 5 == 0 and e < 50:
            atomic_save(
                dict(
                    cfg=cfg,
                    epoch=e,
                    weights=model.state_dict(),
                    opt=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    gen=gen.get_state(),
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
                ck,
            )
        row = dict(
            epoch=e,
            steps=e * 378,
            loss=total / 756,
            lr=lr,
            seconds=time.monotonic() - tick,
        )
        save(d / f"epoch{e}.json", row)
        print(d.name, row, flush=True)
    save(
        d / "done.json",
        dict(epochs=50, steps=18900, panel=cfg["panel"], final=sha(d / "ep50.pt")),
    )


if __name__ == "__main__":
    k, arm, m, i = sys.argv[1:]
    fit(k, arm, m, int(i))
