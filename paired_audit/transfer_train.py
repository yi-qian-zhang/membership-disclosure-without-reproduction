"""Train NT 250M locally on the shuffled panel."""

import time
from pathlib import Path
import numpy as np
import torch
from .nt_panel import W, config, runpath, compare_meta, _dataset, folder, run_dir, sha, read, save
from pilot2 import nt
from .training import atomic_save


def train(i):
    a = config("strict", "250m", i)
    src = folder("shuffle", 1234, i)
    d = W / "transfer" / f"shuffle{i}"
    d.mkdir(exist_ok=True)
    a.update(out=str(d), canary_npz=str(src / "strict_train400.npz"))
    assert sha(Path(a["canary_npz"])) == read(src / "evaluation_manifest.json")["canary_sha256"]
    panel = dict(panel=sha(src / "evaluation_private.npz"))
    ds = _dataset(a)
    compare_meta(ds, src)
    path = Path(nt.ROOT) / nt.SIZES["250m"]
    info = dict(
        args=a,
        panel=panel["panel"],
        code=sha(Path(__file__)),
        nt=sha(Path(nt.__file__)),
        pretrained=sha(path / "pytorch_model.bin"),
        vocab=sha(path / "vocab.txt"),
    )
    if (d / "identity.json").exists():
        assert info == read(d / "identity.json")
    else:
        save(d / "identity.json", info)
        save(d / "args.json", a)
        ds.save_meta(d / "data_meta.json")
    if (d / "train_done.json").exists():
        assert sha(d / "final.pt") == read(d / "train_done.json")["weights_sha256"]
        return
    dev = "cuda:0"
    assert torch.cuda.device_count() == 1

    torch.manual_seed(i)
    model, _ = nt.load("250m", False, dev)
    voc = nt.NTVocab(path).to(dev)
    tok = voc.encode(ds.train)
    assert np.array_equal(voc.decode(tok), ds.train)
    ids = torch.from_numpy(np.column_stack([np.full(len(tok), voc.bos_id), tok]))
    gen = torch.Generator(device=dev).manual_seed(i)
    rng = np.random.default_rng(i)
    opt = torch.optim.AdamW(model.parameters(), lr=a["lr"], weight_decay=0.01)
    ck = d / "resume.pt"
    start = 0
    if ck.exists():
        r = torch.load(ck, map_location="cpu")
        assert r["info"] == info
        model.hf.load_state_dict(r["state"])
        opt.load_state_dict(r["optimizer"])
        gen.set_state(r["gen"])
        rng.bit_generator.state = r["rng"]
        torch.set_rng_state(r["cpu"])
        torch.cuda.set_rng_state(r["gpu"])
        start = r["epoch"]
        del r
    print("START", i, start, flush=True)
    for epoch in range(start + 1, 51):
        tick = time.monotonic()
        model.train()
        opt.zero_grad(set_to_none=True)
        order = rng.permutation(len(ids))
        total = steps = 0
        # Mirror original nt.py: no update on the final incomplete accumulation.
        for j, b in enumerate(range(0, len(order), 8), 1):
            x = ids[order[b : b + 8]].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nt.mlm_loss(model, voc, x, 0.15, gen)
            assert torch.isfinite(loss)
            (loss / 2).backward()
            if j % 2 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
            total += loss.item()
        assert steps == 378 and j == 757
        row = dict(epoch=epoch, steps=steps, loss=total / j, seconds=time.monotonic() - tick)
        save(d / f"epoch{epoch}.json", row)
        print(i, row, flush=True)
        if epoch in (15, 30, 50):
            atomic_save(
                model.hf.state_dict(), d / ("final.pt" if epoch == 50 else f"ckpt_ep{epoch}.pt")
            )
        if epoch % 5 == 0 and epoch < 50:
            atomic_save(
                dict(
                    info=info,
                    epoch=epoch,
                    state=model.hf.state_dict(),
                    optimizer=opt.state_dict(),
                    gen=gen.get_state(),
                    rng=rng.bit_generator.state,
                    cpu=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                ),
                ck,
            )
    save(d / "train_done.json", dict(epochs=50, steps=50 * 378, weights_sha256=sha(d / "final.pt")))
    print("COMPLETE TRAIN", i, flush=True)

if __name__ == "__main__":
    if not __debug__ or W.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Use a private AUDIT_WORK outside this checkout and enable assertions")
    (W / "transfer").mkdir(exist_ok=True, mode=0o700)
    for seed in range(3):
        train(seed)
