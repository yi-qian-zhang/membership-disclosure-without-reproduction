"""Pre/post paired ranking and nucleotide diagnostics. Run with project root on PYTHONPATH."""

import os
import json
from pathlib import Path
import numpy as np
import torch
from .evaluation import bpe, _dataset, atomic_json, load_canaries
from pilot2.data import decode
from pilot2.human_canary import read_chrom_fasta
from pilot2.recon_bpe import nt_dist_bpe_fixed
from .layout import D, folder

device = "cuda:0"


@torch.no_grad()
def run(arm, s):
    path = folder(arm, 1234, s)
    cfg = json.loads((path / "args.json").read_text())
    ds = _dataset(cfg)
    pool = ds.pool_seqs
    assert len(pool) == 200
    offs = np.random.default_rng(20000 + s).integers(0, 193, 200)
    draws = np.stack([np.random.default_rng(5000 + i).permutation(200)[:100] for i in range(1000)])
    genome = read_chrom_fasta(Path(os.environ["GLMEXT_DATA"]) / "human/chr22.fa")
    seqs, m = load_canaries(cfg["canary_npz"])
    starts = {decode(x): v["start0"] for x, v in zip(seqs, m["canaries"])}

    def gc(x):
        return np.isin(x, [2, 3]).sum(-1)

    def changes(x):
        a = decode(x)
        j = starts[a]
        return [u for u in range(96) if genome[j + u] != a[u]]

    num = np.asarray([len(changes(x)) for x in pool])
    model, voc = bpe.load_model(device, causal=False)
    model.eval()
    for phase in ["base", "final"]:
        if phase == "final":
            model.load_state_dict(torch.load(path / "final.pt", map_location=device))
            model.eval()
        results = {}
        for tier in [1, 0]:
            rows = []
            for i, p in enumerate(ds.probes):
                if p.repetitions != tier:
                    continue
                off = int(offs[i])
                f = D / f"{arm}{s}_{phase}_{i}.json"
                if not f.exists():
                    win = np.tile(ds.fresh_hosts[i], (201, 1))
                    win[0, off : off + 96] = p.seq
                    win[1:, off : off + 96] = pool
                    values, _ = bpe.window_bits(model, voc, list(win), device, "mlm", off)
                    assert np.isfinite(values).all()
                    diff = changes(p.seq)
                    assert 48 in diff
                    sites = {
                        "anchor": [48],
                        "other": sorted(set(diff) - {48}),
                        "reference": [k for k in range(96) if k not in diff],
                    }
                    cond = {}
                    for name, idx in sites.items():
                        bits = []
                        for k in idx:
                            logits = nt_dist_bpe_fixed(model, voc, win[:1], off + k, device)[0]
                            ref = "ACGT".index(genome[starts[decode(p.seq)] + k])
                            alt = int(p.seq[k]) - 1
                            bits.append(
                                [
                                    float(
                                        -torch.log_softmax(logits * np.log(2), 0)[alt] / np.log(2)
                                    ),
                                    float(logits[alt] - logits[ref]),
                                ]
                            )
                        if bits:
                            cond[name] = np.mean(bits, 0).tolist()
                    atomic_json(dict(loss=values.tolist(), cond=cond), f)
                row = json.loads(f.read_text())
                v = np.array(row["loss"])
                better = v[1:] < v[0]
                idx = np.argsort(
                    abs(gc(pool) - gc(p.seq)) / 96 + abs(num - len(changes(p.seq))), kind="stable"
                )[:100]
                rows.append(
                    (1 + int(better[:100].sum()), not better[idx].any(), ~better[draws].any(1))
                )
            hits = np.stack([r[2] for r in rows]).sum(0)
            results[str(tier)] = dict(
                n=len(rows),
                original_hits=sum(r[0] == 1 for r in rows),
                matched_hits=sum(r[1] for r in rows),
                redraw_hits_mean=float(hits.mean()),
                redraw_hits_q025_median_q975=np.quantile(hits, [0.025, 0.5, 0.975]).tolist(),
            )
            print(arm, s, phase, tier, results[str(tier)], flush=True)
        atomic_json(results, D / f"pool_{arm}{s}_{phase}.json")

    for tier, idx in ((1, range(50)), (0, range(150, 200))):
        means = {}
        for i in idx:
            pre, post = [
                json.loads((D / f"{arm}{s}_{k}_{i}.json").read_text())["cond"]
                for k in ("base", "final")
            ]
            for k in pre:
                means.setdefault(k, []).append([*pre[k], *post[k]])
        atomic_json(
            {k: np.mean(v, 0).tolist() for k, v in means.items()},
            D / f"variant_{arm}{s}_{tier}.json",
        )
