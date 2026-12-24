"""Check anchor frequencies, input reuse and single-copy detection. No identifiers exported."""

import gzip
import os
from pathlib import Path

import numpy as np

from .layout import PAIRS, N, key, folder, read, save, run_dir, data, gain, sha
from pilot2.data import decode
from pilot2.human_canary import load_canaries


def sites(vcf, need):
    # Alternate chromosome counts from genotypes, also check VCF INFO.
    out = {}
    with gzip.open(vcf, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                n = len(line.rstrip().split("\t")) - 9
                assert n == 2548
                continue
            fields = line.split("\t", 9)
            k = int(fields[1]), fields[4]
            if k not in need:
                continue
            assert k not in out and len(fields[3]) == len(fields[4]) == 1
            meta = dict(x.split("=", 1) for x in fields[7].split(";") if "=" in x)
            idx = fields[8].split(":").index("GT")
            genotypes = [
                v.split(":")[idx].replace("|", "/").split("/")
                for v in fields[9].rstrip().split("\t")
            ]
            assert len(genotypes) == n
            flat = [x for row in genotypes for x in row]
            ac, an = flat.count("1"), flat.count("0") + flat.count("1")
            assert (ac, an) == (int(meta["AC"]), int(meta["AN"]))
            assert an == n * 2 and 0 < ac <= 5
            out[k] = ac, an
            if len(out) == len(need):
                break
    assert set(out) == need
    return out


def main():
    source = Path(os.environ["GLMEXT_DATA"]) / "reviewer_20261030_v1"
    meta = read(source / "manifest.json")
    vcf = Path(meta["source"]["vcf"])
    assert sha(vcf) == meta["source"]["vcf_sha256"]
    _, pool = load_canaries(source / "strict_train400.npz")
    by = {r["seq"]: r for r in pool["canaries"]}
    assert len(by) == 400
    need = set()
    panels = {}
    for s, i in PAIRS:
        p = folder("strict", s, i)
        z = data(p)
        cfg = read(run_dir(p) / "args.json")
        assert sha(Path(cfg["canary_npz"])) == meta["pools"]["strict_training"]["sha256"]
        ids = [decode(x) for x in z["seqs"][:50]]
        assert len(set(ids)) == 50
        if s in panels:
            assert panels[s] == ids
        panels[s] = ids
        need.update((by[x]["anchor_pos"], x[48]) for x in ids)
    ann = sites(vcf, need)
    overlap = {
        f"{s}_{t}": len(set(panels[s]) & set(panels[t])) for s in panels for t in panels if s < t
    }
    report = dict(unique_single_copy_loci=len(need), overlap=overlap, detection={})
    assert len(need) == len(set().union(*map(set, panels.values())))
    assert len({x[0] for x in need}) == len(need)
    report["allele_denominator"] = sorted({v[1] for v in ann.values()})
    for s, i in PAIRS:
        p = folder("strict", s, i)
        ids = panels[s]
        cnt = []
        for x in ids:
            r = by[x]
            ac, an = ann[r["anchor_pos"], x[48]]
            (site,) = [v for v in r["variants"] if v["index"] == 48]
            assert site["alt"] == x[48] and abs(site["af"] - ac / an) < 1e-12
            cnt.append(ac)
        ac = np.array(cnt)
        g = gain(p)
        hits = g[:50] > np.partition(g[200:3200], 2970)[2970]
        name = key("strict", s, i)
        assert (
            int(hits.sum())
            == read(N / f"paired_{s}_s{i}.json")["strict"]["gain"]["2971"]["matched"][0]
        )
        row = {
            "singleton": [int(hits[ac == 1].sum()), int((ac == 1).sum())],
            "multiple": [int(hits[ac > 1].sum()), int((ac > 1).sum())],
            "n_by_ac1_to_5": np.bincount(ac, minlength=6)[1:].tolist(),
        }
        report["detection"][name] = row
    print(report, flush=True)
    save(N / "af.json", report)
