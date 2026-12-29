"""Recheck the phased chr19/21 insertion panels. Write only aggregate statistics.

Use one chromosome per process. The FASTA, VCF and saved panel stay local.
The carrier is the diploid sample selected during phased reconstruction.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def recover(chrom, human, panel):
    from pilot2 import human_canary as C
    from pilot2.data import encode
    from pilot2.real_data import load_windows

    if __package__ == "paired_audit":
        from .records import strict_records
    else:
        from pilot2.reviewer_data_1030 import strict_records

    fa = human / f"chr{chrom}.fa"
    vcf = human / f"ALL.chr{chrom}.GRCh38.phased.vcf.gz"
    genome = C.read_chrom_fasta(fa)
    rare = C.scan_variants(vcf, 0.001, 5)
    ac = {(v["pos"], v["alt"]): v["ac"] for v in rare}
    cand = C.build_canaries(rare, genome, 11500, seed=1228, min_gap=1000)
    del rare
    pool, _ = strict_records(cand, genome, vcf, 1228)
    rev = str.maketrans("ACGT", "TGCA")
    seen, unique = set(), []
    for rec in pool:
        seq = rec["seq"]
        key = min(seq, seq.translate(rev)[::-1])
        if key not in seen:
            seen.add(key)
            unique.append(rec)
            if len(unique) == 6400:
                break
    if len(unique) != 6400:
        raise ValueError("Incomplete phased candidate pool")
    rng = np.random.default_rng(1234)
    order = np.r_[rng.permutation(400)[:200], 400 + rng.permutation(6000)]
    records = [unique[i] for i in order]
    x = np.stack([encode(r["seq"]) for r in records])

    # Replay every placement to verify the ordering of all roles and tiers.
    hosts = load_windows(fa)
    rng.shuffle(hosts)
    train, val, w = hosts[:6050], hosts[6050:6250], hosts[6250:12450]
    offsets = rng.integers(193, size=6200)
    copies = np.repeat(np.arange(150), np.repeat([1, 4, 16], 50))
    placements = rng.integers(193, size=len(copies))
    w[np.arange(6200)[:, None], offsets[:, None] + np.arange(96)] = x
    train[5000 + np.arange(len(copies))[:, None], placements[:, None] + np.arange(96)] = x[copies]
    with np.load(panel, allow_pickle=False) as saved:
        for name, value in dict(w=w, train=train, val=val, o=offsets, l=3000).items():
            if not np.array_equal(saved[name], value):
                raise ValueError(f"Panel replay mismatch in {name}")
    counts = np.array([ac[r["anchor_pos"], r["seq"][48]] for r in records], dtype=float)
    if not np.isin(counts, [1, 2, 3, 4, 5]).all():
        raise ValueError("Anchor AC outside the rare-variant range")
    return x, records, counts


def entropy(seq):
    """Bits per trinucleotide, from all 94 overlapping triples."""
    z = seq - 1
    ids = 16 * z[:-2] + 4 * z[1:-1] + z[2:]
    freq = np.bincount(ids)
    p = freq[freq > 0] / len(ids)
    return -np.dot(p, np.log2(p))


def summarize(x, records, counts):
    features = {
        "gc_count": ((x == 2) | (x == 3)).sum(axis=1),
        "anchor_ac": counts,
        "variant_sites": np.array([r["n_variant_sites_in_window"] for r in records]),
        "alt_bases": np.array([len(r["variants"]) for r in records]),
        "trinucleotide_entropy_bits": np.array([entropy(row) for row in x]),
    }
    roles = {"member": slice(0, 50), "calibration": slice(200, 3200), "test": slice(3200, 6200)}
    carriers = {name: [r["carrier"] for r in records[s]] for name, s in roles.items()}
    groups = {}
    for name, s in roles.items():
        groups[name] = {
            "n": len(carriers[name]),
            "distinct_carriers": len(set(carriers[name])),
            "features": {
                key: {"mean": float(a[s].mean()), "sd": float(a[s].std(ddof=1))}
                for key, a in features.items()
            },
        }

    pairs = {}
    for left, right in combinations(roles, 2):
        common = set(carriers[left]) & set(carriers[right])
        smd = {}
        for key in features:
            a, b = [groups[g]["features"][key] for g in (left, right)]
            scale = np.sqrt((a["sd"] ** 2 + b["sd"] ** 2) / 2)
            smd[key] = float((a["mean"] - b["mean"]) / scale)
        pairs[f"{left}_minus_{right}"] = {
            "smd": smd,
            "shared_carriers": len(common),
            "left_records_with_shared_carrier": sum(c in common for c in carriers[left]),
            "right_records_with_shared_carrier": sum(c in common for c in carriers[right]),
        }
    return {"groups": groups, "comparisons": pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chrom", type=int, choices=(19, 21), required=True)
    p.add_argument("--human", type=Path, required=True, help="Directory with FASTA and phased VCF")
    p.add_argument("--panel", type=Path, required=True, help="Saved phased insertion NPZ")
    p.add_argument("--out", type=Path, required=True, help="Aggregate JSON")
    args = p.parse_args()
    measures = summarize(*recover(args.chrom, args.human, args.panel))
    result = {"chromosome": args.chrom, "panel_replay_verified": True, **measures}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
