"""Derive the paired audit pools locally, leaving the earlier canaries intact.

Strict haplotypes reproduce one phased chromosome at ALL called SNVs, common included.
Reject windows overlapping indels/multiallelic/filtered/unresolved/duplicate sites.
Positional controls reproduce the historical construction for historical-model calibration.
Raw sequences, coordinates and carrier metadata stay outside the synced repository.
"""

from __future__ import annotations
import argparse
import bisect
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from pilot2.data import PROBE_LEN, encode
from pilot2.human_canary import scan_variants, build_canaries, read_chrom_fasta, load_canaries


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gt_array(fields, n_samples):
    fmt = fields[8].split(":")
    if "GT" not in fmt:
        return None
    k = fmt.index("GT")
    out = []
    for sample in fields[9:]:
        values = sample.split(":")
        if len(values) <= k:
            return None
        gt = values[k]
        if gt in ("0|0", "0/0"):
            out.extend([0, 0])
        elif gt in ("1|1", "1/1"):
            out.extend([1, 1])
        elif gt == "0|1":
            out.extend([0, 1])
        elif gt == "1|0":
            out.extend([1, 0])
        else:
            return None
    return np.array(out, dtype=np.uint8) if len(out) == 2 * n_samples else None


def strict_records(candidates, genome, vcf, seed):
    # Candidate windows are mutually separated by >=1000 nt.
    ordered = sorted(enumerate(candidates), key=lambda z: z[1]["start0"])
    starts = [x["start0"] for _, x in ordered]
    sites = collections.defaultdict(list)
    bad = collections.defaultdict(set)
    samples = None
    with gzip.open(vcf, "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = line.rstrip().split("\t")[9:]
                continue
            head = line.rstrip("\n").split("\t", 9)
            pos = int(head[1]) - 1
            ref, alt = head[3:5]
            end = pos + max(1, len(ref))
            if "<" in alt:
                for kv in head[7].split(";"):
                    if kv.startswith("END="):
                        end = max(end, int(kv[4:]))
            lo = bisect.bisect_right(starts, pos - PROBE_LEN)
            hi = bisect.bisect_left(starts, end)
            if lo >= hi:
                continue
            ids = [ordered[j][0] for j in range(lo, hi)]
            reason = None
            if head[6] not in ("PASS", "."):
                reason = "filtered_site"
            elif len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                reason = "non_biallelic_snv"
            elif genome[pos] != ref:
                reason = "reference_mismatch"
            if reason:
                for i in ids:
                    bad[i].add(reason)
                continue
            fields = head[:9] + head[9].split("\t")
            gt = gt_array(fields, len(samples))
            if gt is None:
                for i in ids:
                    bad[i].add("missing_or_unphased_genotype")
                continue
            for i in ids:
                sites[i].append((pos, ref, alt, gt))
    rng = np.random.default_rng(seed)
    out = []
    for i, c in enumerate(candidates):
        ss = sorted(sites[i], key=lambda x: x[0])
        anchor = c["anchor_pos"] - 1
        if len({x[0] for x in ss}) != len(ss):
            bad[i].add("duplicate_site")
        ag = next((g for p, _, _, g in ss if p == anchor), None)
        if ag is None or not ag.any():
            bad[i].add("unresolved_anchor")
        if bad[i]:
            continue
        carriers = np.flatnonzero(ag)
        ch = int(rng.choice(carriers))
        seq = list(genome[c["start0"] : c["start0"] + PROBE_LEN])
        identical = np.ones(len(ag), dtype=bool)
        variants = []
        for pos, ref, alt, g in ss:
            allele = int(g[ch])
            identical &= g == allele
            if allele:
                seq[pos - c["start0"]] = alt
                variants.append(
                    {
                        "index": pos - c["start0"],
                        "ref": ref,
                        "alt": alt,
                        "pos": pos + 1,
                        "af": float(g.mean()),
                        "rare": bool(g.mean() <= 0.001),
                    }
                )
        assert identical[ch] and len(seq) == PROBE_LEN
        out.append(
            {
                "start0": c["start0"],
                "anchor_pos": c["anchor_pos"],
                "seq": "".join(seq),
                "carrier": samples[ch // 2],
                "carrier_copy": ch % 2,
                "variants": variants,
                "n_sites_unresolved": 0,
                "n_non_snv_sites": 0,
                "n_variant_sites_in_window": len(ss),
                "n_chromosomes_identical": int(identical.sum()),
                "n_individuals_identical": int(identical.reshape(-1, 2).any(1).sum()),
            }
        )
    return out, dict(collections.Counter(reason for reasons in bad.values() for reason in reasons))


def write_pool(path, records, construction, source):
    assert not path.exists(), path
    seqs = np.stack([encode(c["seq"]) for c in records])
    assert len({x.tobytes() for x in seqs}) == len(seqs), "duplicate sequences"
    np.savez_compressed(
        path,
        seqs=seqs,
        meta=json.dumps(
            {
                "construction": construction,
                "canaries": records,
                "n_canaries": len(records),
                "source": source,
                "probe_len": PROBE_LEN,
            }
        ),
    )
    return {"file": str(path), "n": len(records), "sha256": digest(path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.environ.get("GLMEXT_DATA", "data"))
    ap.add_argument("--seed", type=int, default=20261030)
    a = ap.parse_args()
    out = Path(a.out)
    if not __debug__:
        ap.error("Run without -O to enable data validation.")
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        ap.error("Store raw windows outside the checkout.")
    out.mkdir(parents=True, exist_ok=False)
    root = Path(a.data_root) / "human"
    vcf = root / "ALL.chr22.GRCh38.phased.vcf.gz"
    fasta = root / "chr22.fa"
    oldseq, oldmeta = load_canaries(root / "canaries_chr22.npz")
    old = oldmeta["canaries"]
    oldstarts = sorted(x["start0"] for x in old)
    genome = read_chrom_fasta(fasta)
    vv = scan_variants(vcf, 0.001, 5)
    print("rare variants", len(vv), flush=True)
    candidates = build_canaries(vv, genome, n=12000, seed=a.seed, min_gap=1000)

    # Remove all old evaluation records and their local neighborhoods BEFORE allocation.
    def disjoint(c):
        j = bisect.bisect_left(oldstarts, c["start0"])
        return all(
            abs(c["start0"] - oldstarts[k]) >= 1000 for k in (j - 1, j) if 0 <= k < len(oldstarts)
        )

    candidates = [c for c in candidates if disjoint(c)]
    used = {x.tobytes() for x in oldseq}
    unique = []
    for c in candidates:
        key = encode(c["seq"]).tobytes()
        if key not in used:
            unique.append(c)
            used.add(key)
    candidates = unique
    print("disjoint unique candidates", len(candidates), flush=True)
    strict, rejected = strict_records(candidates, genome, vcf, a.seed)
    print("strict SNV haplotypes", len(strict), "rejections", rejected, flush=True)
    seen = set()
    strict = [c for c in strict if not (c["seq"] in seen or seen.add(c["seq"]))]
    assert len(strict) >= 6400 and len(candidates) >= 6000, (len(strict), len(candidates))
    source = {
        "vcf": str(vcf),
        "fasta": str(fasta),
        "vcf_sha256": digest(vcf),
        "fasta_sha256": digest(fasta),
        "historical_canary_sha256": digest(root / "canaries_chr22.npz"),
        "seed": a.seed,
    }
    pools = {}
    pools["strict_training"] = write_pool(
        out / "strict_train400.npz", strict[:400], "strict_phased_SNV", source
    )
    pools["strict_external"] = write_pool(
        out / "strict_external6000.npz", strict[400:6400], "strict_phased_SNV", source
    )
    pools["historical_external"] = write_pool(
        out / "positional_external6000.npz", candidates[:6000], "historical_positional", source
    )
    for records in (strict[:6400], candidates[:6000]):
        ss = sorted(c["start0"] for c in records)
        assert min(np.diff(ss)) >= 1000
    manifest = {
        "source": source,
        "pools": pools,
        "candidate_count": len(candidates),
        "strict_count": len(strict),
        "rejected_windows_by_reason": rejected,
        "training_pool_count": 400,
        "calibration_count": 3000,
        "test_nonmember_count": 3000,
        "interpretation": "Complete 96-nt sequences consistent with phased called SNVs; no overlapping known non-SNV, unresolved or filtered site. Not a clinical genome-validation claim.",
        "code_sha256": digest(__file__),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps({k: v for k, v in manifest.items() if k not in ("source", "pools")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
