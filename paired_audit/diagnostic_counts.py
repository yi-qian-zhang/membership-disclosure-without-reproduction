"""Summarize existing scores only. No model loading, fitting, or new queries."""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata


def summarize(layout, data_root):
    """Return counts only. Sequence keys and genomic positions never leave this function."""
    pool_file = data_root / "reviewer_20261030_v1" / "strict_train400.npz"
    with np.load(pool_file, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))["canaries"]
    by_seq = {r["seq"]: r for r in meta}
    assert len(by_seq) == 400
    with (data_root / "human" / "chr22.fa").open() as f:
        genome = "".join(line.strip() for line in f if not line.startswith(">")).upper()
    # The same 96 nt sequence can appear in more than one split at a given dose.
    # First average within sequence and dose, then take one difference per sequence.
    by_dose = defaultdict(lambda: defaultdict(list))
    margins, composition, ranks = {}, {}, {}
    extra = dict(gc_null=[], joint_order=[], hidden_composition=[], beam_overlap=[])
    rng = np.random.default_rng(20261224)
    cal = np.arange(200, 3200)
    prior = None
    for split, seed in layout.PAIRS:
        p = layout.folder("strict", split, seed)
        assert layout.sha(pool_file) == layout.read(p / "evaluation_manifest.json")["canary_sha256"]
        z = layout.data(p)
        loss = layout.score(p, "finetuned")
        gain = layout.score(p, "pretrained") - loss
        seqs = ["".join("-ACGT"[int(v)] for v in x) for x in z["seqs"][:200]]
        assert all(x in by_seq for x in seqs)
        if seed == 0:
            for j, seq in enumerate(seqs):
                dose = int(z["tiers"][j])
                if dose in (0, 1):
                    by_dose[seq][dose].append(float(gain[j]))
        # Replay the original random-half baseline in its fixed run and score order.
        gc = np.isin(z["seqs"][cal], [2, 3]).sum(1)
        ordered = cal[np.argsort(gc, kind="stable")]
        for name, scores in (("gain", gain), ("loss", -loss)):
            test = np.sort(scores[3200:6200])

            def gap(ids):
                thresholds = np.partition(scores[ids].reshape(2, 1500), 1485, axis=1)[:, 1485]
                low, high = len(test) - np.searchsorted(test, thresholds, side="right")
                return int(high - low)

            null = [abs(gap(rng.permutation(cal))) for _ in range(4000)]
            extra["gc_null"].append([split, f"s{seed}", name, len(null), gap(ordered),
                                     float(np.percentile(null, 95))])
        root = layout.W / layout.key("strict", split, seed) / "beam"
        hits = [{j for j in range(50) if min(layout.read(root / f"w{w}_{j:03d}.json")["errors"]) == 0}
                for w in (4, 16)]
        union = hits[0] | hits[1]
        flags = set(np.flatnonzero(gain[:50] > np.sort(gain[cal])[-30]))
        extra["beam_overlap"].append([split, f"s{seed}", 50, len(hits[0]), len(hits[1]),
                                      len(hits[0] & hits[1]), len(union), len(flags & union)])
        if split != 1234:
            continue
        if prior is not None:
            assert prior == seqs
        prior = seqs
        for tier, start in ((1, 0), (0, 150)):
            indices = range(start, start + 50)
            assert all(z["tiers"][j] == tier for j in indices)
            if seed == 0:
                one, matches, hidden = 0, 0, 0
                for j in indices:
                    seq = seqs[j]
                    rec = by_seq[seq]
                    off = rec["start0"]
                    ref = genome[off : off + 96]
                    assert len(ref) == 96 and rec["anchor_pos"] == off + 49
                    diff = {k for k, (x, y) in enumerate(zip(seq, ref)) if x != y}
                    assert 48 in diff and diff == {v["index"] for v in rec["variants"]}
                    one += len(diff) == 1
                    hidden += sum(k >= 48 for k in diff) == 1
                    matches += sum(x == y for x, y in zip(seq[48:], ref[48:]))
                extra["hidden_composition"].append([split, tier, 50, hidden])
                composition[str(tier)] = dict(n=len(indices), one_variant=one, matches=matches)
            cells = {}
            for phase in ("base", "final"):
                v = [
                    layout.read(layout.D / f"strict{seed}_{phase}_{j}.json")["cond"]["anchor"][1]
                    for j in indices
                ]
                assert len(v) == 50 and np.isfinite(v).all()
                cells[phase] = dict(
                    higher=sum(x > 0 for x in v), tied=sum(x == 0 for x in v),
                    lower=sum(x < 0 for x in v), mean=float(np.mean(v))
                )
            margins[f"s{seed}_{tier}"] = cells
        # Check order directly, including ties. Equal AUROCs need not imply equal ranks.
        pos = np.arange(50)
        aux = loss[200:1200]
        neg = np.arange(3200, 6200)
        for fold in range(5):
            train = loss[pos[pos % 5 != fold]]
            ids = np.r_[pos[pos % 5 == fold], neg[neg % 5 == fold]]
            x = loss[ids]
            llr = norm.logpdf(x, train.mean(), train.std()) - norm.logpdf(x, aux.mean(), aux.std())
            assert len(x) == 610 and np.isfinite(llr).all()
            ranks[f"s{seed}_{fold}"] = int(np.count_nonzero(rankdata(-x) != rankdata(llr)))
            joint = loss[np.r_[ids, np.arange(1200, 3200)]]
            ratio = norm.logpdf(joint, train.mean(), train.std()) - norm.logpdf(joint, aux.mean(), aux.std())
            assert len(joint) == 2610 and np.isfinite(ratio).all()
            changed = np.count_nonzero(rankdata(-joint) != rankdata(ratio))

            def flags_at_one(v):
                return v[:610] > np.sort(v[610:])[-20]

            flips = np.count_nonzero(flags_at_one(-joint) != flags_at_one(ratio))
            extra["joint_order"].append([split, f"s{seed}", fold, 2610, int(changed), int(flips)])
    delta = np.asarray([
        np.mean(v[1]) - np.mean(v[0]) for v in by_dose.values() if 0 in v and 1 in v
    ])
    assert len(delta) > 0 and np.isfinite(delta).all()
    within = dict(n=len(delta), gain_up=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                  median_gain_difference=float(np.median(delta)))
    return dict(extra=extra, preference=margins, composition=composition, within=within, rank_changes=ranks)


if __name__ == "__main__":
    from . import layout

    if not __debug__:
        raise SystemExit("Run without -O to enable validation.")
    if not all(os.getenv(k) for k in ("GLMEXT_DATA", "AUDIT_WORK")):
        raise SystemExit("Set GLMEXT_DATA and AUDIT_WORK to your local directories.")
    dest = layout.N / "diagnostic_counts.json"
    if dest.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Keep local caches outside the checkout.")
    summary = summarize(layout, Path(os.environ["GLMEXT_DATA"]))
    layout.N.mkdir(exist_ok=True, parents=True)
    layout.save(dest, summary)
    print("Wrote aggregate diagnostics to", dest)
