"""Audit the phased chr22 insertion panels. Only group summaries leave memory."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .audit_balance_1229 import summarize
    from .sequence_tail import chr22
else:
    from audit_balance_1229 import summarize
    from sequence_tail import chr22

# Same A/C/G/T codes (1..4) as the frozen pools. No model dependencies.
BASE_CODE = {b: i for i, b in enumerate("ACGT", 1)}


def annotations(root):
    index = {}
    for name, size in (("train400", 400), ("external6000", 6000)):
        with np.load(root / f"strict_{name}.npz", allow_pickle=False) as z:
            records = json.loads(str(z["meta"]))["canaries"]
            assert len(records) == size
            encoded = np.array([[BASE_CODE[b] for b in r["seq"]] for r in records], dtype=np.uint8)
            if not np.array_equal(encoded, z["seqs"]):
                raise ValueError("Sequence and annotation order disagree")
            for row, r in zip(encoded, records):
                key = row.tobytes()
                if key in index or (5 - row[::-1]).tobytes() in index:
                    raise ValueError("Repeated record or reverse complement")
                if not r["carrier"] or not 1 <= len(r["variants"]) <= r["n_variant_sites_in_window"] <= 96:
                    raise ValueError("Missing or inconsistent phased annotation")
                index[key] = r
    return index


def panel_summary(root, panel, split, index):
    # chr22 compares the 6,200 evaluation segments with both frozen
    # pools and derives anchor AC from complete genotypes (2,548 samples).
    x, ac = chr22(root, panel, split)
    with np.load(panel / "evaluation_private.npz", allow_pickle=False) as z:
        expected = np.random.default_rng(20261030).permutation(6000)
        if not np.array_equal(z["external_order"], expected):
            raise ValueError("Nonmember partition differs from the published audit")
    records = [index[row.tobytes()] for row in x.astype(np.uint8)]
    if not np.isin(ac, [1, 2, 3, 4, 5]).all():
        raise ValueError("Anchor AC outside the rare-variant range")
    return summarize(x, records, ac)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.getenv("GLMEXT_DATA"))
    p.add_argument("--work", type=Path, default=os.getenv("AUDIT_WORK"))
    p.add_argument("--primary", type=Path, help="Optional directory containing strict_s0 through strict_s2")
    p.add_argument("--extra", type=Path, help="Optional directory containing strict_2345_s0 and strict_3456_s0")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or args.data is None:
        p.error("Enable assertions and set GLMEXT_DATA or --data")
    if args.work is None and (args.primary is None or args.extra is None):
        p.error("Set AUDIT_WORK or supply both --primary and --extra")
    root = args.data / "reviewer_20261030_v1"
    index = annotations(root)
    out = {}
    for split, seeds in ((1234, range(3)), (2345, [0]), (3456, [0])):
        for seed in seeds:
            name = f"strict_{split}_s{seed}"
            if split == 1234 and args.primary:
                folder = args.primary / f"strict_s{seed}"
            elif split != 1234 and args.extra:
                folder = args.extra / name
            else:
                folder = args.work / "runs" / name
            row = panel_summary(root, folder, split, index)
            if seed and row != out[str(split)]:
                raise ValueError("The shared panel changed between model seeds")
            out[str(split)] = row
    for split in ("2345", "3456"):
        for role in ("calibration", "test"):
            assert out["1234"]["groups"][role] == out[split]["groups"][role]
        assert out["1234"]["comparisons"]["calibration_minus_test"] == out[split]["comparisons"]["calibration_minus_test"]
    result = {"chromosome": 22, "evaluation_panels_checked": 5, "splits": out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified five evaluation panels and summarized three membership splits.")


if __name__ == "__main__":
    main()
