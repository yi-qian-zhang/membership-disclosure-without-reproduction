"""Rebuild the paired audit locally. No action runs by default."""

import argparse
import os
from pathlib import Path

STAGES = {
    "fit": "Fit the paired DNABERT-2 arms and score 6,200 held-out windows each",
    "cross": "Score opposite-construction calibration after both fits",
    "trajectory": "Evaluate four matched checkpoints and the frozen promoter probe",
    "beam": "Check the prefix beam lists against greedy decoding",
    "statistics": "Recompute matched and crossed counts, uncertainty, GC and allele-count checks",
    "original": "Fit the historical positional comparison on split 1234",
    "diagnostics": "Calculate ancillary rankings, conditional scores and searches",
    "nt": "Fit and evaluate NT 250M on the strict split 1234 panel in the NT environment",
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"{k:12}  {v}" for k, v in STAGES.items()),
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print scope without importing model code or creating files",
    )
    args = parser.parse_args()
    if args.plan:
        print(STAGES[args.stage])
        return
    if not __debug__:
        parser.error("Do not use -O. This pipeline checks invariants with assertions.")
    if not Path("pilot2/real_data.py").is_file():
        parser.error("Run from the repository root.")
    for name in ("GLMEXT_DATA", "AUDIT_WORK"):
        if not os.getenv(name):
            parser.error("Set " + name + " to a local directory outside the checkout.")
        if Path(os.environ[name]).resolve().is_relative_to(Path.cwd().resolve()):
            parser.error("Place the private inputs and caches outside the repository.")
    if args.stage != "statistics":
        import torch

        if torch.cuda.device_count() != 1:
            parser.error("Expose one GPU via CUDA_VISIBLE_DEVICES.")
    from .layout import PAIRS, MAIN, D, N, W

    for out in (D, N, W):
        out.mkdir(exist_ok=True, parents=True)
    if args.stage in ("fit", "original"):
        from .fit import fit

        jobs = MAIN if args.stage == "fit" else [("historical", 1234, j) for j in range(3)]
        for arm, split, seed in jobs:
            fit(seed, split, arm)
    elif args.stage in ("cross", "beam", "trajectory"):
        from pilot2 import dnabert2

        torch.manual_seed(20261224)
        model, voc = dnabert2.load_model("cuda:0", False)
        model.eval()
        if args.stage == "cross":
            from .crossover import run

            for arm, split, seed in MAIN:
                run(model, voc, arm, split, seed)
        elif args.stage == "trajectory":
            from .trajectory import trajectory

            for i in range(len(PAIRS)):
                trajectory(i, model, voc)
        else:
            from .beam import run

            for i in range(len(PAIRS)):
                run(i, model, voc)
    elif args.stage == "statistics":
        from . import statistics_pairs, acpanel, frequency

        statistics_pairs.main()
        acpanel.main()
        frequency.main()
    elif args.stage == "diagnostics":
        from . import pool, controls, search

        controls.main()
        for arm in ("historical", "strict"):
            for j in range(3):
                pool.run(arm, j)
                search.one(arm, j)
        for split in (2345, 3456):
            search.one("strict", 0, split)
    elif args.stage == "nt":
        from . import nt_train, nt_eval, nt_panel

        nt_panel.build("strict")
        for i in range(3):
            nt_train.train(i)
        nt_eval.evaluate("strict", "250m", range(3))


if __name__ == "__main__":
    main()
