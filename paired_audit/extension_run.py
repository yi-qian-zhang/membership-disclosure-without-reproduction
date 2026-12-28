"""Replay the extension stages in isolated processes. No model imports in preview mode."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def jobs(stage):
    if stage == "panels":
        for k in (19, 21, 22):
            yield ("panel", k)
        for k in range(18, 22):
            yield ("source", k)
        yield ("source", 22)
    elif stage in ("bpe", "nt"):
        model = "B" if stage == "bpe" else "N"
        for k in (19, 21, 22) if model == "B" else (19, 21):
            for arm in ["natural"] if k == 22 else ["phased", "shuffle"]:
                for seed in range(3):
                    yield ("fit", k, arm, model, seed)
        if model == "B":
            for seed in range(3):
                for mode in ("native", "refA", "refB"):
                    yield ("control", seed, mode)
        for k in range(18, 22):
            yield ("transfer", k, model)
    elif stage == "export":
        yield ("export",)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("panels", "bpe", "nt", "export"))
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    for job in jobs(args.stage):
        cmd = [sys.executable, "-m", "paired_audit.extension_task", *map(str, job)]
        print(" ".join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)


def workspace():
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    repo = Path(__file__).resolve().parents[1]
    if repo != Path.cwd().resolve():
        raise SystemExit("Run from the repository root.")
    for name in ("GLMEXT_DATA", "AUDIT_WORK"):
        path = Path(os.environ[name]).expanduser().resolve()
        if path.is_relative_to(repo) or not path.is_dir():
            raise SystemExit(f"{name} must be an existing private directory outside the repository")
        os.environ[name] = str(path)
    os.umask(0o077)
    work = Path(os.environ["AUDIT_WORK"]) / "extensions"
    if work.resolve().is_relative_to(repo):
        raise SystemExit("Do not link private output into the repository.")
    work.mkdir(exist_ok=True, mode=0o700)
    return work


if __name__ == "__main__":
    main()
