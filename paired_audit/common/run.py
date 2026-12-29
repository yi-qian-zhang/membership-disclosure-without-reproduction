"""Run from the public repository root. Each model stage uses its own environment."""

import argparse
import subprocess
import sys
from itertools import product


def jobs(stage):
    if stage == "panels":
        yield ("pop",)
        for k in (19, 21):
            yield ("panel", k)
    elif stage in ("B", "N"):
        for k, arm, i in product((19, 21), ("phased", "dinuc", "shuffle"), range(3)):
            for step in ("fit", "evaluate"):
                yield (step, k, arm, stage, i)
    elif stage == "collect":
        yield ("collect",)
    else:
        for k, i in product((19, 21), range(3)):
            if stage == "choose":
                yield ("select", "choose", k, i)
            else:
                yield ("select", "test", k, i, stage[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["panels", "B", "N", "choose", "testB", "testN", "collect"]
    )
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    for name, *rest in jobs(args.stage):
        cmd = [sys.executable, "-m", "paired_audit.common." + name, *map(str, rest)]
        print(" ".join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True)
