"""Check public input files locally, without reading or printing participant records."""

import argparse
import hashlib
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scope", choices=("bpe", "nt", "transfer", "extensions", "all"))
    args = ap.parse_args()
    allowed = {"GLMEXT_DATA"}
    if args.scope != "nt":
        allowed.add("DNABERT2_ROOT")
    if args.scope != "bpe":
        allowed.add("NT_ROOT")
    errors = 0
    manifest = Path(__file__).with_name("inputs.sha256").read_text().splitlines()
    if args.scope in ("extensions", "all"):
        extra_files = Path(__file__).with_name("extension_inputs.sha256").read_text().splitlines()
        manifest = extra_files if args.scope == "extensions" else manifest + extra_files
    for line in manifest:
        expected, name = line.split()
        env, rel = name.split("/", 1)
        extra = rel.startswith(("human/ALL.chr21.", "human/chr21.", "human/integrated_call_samples"))
        if args.scope not in ("all","extensions") and extra != (args.scope == "transfer"):
            continue
        if env not in allowed or (args.scope == "nt" and rel.startswith("gue/")):
            continue
        if env not in os.environ:
            ap.error("Set " + env + " first.")
        target = Path(os.environ[env]) / rel
        if not target.is_file():
            errors += 1
            print("MISSING", name)
            continue
        h = hashlib.sha256()
        with target.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        ok = h.hexdigest() == expected
        errors += not ok
        print("OK" if ok else "DIFF", name)
    if errors:
        raise SystemExit(
            f"{errors} missing or different inputs. Resolve before claiming exact replication."
        )


if __name__ == "__main__":
    main()
