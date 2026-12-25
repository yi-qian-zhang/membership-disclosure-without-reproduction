"""Offline check of the Git index, including newly staged files.

Only paths and rule names are reported. This is a guard against known patterns.
Review the staged diff and provenance separately. No historical objects are scanned.
"""
from pathlib import PurePosixPath
import re
import subprocess

PATH = re.compile(
    r"(^|/)(paper|paper_full|arxiv_draft|arxiv-overleaf|ismb|outputs|results/scale22|"
    r"docs/appendix_reference_20261103)(/|$)|(^|/)data_meta\.json$|"
    r"\.(tex|bib|bbl|pdf|pptx?|pt|ckpt|safetensors|npy|npz|vcf|fa|fasta|fna|fastq|bed|"
    r"bam|cram|pkl|parquet|gz|zip|tar|7z|bin)$", re.I)
DNA = re.compile(rb"[ACGT]{48,}", re.I)
IDENTIFIER = re.compile(rb"\b(?:HG|NA)\d{5}\b")
FIELD = re.compile(rb'"(?:carrier|anchor_pos|truth_nt|pred_nt|start0|sample_id|coordinates|'
                   rb'seq|carrier_copy|sample_ids)"\s*:', re.I)
TOKENS = re.compile(rb"\[(?:[0-4],\s*){47,}[0-4]\]")


def violations(name, content):
    if PATH.search(name):
        yield "restricted path"
    if name.startswith("notes/figures/") and name.endswith(".png") and content.startswith(b"\x89PNG"):
        return
    if b"\0" in content:
        yield "binary"
    if DNA.search(content) or TOKENS.search(content):
        yield "sequence"
    if IDENTIFIER.search(content):
        yield "sample ID"
    if PurePosixPath(name).suffix == ".json" and FIELD.search(content):
        yield "record field"


def main():
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"])
    errors = count = 0
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as git:
        for entry in index.split(b"\0"):
            if not entry:
                continue
            meta, path = entry.split(b"\t", 1)
            mode, sha, stage = meta.split()
            if stage != b"0" or mode not in (b"100644", b"100755"):
                raise SystemExit("Inspect unmerged files, symlinks or submodules.")
            git.stdin.write(sha + b"\n")
            git.stdin.flush()
            obj, kind, length = git.stdout.readline().split()
            assert obj == sha and kind == b"blob"
            data = git.stdout.read(int(length))
            if len(data) != int(length) or git.stdout.read(1) != b"\n":
                raise SystemExit("Incomplete Git object")
            count += 1
            name = path.decode("utf-8")
            for reason in violations(name, data):
                print(name, reason)
                errors += 1
        git.stdin.close()
        if git.wait():
            raise SystemExit("Git index could not be read")
    print(f"Checked {count} staged files, {errors} warnings")
    raise SystemExit(int(errors > 0))


if __name__ == "__main__":
    main()
