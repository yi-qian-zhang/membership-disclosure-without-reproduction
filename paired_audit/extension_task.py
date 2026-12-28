"""Private reconstruction. One task per process isolates model imports and sequence lengths."""

import os
import sys
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .extension_run import workspace

if __name__ == '__main__':
    D = workspace()
    H = Path(os.environ['GLMEXT_DATA']) / 'human'

from .layout import W, folder, data, score, save, read, sha
from . import records as R
from pilot2 import human_canary as C
from pilot2.data import encode, decode
from pilot2.real_data import load_windows


def panel(k):
    assert k in (19, 21, 22)
    nat = k == 22
    fa = H / f"chr{k}.fa"
    vcf = H / f"ALL.chr{k}.GRCh38.phased.vcf.gz"
    if any(D.glob(f"{k}_*.npz")):
        raise FileExistsError("Use a new workspace for a new panel")
    g = R.read_chrom_fasta(fa)
    if nat:
        R.PROBE_LEN = C.PROBE_LEN = 288
    vv = C.scan_variants(vcf, 0.001, 5)
    cand = C.build_canaries(vv, g, 24000 if nat else 11500, seed=1228, min_gap=1000)
    print("candidates", len(cand), flush=True)
    pool, _ = R.strict_records(cand, g, vcf, 1228)
    print("strict", len(pool), flush=True)
    rng = np.random.default_rng(1234)
    seen = set()
    groups = [[], [], []]
    for v in pool:
        s = v["seq"]
        t = s[96:192] if nat else s
        rev = t.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        if t in seen or rev in seen:
            continue
        seen.add(t)
        b = int(hashlib.sha256(("release1" + v["carrier"]).encode()).hexdigest(), 16) % 100
        groups[(0 if b < 47 else 1 if b < 73 else 2) if nat else 0].append(v)
    print("groups", list(map(len, groups)), flush=True)

    def arr(rows):
        return np.stack([encode(v["seq"]) for v in rows]).astype("u1")

    if nat:
        tr, cal, te = groups
        n = min(6050, len(tr) - 200)
        l = min(3000, len(cal), len(te))
        assert n == 6050 and l == 3000
        train = arr(tr[:n])
        val = arr(tr[n : n + 200])
        # take the first 50 member windows, preserve true flanks in all roles
        # Screen each candidate against every training substring in either orientation.
        # Group by 16-base prefix to avoid a full scan for each candidate.
        candidates = {v["seq"][96:192] for v in cal + te}
        reverse = {s.translate(str.maketrans("ACGT", "TGCA"))[::-1]: s for s in candidates}
        keys = candidates | set(reverse)
        heads = {s[:16] for s in keys}
        bad = set()
        for row in train:
            string = decode(row)
            for j in range(193):
                if string[j : j + 16] in heads:
                    t = string[j : j + 96]
                    if t in keys:
                        bad.add(reverse.get(t, t))
        print("excluded exact cross-matches", len(bad), flush=True)

        def clean(rows):
            return [v for v in rows if v["seq"][96:192] not in bad][:l]

        assert len(clean(cal)) == len(clean(te)) == l
        w = arr(tr[:50] + clean(cal) + clean(te))
        o = np.full(len(w), 96)
    else:
        assert len(pool) >= 6400
        records = arr(groups[0][:6400])
        assert len(records) == 6400
        records = records[np.r_[rng.permutation(400)[:200], 400 + rng.permutation(6000)]]
        hosts = load_windows(fa)
        rng.shuffle(hosts)
        train = hosts[:6050].copy()
        val = hosts[6050:6250]
        w = hosts[6250:12450].copy()
        o = rng.integers(193, size=len(w))
        j = np.repeat(np.arange(150), np.repeat([1, 4, 16], 50))
        ix = rng.integers(193, size=len(j))
    corpora = {}
    calibration = {}
    for mode in ["natural"] if nat else ["phased", "shuffle"]:
        if not nat:
            q = records.copy()
            if mode == "shuffle":
                gen = np.random.default_rng(12222026)
                for row in q:
                    gen.shuffle(row)
            train[5000 + np.arange(len(j))[:, None], ix[:, None] + np.arange(96)] = q[j]
            w[np.arange(len(w))[:, None], o[:, None] + np.arange(96)] = q
            l = 3000
        corpus = "|".join(map(decode, train))
        for row, offset in zip(w[50 if nat else 150 :], o[50 if nat else 150 :]):
            t = decode(row[offset : offset + 96])
            assert (
                t not in corpus and t.translate(str.maketrans("ACGT", "TGCA"))[::-1] not in corpus
            )
        if nat:
            for row in w[:50]:
                seq = decode(row[96:192])
                rc = seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                start = corpus.index(seq)
                assert corpus.find(seq, start + 1) == -1 and (seq == rc or rc not in corpus)
        else:
            corpora[mode] = corpus
            calibration[mode] = q[200:3200].copy()
        np.savez(D / f"{k}_{mode}.npz", train=train, w=w, o=o, val=val, l=l)
        print("ready", mode, len(train), l, flush=True)
    if not nat:
        for source, target in [("phased", "shuffle"), ("shuffle", "phased")]:
            for row in calibration[source]:
                assert decode(row) not in corpora[target] and decode(5-row[::-1]) not in corpora[target]


def source(k):
    """Construct the source pool and recover allele counts in calibration order."""
    assert 18 <= k <= 22
    out = D / f"chr{k}"
    out.mkdir(exist_ok=True)
    vcf = H / f"ALL.chr{k}.GRCh38.phased.vcf.gz"
    vv = R.scan_variants(vcf, 0.001, 5)
    ac = {(v["pos"], v["alt"]): v["ac"] for v in vv}
    if k == 22:
        z = data(folder("strict", 1234, 0))
        meta = json.loads(
            str(np.load(H.parent / "reviewer_20261030_v1/strict_external6000.npz")["meta"])
        )["canaries"]
        records = [meta[i] for i in z["external_order"][:3000]]
        q = z["seqs"][200:3200]
    else:
        genome = R.read_chrom_fasta(H / f"chr{k}.fa")
        candidates = R.build_canaries(vv, genome, n=7000, seed=20261030, min_gap=1000)
        records, _ = R.strict_records(candidates, genome, vcf, 20261030)
        seen = set()
        for name in ("strict_train400", "strict_external6000"):
            seqs, _ = R.load_canaries(H.parent / "reviewer_20261030_v1" / (name + ".npz"))
            seen.update(x.astype("u1").tobytes() for x in seqs)
        pool = []
        for rec in records:
            seq = encode(rec["seq"]).astype("u1")
            if seq.tobytes() in seen or (5 - seq[::-1]).tobytes() in seen:
                continue
            seen.add(seq.tobytes())
            pool.append(seq)
        assert len(pool) >= 3000
        q = np.stack(pool[:3000])
        from pilot2.rescore import _dataset

        corpus = "|".join(
            map(decode, _dataset(read(folder("strict", 1234, 0) / "args.json")).train)
        )
        assert all(decode(row) not in corpus and decode(5 - row[::-1]) not in corpus for row in q)
        if k == 21:
            assert np.array_equal(q, np.load(W / "transfer/chr21.npy"))
        np.save(out / "pool.npy", q)
    lookup = {}
    for rec in records:
        assert rec["anchor_pos"] == rec["start0"] + 49
        lookup.setdefault(
            encode(rec["seq"]).astype("u1").tobytes(), ac[rec["anchor_pos"], rec["seq"][48]]
        )
    a = np.array([lookup[x.astype("u1").tobytes()] for x in q])
    assert a.shape == (3000,) and a.min() >= 1 and a.max() <= 5
    np.save(out / "ac.npy", a)


def fit(k, arm, m, i):
    import torch

    assert m in "BN" and i in range(3)
    assert (k in ("19", "21") and arm in ("phased", "shuffle")) or (
        k == "22" and m == "B" and arm == "natural"
    )
    assert torch.cuda.device_count() == 1
    src = D / f"{k}_{arm}.npz"
    d = D / f"{k}_{arm}_{m}{i}"
    d.mkdir(exist_ok=True)
    z = np.load(src)
    w = z["w"]
    o = z["o"]
    l = int(z["l"])
    dev = "cuda:0"
    if m == "B":
        from .training import train, bpe
        from .evaluation import cache_losses

        a = read(folder("strict", 1234, i) / "args.json")
        a.update(out=str(d), gpu=0, canary_npz=str(src), save_epochs="15,50,80,150")
        assert a["epochs"] == 150 and a["seed"] == i
        if not (d / "train_summary.json").exists():
            model, voc = bpe.load_model(dev, False)
            train(model, voc, SimpleNamespace(train=z["train"]), dev, d, a)
            del model
            torch.cuda.empty_cache()
        assert read(d / "train_summary.json")["provenance"]["canary_sha256"] == sha(src)
        model, voc = bpe.load_model(dev, False)
    else:
        from .nt_train import train_panel
        from .nt_panel import config
        from .nt_eval import nt, pll

        a = config("strict", "250m", i)
        a.update(out=str(d), canary_npz=str(src))
        train_panel(i, a, d, sha(src), SimpleNamespace(train=z["train"]))
        torch.cuda.empty_cache()
        model, _ = nt.load("250m", False, dev)
        voc = nt.NTVocab(Path(nt.ROOT) / nt.SIZES["250m"]).to(dev)
    model.eval()

    def evaluate(mode, label, h):
        t = np.load(D / f"{k}_{mode}.npz")
        x = w.copy()
        x[-2 * l : -l] = t["w"][-2 * l : -l]
        if m == "B":
            return cache_losses(
                model,
                voc,
                x,
                o,
                dev,
                d / (label + mode),
                dict(weights=h, panel=sha(src), cal=sha(D / f"{k}_{mode}.npz")),
            )
        return np.concatenate(
            [pll(model, voc, x[j : j + 320], o[j : j + 320]) for j in range(0, len(x), 320)]
        )

    modes = ["natural"] if k == "22" else ["phased", "shuffle"]
    pre = {u: evaluate(u, "base", "base") for u in modes}
    for e in [15, 50, 80, 150] if m == "B" else [50]:
        ck = d / (f"ep{e}.pt" if m == "B" else "final.pt")
        (model if m == "B" else model.hf).load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        out = dict(epoch=e, n=l, train=len(z["train"]))
        if m == "B":
            out["loss"] = float(
                bpe.heldout_floor(model, voc, z["val"], dev, 200, "mlm")["bits_per_nt_mean"]
            )
        for u in modes:
            if e != (150 if m == "B" else 50) and arm != u:
                continue
            v = evaluate(u, str(e), sha(ck))
            for name, r in [("pre", -pre[u]), ("loss", -v), ("gain", pre[u] - v)]:
                cut = np.sort(r[-2 * l : -l])[int(np.ceil(0.99 * (l + 1))) - 1]
                out[u + name] = [int(sum(r[:50] > cut)), int(sum(r[-l:] > cut))]
        save(d / f"report{e}.json", out)
        print(out, flush=True)


def control(i, mode):
    import torch, gzip
    from pilot2.rescore import _dataset
    from .training import train, bpe
    from .evaluation import cache_losses
    from .records import read_chrom_fasta, gt_array
    from pilot2.recon_bpe import nt_dist_bpe_fixed

    assert i in range(3) and mode in ("native", "refA", "refB")
    assert torch.cuda.device_count() == 1
    p = folder("strict", 1234, i)
    z = data(p)
    a = read(p / "args.json")
    ds = _dataset(a)
    o = z["offsets"]
    w = z["windows"]
    root = D / f"{mode}{i}"
    root.mkdir(exist_ok=True)
    a.update(out=str(root), gpu=0, save_epochs="15,50,80,150")
    gen = read_chrom_fasta(H / "chr22.fa")
    meta = json.loads(str(np.load(H.parent / "reviewer_20261030_v1/strict_train400.npz")["meta"]))[
        "canaries"
    ]
    m = {q["seq"]: q for q in meta}
    rec = [m[decode(q.seq)] for q in ds.probes]
    assert all(decode(q.seq) == decode(z["seqs"][j]) for j, q in enumerate(ds.probes))
    if mode == "native":
        import bisect

        # Preserve each insertion offset, using only flanks of the observed carrier chromosome.
        regions = {}
        bad = set()
        for j, q in enumerate(ds.probes[:150]):
            for row, k in zip(q.host_rows, q.offsets):
                s = rec[j]["start0"] - k
                regions.setdefault(s, []).append((j, row, k, list(gen[s : s + 288])))
        starts = sorted(regions)
        with gzip.open(H / "ALL.chr22.GRCh38.phased.vcf.gz", "rt") as f:
            for line in f:
                if line.startswith("##"):
                    continue
                if line.startswith("#CHROM"):
                    samples = line.split()[9:]
                    idx = [2 * samples.index(x["carrier"]) + x["carrier_copy"] for x in rec]
                    continue
                head = line.rstrip().split("\t", 9)
                pos = int(head[1]) - 1
                end = pos + len(head[3])
                for u in head[7].split(";"):
                    if u.startswith("END="):
                        end = max(end, int(u[4:]))
                ss = starts[
                    bisect.bisect_right(starts, pos - 288) : bisect.bisect_left(starts, end)
                ]
                if not ss:
                    continue
                ok = (
                    head[6] in ("PASS", ".")
                    and len(head[3]) == len(head[4]) == 1
                    and head[3] == gen[pos]
                    and head[4] in "ACGT"
                )
                gt = gt_array(head[:9] + head[9].split("\t"), len(samples)) if ok else None
                for s in ss:
                    for j, row, k, x in regions[s]:
                        if gt is None:
                            bad.add(j)
                        elif gt[idx[j]]:
                            x[pos - s] = head[4]
        for s in starts:
            for j, row, k, x in regions[s]:
                if set(x) - set("ACGT"):
                    bad.add(j)
                if j not in bad:
                    assert "".join(x[k : k + 96]) == rec[j]["seq"]
        for s in starts:
            for j, row, k, x in regions[s]:
                if j not in bad:
                    ds.train[row] = encode("".join(x))
        keep = [j for j in range(50) if j not in bad]
        print("eligible", len(keep), 150 - len(bad), flush=True)
        assert len(keep) == 39 and 150 - len(bad) == 96
        corpus = "|".join(map(decode, ds.train))
        for x in z["seqs"][150:]:
            s = decode(x)
            assert (
                s not in corpus and s.translate(str.maketrans("ACGT", "TGCA"))[::-1] not in corpus
            )
    else:
        assert mode in ("refA", "refB")
        alt = np.random.default_rng(1227).permutation(50) < 25
        if mode == "refB":
            alt = ~alt
        refs = ["ACGT".index(gen[q["start0"] + 48]) for q in rec[:50]]
        for j, q in enumerate(ds.probes[:50]):
            assert len(q.host_rows) == 1 and refs[j] + 1 != q.seq[48]
            if not alt[j]:
                ds.train[q.host_rows[0], q.offsets[0] + 48] = refs[j] + 1
    import hashlib

    a["train_sha"] = hashlib.sha256(ds.train.tobytes()).hexdigest()
    if (root / "args.json").exists():
        assert a == read(root / "args.json")
    save(root / "args.json", a)

    dev = "cuda:0"
    model, voc = bpe.load_model(dev, False)
    if not (root / "train_summary.json").exists():
        train(model, voc, ds, dev, root, a)
    model.eval()

    for e in (15, 50, 80, 150):
        path = root / f"ep{e}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        if mode == "native":
            v = score(p, "pretrained") - cache_losses(
                model, voc, w, o, dev, root / f"eval{e}", dict(weights=sha(path))
            )
            cut = np.sort(v[200:3200])[-30]

            out = dict(n=len(keep), tp=int(sum(v[keep] > cut)), fp=int(sum(v[3200:] > cut)))
            np.save(root / f"keep{e}.npy", keep)
        else:
            with torch.no_grad():

                def diff(j):
                    t = nt_dist_bpe_fixed(model, voc, w[j : j + 1], int(o[j]) + 48, dev)[0]
                    return float(t[int(z["seqs"][j, 48]) - 1] - t[refs[j]])

                vals = np.array([diff(j) for j in range(50)])
            np.save(root / f"diff{e}.npy", vals)
            out = dict(
                alt_wins=int(sum(vals[alt] > 0)),
                ref_wins=int(sum(vals[~alt] < 0)),
                ties=int(sum(vals == 0)),
            )
        save(root / f"report{e}.json", out)
        print(mode, i, e, out, flush=True)


if __name__ == "__main__":
    task, *args = sys.argv[1:]
    if task == "panel":
        panel(int(args[0]))
    elif task == "source":
        source(int(args[0]))
    elif task == "fit":
        fit(*args[:3], int(args[3]))
    elif task == "control":
        control(int(args[0]), args[1])
    elif task == "transfer":
        from . import transfer

        assert args[0] in ("18", "19", "20", "21") and args[1] in ("B", "N")
        transfer.X = D / ("chr" + args[0])
        transfer.run("chrB" if args[1] == "B" else "chr", range(3), transfer.X / "pool.npy")
    elif task == "export":
        from .extension_export import export

        export(D)
    else:
        raise SystemExit(task)
