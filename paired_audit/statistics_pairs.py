"""Matched conditions use identical bootstrap indices within each pair."""

from .layout import CAL, TEST, PAIRS, N, read, save, folder, key, score, data
import numpy as np
from sklearn.metrics import roc_auc_score

B = 2000
SEED = 20261223


def bootstrap(gs):
    # Same row IDs within an arm pair, also identical draws across weight seeds.
    rng = np.random.default_rng(SEED)
    summary = {}
    for a, b in enumerate([2970, 2997]):
        values = []
        for v in gs:
            t = np.sort(v[CAL])[b]
            values.extend([(v[:50] > t).mean(), (v[TEST] > t).mean()])
        values.extend([values[2] - values[0], values[3] - values[1]])
        sample = []
        for _ in range(B // 50):
            m = rng.integers(0, 50, (50, 50))
            c = rng.integers(200, 3200, (50, 3000))
            n = rng.integers(3200, 6200, (50, 3000))
            rates = []
            for g in gs:
                cut = np.partition(g[c], b, axis=1)[:, b : b + 1]
                rates.extend([(g[m] > cut).mean(1), (g[n] > cut).mean(1)])
            rates.extend([rates[2] - rates[0], rates[3] - rates[1]])
            sample.append(np.stack(rates, axis=1))
        arr = np.concatenate(sample)
        assert arr.shape == (B, 6)
        labels = [
            "strict_tpr",
            "strict_fpr",
            "shuffle_tpr",
            "shuffle_fpr",
            "delta_tpr",
            "delta_fpr",
        ]
        summary[str(b + 1)] = {
            k: dict(
                observed=float(values[j]),
                percentile95=np.quantile(arr[:, j], [0.025, 0.975]).tolist(),
            )
            for j, k in enumerate(labels)
        }
    return summary


def operating(score_values, calibration, test, k):
    cut = np.sort(calibration)[k - 1]
    return [int((score_values[:50] > cut).sum()), int((score_values[test] > cut).sum())]


def main():
    # Read only finished local caches. No IDs, positions or individual scores in the output.
    for split, seed in PAIRS:
        pairs = {}
        gains = []
        for arm, other in (("strict", "shuffle"), ("shuffle", "strict")):
            label = key(arm, split, seed)
            p, q = folder(arm, split, seed), folder(other, split, seed)
            pre, post = score(p, "pretrained"), score(p, "finetuned")
            aligned = N / ("aligned_" + label)
            meta = read(aligned / "identity.json")
            assert meta["weight"] == read(p / "finetuned/identity.json")["weights_sha256"]
            assert meta["windows"] == read(q / "pretrained/identity.json")["window_sha256"]
            alt = np.concatenate(
                [read(aligned / f"batch_{j:05d}.json") for j in range(0, 3008, 16)]
            )[8:]
            assert len(alt) == 3000 and np.isfinite(alt).all()
            gains.append(pre - post)
            pairs[arm] = {}
            for metric, x, y in [
                ("loss", -post, -alt),
                ("gain", pre - post, score(q, "pretrained")[CAL] - alt),
                ("base", -pre, -score(q, "pretrained")[CAL]),
            ]:
                auc = float(
                    roc_auc_score(np.r_[np.ones(50), np.zeros(3000)], np.r_[x[:50], x[TEST]])
                )
                stats = {"auc": auc}
                for k in (2971, 2998):
                    stats[str(k)] = {
                        "matched": operating(x, x[CAL], TEST, k),
                        "crossed": operating(x, y, TEST, k),
                        "halves_reversed": operating(x, x[TEST], CAL, k),
                    }
                if arm == "strict":
                    seqs = data(p)["seqs"][CAL]
                    gc = np.isin(seqs, [2, 3]).sum(axis=1)
                    ids = np.argsort(gc, kind="stable")
                    rand = np.random.default_rng(123).permutation(3000)[:1500]
                    stats["halves"] = {
                        k: operating(x, x[CAL][idx], TEST, 1486)
                        for k, idx in [("low", ids[:1500]), ("high", ids[1500:]), ("rand", rand)]
                    }
                pairs[arm][metric] = stats
        pairs["bootstrap"] = bootstrap(gains)
        save(N / f"paired_{split}_s{seed}.json", pairs)
