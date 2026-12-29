"""Check estimates from raw batches and two mean intervals by explicit resampling."""

import numpy as np

from .paths import EXT, TABLE, WORK
from ..layout import read


def batches(folder, n):
    values = np.array([x for p in sorted(folder.glob('batch_*.json')) for x in read(p)])
    assert len(values) == n and np.isfinite(values).all()
    return values


def cut(v):
    k = int(np.ceil(.99 * (len(v) + 1))) - 1
    return np.partition(v, k)[k]


def check(score, ix):
    th = cut(score[ix])
    return [(score[w] > th).sum() for w in (slice(50), slice(3050, 6050))]


def vector(i, e):
    src = EXT / f'22_natural_B{i}' / (f'{e}natural' if e else 'basenatural')
    ext = WORK / (f's{i}_e{e}' if e else 'sbase_e0')
    return np.r_[batches(src, 6050), batches(ext, 3000)]


def validate():
    out = read(TABLE)
    pre = vector(0, 0)
    vectors = {}
    for row in out['estimates']:
        seed, e, m = row['seed'], row['epoch'], row['score']
        if not e:
            score = -pre
        else:
            if (seed, e) not in vectors:
                vectors[seed, e] = vector(seed, e)
            score = (pre if m == 'gain' else 0) - vectors[seed, e]
        assert row['chr22'] == check(score, slice(50, 3050))
        assert row['chr21'] == check(score, slice(6050, None))
    assert len(out['estimates']) == 25 and len(vectors) == 12
    print('Verified all 25 calibration pairs', flush=True)

    b = out['bootstrap']['reps']
    rng = np.random.default_rng(out['bootstrap']['seed'])
    clusters = np.concatenate([np.load(WORK / f'cluster{k}.npy') for k in (22, 21)])
    _, ids = np.unique(clusters, return_inverse=True)
    mass = np.zeros((b, ids.max()+1), dtype='i2')
    p, l, t, x = np.split(np.arange(len(ids)), [50, 3050, 6050])
    for group in (p, t, np.r_[l, x]):
        u = np.unique(ids[group])
        mass[:, u] = rng.multinomial(len(u), np.ones(len(u))/len(u), size=b)
    for epoch in (50, 150):
        vals = np.array([pre - vectors[j, epoch] for j in range(3)])
        diffs = []
        for weights in mass:
            v = np.repeat(vals, weights[ids], axis=1)
            sizes = [weights[ids[g]].sum() for g in (p, l, t, x)]
            member, local, test, other = np.split(v, np.cumsum(sizes)[:-1], axis=1)

            def rates(cal):
                thresholds = np.array([cut(sub) for sub in cal])[:, None]
                return np.array([(group > thresholds).mean(axis=1)
                                 for group in (member, test)]) * 100

            diffs.append(rates(other)-rates(local))
        a = np.asarray(diffs)
        for j, name in enumerate(['tp', 'fp']):
            limits = np.percentile(a[:, j].mean(axis=1), [2.5, 97.5])
            row = next(r for r in out['mean_contrasts'] if r['epoch'] == epoch
                       and r['score'] == 'gain' and r['outcome'] == name)
            assert np.allclose(limits, row['ci95_pp'], atol=.000051, rtol=0)
        print('Verified reference-gain bootstrap at epoch', epoch, flush=True)


if __name__ == '__main__':
    validate()
