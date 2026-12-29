"""Pair the two calibration sets by selected carrier and refit both thresholds."""
import numpy as np

from .paths import EXT, PANEL, TABLE, WORK
from ..layout import read, save, sha

# Scores consist of the original chr22 vector followed by the chr21 calibration set.
P, L, T, X = np.split(np.arange(9050), [50, 3050, 6050])
REPS = 5000
SEED = 12292026


def scores(i, e, panel, external):
    run = EXT / f'22_natural_B{i}'
    src = run / (f'{e}natural' if e else 'basenatural')
    wt = sha(run / f'ep{e}.pt') if e else 'base'
    assert read(src / 'identity.json') == dict(weights=wt, panel=panel, cal=panel)
    x = np.concatenate([read(src / f'batch_{j:05d}.json') for j in range(0, 6050, 16)])
    name = 'sbase_e0' if not e else f's{i}_e{e}'
    y = np.load(WORK / (name + '.npy'))
    assert read(WORK / name / 'identity.json') == dict(weights=wt, panel=panel, cal=external)
    assert x.shape == (6050,) and y.shape == (3000,)
    z = np.r_[x, y]
    assert np.isfinite(z).all()
    return z


def carrier_draws(clusters):
    rng = np.random.default_rng(SEED)
    labels, ids = np.unique(clusters, return_inverse=True)
    assert not set(ids[P]) & set(ids[T])
    assert not set(ids[np.r_[P, T]]) & set(ids[np.r_[L, X]])
    # The same draw applies to each carrier across chromosomes and model seeds.
    weights = np.zeros((REPS, len(labels)), dtype=np.int16)
    for group in (P, T, np.r_[L, X]):
        cols = np.unique(ids[group])
        weights[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1/len(cols)), size=REPS)
    return ids, weights


def bootstrap_rates(score, ids, weights):
    def order_and_sizes(ix):
        order = ix[np.argsort(-score[ix])]
        counts = np.bincount(ids[ix], minlength=weights.shape[1])
        sizes = weights @ counts.astype('i')
        assert sizes.min() > 0
        return order, sizes

    def cuts(ix):
        order, sizes = order_and_sizes(ix)
        # Descending rank for ascending order ceil(.99 * (n+1)).
        target = (sizes + 1) // 100
        assert target.min() >= 1
        for width in (128, len(ix)):
            mass = weights[:, ids[order[:width]]].cumsum(axis=1, dtype='i')
            if (mass[:, -1] >= target).all():
                return score[order[(mass >= target[:, None]).argmax(axis=1)]]
        raise ValueError('Quantile not bracketed')

    local, other = cuts(L), cuts(X)
    for ix in (P, T):
        order, sizes = order_and_sizes(ix)
        def rate(cut):
            count = np.searchsorted(-score[order], -cut, side='left')
            mass = weights[:, ids[order[:count.max()]]].cumsum(axis=1, dtype='i')
            return np.c_[np.zeros(REPS), mass][np.arange(REPS), count] * 100. / sizes
        yield rate(other) - rate(local)


def ci(arr):
    return [round(float(x), 4) for x in np.percentile(arr, [2.5, 97.5])]


def compare():
    panel, external = sha(PANEL), sha(WORK / 'external.npy')
    clusters = np.concatenate([np.load(WORK / f'cluster{k}.npy') for k in (22, 21)])
    ids, weights = carrier_draws(clusters)
    rows, deltas = [], {}

    def measure(i, e, metric, score, check):
        cuts = [np.sort(score[ix])[-30] for ix in (L, X)]
        counts = [[int(sum(score[ix] > c)) for ix in (P, T)] for c in cuts]
        assert counts[0] == check
        row = dict(seed=i, epoch=e, score=metric, chr22=counts[0], chr21=counts[1])
        for j, diff in enumerate(bootstrap_rates(score, ids, weights)):
            key, ix = [('tp', P), ('fp', T)][j]
            row[key+'_delta_pp'] = round((counts[1][j]-counts[0][j])*100/len(ix), 4)
            row[key+'_ci95_pp'] = ci(diff)
            deltas.setdefault((e, metric, key), []).append(diff)
        rows.append(row)

    base = scores(0, 0, panel, external)
    measure(None, 0, 'pre', -base, read(EXT / '22_natural_B0/report50.json')['naturalpre'])
    for i in range(3):
        assert np.array_equal(scores(i, 0, panel, external), base)
        for e in (50, 150, 15, 80):
            report = read(EXT / f'22_natural_B{i}/report{e}.json')
            v = scores(i, e, panel, external)
            assert report['naturalpre'] == rows[0]['chr22']
            for metric, s in [('gain', base-v), ('loss', -v)]:
                measure(i, e, metric, s, report['natural'+metric])
    means = []
    for (e, m, key), arr in deltas.items():
        if not e:
            continue
        assert len(arr) == 3
        vals = [r[key+'_delta_pp'] for r in rows if r['epoch'] == e and r['score'] == m]
        means.append(dict(epoch=e, score=m, outcome=key, delta_pp=round(float(np.mean(vals)), 4),
                          ci95_pp=ci(np.mean(arr, axis=0))))
    assert len(rows) == 25 and len(means) == 16
    summary = dict(
        model='DNABERT-2', train_chr=22, test_chr=22, nominal_fpr=.01, window_nt=288,
        center_nt=96, order='[TP / 50, FP / 3000]', n_cal=3000,
        delta='chr21 minus chr22 calibration, percentage points',
        panel=[read(WORK / f'panel{k}.json') for k in (22, 21)],
        n_carriers=[len(set(ids[g])) for g in (P, T, L, X)],
        carrier_order=['members', 'test', 'chr22_cal', 'chr21_cal'],
        shared_cal_carriers=len(set(ids[L]) & set(ids[X])),
        bootstrap=dict(reps=REPS, seed=SEED, unit='selected carrier',
                       cal='union resampling; refit each threshold',
                       interval='percentile, paired across sources and seeds; fixed fitted models'),
        estimates=rows, mean_contrasts=means,
    )
    TABLE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(TABLE, summary)
    print('Wrote', TABLE)


if __name__ == '__main__':
    compare()
