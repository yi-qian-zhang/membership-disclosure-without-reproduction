"""Check continuous summaries and print the medians for Figures 1c,d and 5e."""
import argparse
import csv
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, median

from .intervals import rows


def verify(root):
    def table(name):
        with (root / (name + '.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    obj = json.loads((root / 'continuous' / 'aggregate.json').read_text())
    assert obj['model'] == 'DNABERT-2' and obj['train_chr'] == obj['test_chr'] == 22
    assert obj['window_nt'] == 288 and obj['center_nt'] == 96
    assert obj['nominal_fpr'] == .01 and obj['n_cal'] == 3000
    assert obj['bootstrap']['reps'] == 5000 and obj['bootstrap']['seed'] == 12292026
    assert obj['shared_cal_carriers'] <= min(obj['n_carriers'][2:])
    assert [q['chromosome'] for q in obj['panel']] == [22, 21]
    for q in obj['panel']:
        assert q['split_sizes'][1] - q['excluded_cal'] >= q['n'] == 3000
        assert sum(q['split_sizes']) <= q['phased'] <= q['anchors'] <= 24000
    epochs = (15, 50, 80, 150)
    scores = ('gain', 'loss')
    old = {(int(r['seed']), int(r['epoch'])): r for r in table('replications')
           if r['chr'] == '22' and r['model'] == 'B'
           and r['train_test'] == r['calibration'] == 'natural'}
    assert set(old) == set(product(range(3), epochs))
    cells = {(r['seed'], r['epoch'], r['score']): r for r in obj['estimates']}
    assert set(cells) == set(product(range(3), epochs, scores)) | {(None, 0, 'pre')}
    for (i, e, m), r in cells.items():
        for reference in ([old[i, e]] if e else old.values()):
            assert r['chr22'] == [int(reference[m+'_'+key]) for key in ('tp', 'fp')]
        for idx, (key, n) in enumerate([('tp', 50), ('fp', 3000)]):
            a, b = (r[k][idx] for k in ('chr22', 'chr21'))
            assert all(type(s) is int and 0 <= s <= n for s in (a, b))
            assert r[key+'_delta_pp'] == round(100*(b-a)/n, 4)
            lo, hi = r[key+'_ci95_pp']
            assert -100 <= lo <= hi <= 100
    cats = set(product(epochs, scores, ('tp', 'fp')))
    assert {(r['epoch'], r['score'], r['outcome']) for r in obj['mean_contrasts']} == cats
    for r in obj['mean_contrasts']:
        e, m, key = r['epoch'], r['score'], r['outcome']
        delta = mean(cells[i, e, m][key+'_delta_pp'] for i in range(3))
        assert isfinite(delta) and abs(delta-r['delta_pp']) <= .000051
        lo, hi = r['ci95_pp']
        assert -100 <= lo <= hi <= 100
    assert len(list(rows(obj))) == 34  # header, one baseline, 24 seed rows and eight means
    print('Checked 25 calibration pairs and 16 mean contrasts. Intervals read from the export.')

    local = [r for r in table('scores')
             if (r['model'], r['split'], r['epoch'], r['score'], r['order'])
             == ('B', '1234', '150', 'gain', '2971')]
    inserted = [r for r in local if r['calibration'] == 'matched']
    shuffled = [r for r in local if r['calibration'] == 'shuffled']
    shifted = [r for r in table('transfer')
               if (r['model'], r['epoch'], r['score'], r['rank_from_top'],
                   r['train_test'], r['calibration']) == ('B', '150', 'gain', '30', 'phased', 'chr21')]
    for group in (inserted, shuffled, shifted):
        assert sorted(r['seed'] for r in group) == ['s0', 's1', 's2']
    phased_fp, shuffled_fp = (median(int(r['fp']) for r in g) for g in (inserted, shuffled))
    print(f'FP medians, phased to base-shuffled calibration. Inserted {phased_fp} -> {shuffled_fp}')
    for idx, key in enumerate(('tp', 'fp')):
        before, after = (median(int(r[key]) for r in group) for group in (inserted, shifted))
        c, d = (median(cells[i, 150, 'gain'][k][idx] for i in range(3)) for k in ('chr22', 'chr21'))
        print(f'{key.upper()} medians, chr22 to chr21. Inserted {before} -> {after}, continuous {c} -> {d}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run Python without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().data)
