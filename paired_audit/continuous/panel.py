"""Reconstruct chr22 or build chr21 using the same carrier partition and filters."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from .paths import PANEL, WORK
from .. import records
from ..layout import save
from pilot2 import human_canary
from pilot2.data import decode, encode


def carrier(row):
    return hashlib.sha256(('release1' + row['carrier']).encode()).hexdigest()


def array(rows):
    return np.stack([encode(row['seq']) for row in rows]).astype('u1')


def canonical(seq):
    return min(seq, seq.translate(str.maketrans('ACGT', 'TGCA'))[::-1])


def build(k):
    assert k in (21, 22)
    human = Path(os.environ['GLMEXT_DATA']) / 'human'
    vcf = human / f'ALL.chr{k}.GRCh38.phased.vcf.gz'
    genome = records.read_chrom_fasta(human / f'chr{k}.fa')
    records.PROBE_LEN = human_canary.PROBE_LEN = 288
    anchors = human_canary.build_canaries(
        human_canary.scan_variants(vcf, .001, 5), genome, 24000, seed=1228, min_gap=1000
    )
    pool, _ = records.strict_records(anchors, genome, vcf, 1228)
    seen = set()
    groups = [[], [], []]
    for v in pool:
        t = canonical(v['seq'][96:192])
        if t in seen:
            continue
        seen.add(t)
        bucket = int(carrier(v), 16) % 100
        groups[0 if bucket < 47 else 1 if bucket < 73 else 2].append(v)
    train, cal, test = groups
    with np.load(PANEL) as z:
        w = z['w']
        assert w.shape == (6050, 288) and np.all(z['o'] == 96)
        excluded = set()
        for row in z['train']:
            s = decode(row)
            excluded.update(canonical(s[j:j+96]) for j in range(193))
        if k == 21:
            excluded.update(canonical(decode(row[96:192])) for row in w[50:])

        def clean(rows):
            return [r for r in rows if canonical(r['seq'][96:192]) not in excluded]

        eligible = clean(cal)
        selected = eligible[:3000]
        assert len(selected) == 3000
        stats = dict(chromosome=k, anchors=len(anchors), phased=len(pool),
                     split_sizes=list(map(len, groups)), excluded_cal=len(cal)-len(eligible),
                     n=len(selected))
        if k == 22:
            assert np.array_equal(array(train[:6050]), z['train'])
            assert np.array_equal(array(train[6050:6250]), z['val'])
            selected = train[:50] + selected + clean(test)[:3000]
            assert np.array_equal(array(selected), w)
        else:
            np.save(WORK / 'external.npy', array(selected))
    # These keys and all arrays remain private.
    np.save(WORK / f'cluster{k}.npy', np.array([carrier(v) for v in selected]))
    save(WORK / f'panel{k}.json', stats)
    print('Verified', stats, flush=True)


if __name__ == '__main__':
    build(int(sys.argv[1]))
