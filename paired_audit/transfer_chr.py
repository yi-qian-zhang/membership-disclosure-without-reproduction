"""Construct a private chr21 calibration pool using the same site filters."""
import os
from pathlib import Path
import numpy as np
from .records import strict_records, scan_variants, read_chrom_fasta, build_canaries, load_canaries, encode
from .layout import W
if W.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
    raise SystemExit("Use a private AUDIT_WORK outside this checkout.")
root=Path(os.environ['GLMEXT_DATA'])/'human'
out=W/'transfer'
out.mkdir(exist_ok=True,parents=True,mode=0o700)
vcf=root/'ALL.chr21.GRCh38.phased.vcf.gz'
genome=read_chrom_fasta(root/'chr21.fa')
vv=scan_variants(vcf,.001,5)
cand=build_canaries(vv,genome,n=7000,seed=20261030,min_gap=1000)
strict,_=strict_records(cand,genome,vcf,20261030)
seen=set()
for file in ['strict_train400','strict_external6000']:
    seqs,_=load_canaries(root.parent/'reviewer_20261030_v1'/(file+'.npz'))
    seen.update(x.astype('u1').tobytes() for x in seqs)
pool=[]
for rec in strict:
    s=encode(rec['seq']).astype('u1')
    if s.tobytes() in seen or (5-s[::-1]).tobytes() in seen:continue
    seen.add(s.tobytes())
    pool.append(s)
assert len(pool)>=3000,len(pool)
np.save(out/'chr21.npy',np.stack(pool[:3000]))
print('READY',len(pool))
