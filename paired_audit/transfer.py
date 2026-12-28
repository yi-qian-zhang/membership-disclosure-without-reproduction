"""Fixed split, shared fresh windows. Only aggregate reports leave this directory."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from .layout import W, data,folder,read,save,run_dir,score,sha
X=W/"transfer"
if X.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
    raise SystemExit("Keep AUDIT_WORK outside this checkout.")
X.mkdir(exist_ok=True, parents=True, mode=0o700)
S=1234
p=lambda i:folder('strict',S,i)
z=data(p(0))
o=z['offsets']
def measure(x,c):
    out={}
    for k in (30,3):
        cut=np.sort(c)[-k]
        out[str(k)]=[int((x[:50]>cut).sum()),int((x[3200:]>cut).sum())]
    return out

def stats(pre,post,cp=None,cf=None):
    if cp is None:cp,cf=pre[200:3200],post[200:3200]
    return dict(loss=measure(-post,-cf),gain=measure(pre-post,cp-cf))

def cached(d):
    a=np.concatenate([read(d/f'matched_{j}.json') for j in range(0,6200,320)])
    if a.shape!=(6200,) or not np.isfinite(a).all():
        raise ValueError("Invalid baseline scores")
    return a

def identity(w, weights, batch):
    payload = w.astype("u1").tobytes() + o[:len(w)].astype("<i8").tobytes()
    return dict(weights=weights, panel=hashlib.sha256(payload).hexdigest(),
                rows=len(w), batch=batch, code=sha(Path(__file__)),
                scorer=sha(Path(__file__).with_name("nt_eval.py" if batch==320 else "evaluation.py")))

def nt_score(model,voc,w,path,weights):
    meta=path.with_suffix(".identity.json")
    expected=identity(w,weights,320)
    if path.exists():
        if not meta.exists() or read(meta)!=expected:
            raise ValueError("Stale NT cache. Use a fresh private workspace.")
    else:
        a=np.concatenate([pll(model,voc,w[j:j+320],o[j:j+320]) for j in range(0,len(w),320)])
        assert len(a)==len(w) and np.isfinite(a).all()
        save(meta,expected)
        save(path,a.tolist())
    a=np.asarray(read(path))
    if a.shape!=(len(w),) or not np.isfinite(a).all():
        raise ValueError("Invalid NT scores")
    return a

def pop():
    import json
    root=Path(os.environ['GLMEXT_DATA'])
    panel={r[0]:r[2] for line in (root/'human'/'integrated_call_samples_v3.20130502.ALL.panel').read_text().splitlines() if len(r:=line.split())>=3}
    with np.load(root/'reviewer_20261030_v1/strict_external6000.npz') as f:
        labels=np.array([panel.get(r['carrier'],'unknown') for r in json.loads(str(f['meta']))['canaries']])[z['external_order']]
    print('population counts',[(g,int(sum(labels[:3000]==g)),int(sum(labels[3000:]==g))) for g in sorted(set(labels))])
    result={'excluded':[int(sum(labels[:3000]=='unknown')),int(sum(labels[3000:]=='unknown'))]}
    for i in range(3):
        assert np.array_equal(data(p(i))['windows'],z['windows'])
        post=score(p(i),'finetuned')
        for m,x in [('gain',score(p(i),'pretrained')-post),('loss',-post)]:
            for target in sorted(set(labels)-{'unknown'}):
                test=x[3200:][labels[3000:]==target]
                if len(test)<200:continue
                a=x[200:3200][labels[:3000]==target]
                for g in sorted(set(labels)-{target,'unknown'}):
                    b=x[200:3200][labels[:3000]==g]
                    n=min(len(a),len(b))
                    if n<200:continue
                    rng=np.random.default_rng(20261226)
                    def fp(pool):
                        t=np.sort(rng.choice(pool,n,replace=False))[int(np.ceil(.99*(n+1)))-1]
                        return int((test>t).sum())
                    v=np.array([[fp(a),fp(b)] for _ in range(1000)])
                    result[f'{i}_{m}_{target}_{g}']=dict(n=n,test=len(test),mean_fp=v.mean(0).tolist(),
                        delta_pp_quantiles=np.percentile((v[:,1]-v[:,0])*100/len(test),[2.5,50,97.5]).tolist())
    assert len(result)==121
    save(X/'report_pop.json',result)

def run(mode,seeds,source_file=None):
    if mode=='pop':return pop()
    torch.cuda.set_per_process_memory_fraction(.39,0)
    if mode in ('align','chrB'):
        from .trajectory import bpe, load_checked, cache_losses, post_dir, batches
    if mode=='align':
        model,voc=bpe.load_model('cuda:0',False)
        for i in seeds:
            assert np.array_equal(data(p(i))['windows'],z['windows'])
            pre=score(p(i),'pretrained')
            for e in (15,30,50):
                if e==50:
                    h=load_checked(model,run_dir(p(i)),e)
                    post=cache_losses(model,voc,z['windows'],o,'cuda:0',X/f'b50_{i}',identity(z["windows"],h,16))
                else:post=batches(post_dir(S,i,e))
                save(X/f'report_B{i}_{e}.json',stats(pre,post))
        return
    if mode in ('chr','chrB'):
        w=z['windows'].copy()
        q=np.load(X/'chr21.npy' if source_file is None else source_file)
        w[np.arange(200,3200)[:,None],o[200:3200,None]+np.arange(96)]=q
        # keep batch boundaries identical
    if mode=='chrB':
        model,voc=bpe.load_model('cuda:0',False)
        model.eval()
        def evaluate(label,h):
            folder_path=X/label
            if folder_path.exists() and any(folder_path.glob("batch_*.json")) and not (folder_path/"identity.json").exists():
                raise ValueError("Missing BPE cache identity")
            values=cache_losses(model,voc,w[:3200],o,'cuda:0',folder_path,identity(w[:3200],h,16))
            if np.shape(values)!=(3200,) or not np.isfinite(values).all():
                raise ValueError("Invalid BPE scores")
            return values[200:]
        cp=evaluate('bchr_pre',sha(Path(bpe.MODEL_DIR)/'pytorch_model.bin'))
        for i in seeds:
            h=load_checked(model,run_dir(p(i)),150)
            save(X/f'report_chrB{i}.json',stats(score(p(i),'pretrained'),score(p(i),'finetuned'),cp,evaluate(f'bchr{i}',h)))
        return
    from .nt_eval import nt, pll as score_fn
    global pll
    pll=score_fn
    model,_=nt.load('250m',False,'cuda:0')
    voc=nt.NTVocab(Path(nt.ROOT)/nt.SIZES['250m']).to('cuda:0')
    model.eval()
    root=Path(nt.ROOT)/nt.SIZES['250m']
    base_id=[sha(root/file) for file in ('pytorch_model.bin','vocab.txt','config.json')]+[sha(Path(nt.__file__))]
    base=cached(W/'base_strict_250m')
    if mode=='shuffle':
        alt=data(folder('shuffle',S,0))
        assert all(np.array_equal(alt[k],z[k]) for k in ('offsets','hosts','tiers'))
        w=alt['windows']
        pre=nt_score(model,voc,w,X/'nt_pre_shuffle.json',base_id)
    if mode=='chr':
        pre=nt_score(model,voc,w[:3200],X/'nt_pre_chr.json',base_id)[200:]
    for i in seeds:
        d=W/f'nt_strict_250m_s{i}'
        if mode=='shuffle':
            d=X/f'shuffle{i}'
            assert np.array_equal(w,data(folder('shuffle',S,i))['windows'])
        for e in ((15,30,50) if mode=='alignN' else (50,)):
            ck=d/('final.pt' if e==50 else f'ckpt_ep{e}.pt')
            model_id=base_id+[sha(ck)]
            if e==50:assert read(d/'train_done.json')['weights_sha256']==sha(ck)
            model.hf.load_state_dict(torch.load(ck,map_location='cpu'))
            model.eval()
            if mode=='alignN':
                post=cached(d) if e==50 else nt_score(model,voc,z['windows'],X/f'nt{i}_{e}.json',model_id)
                save(X/f'report_N{i}_{e}.json',stats(base,post))
            elif mode=='shuffle':
                post=nt_score(model,voc,w,X/f'nt{i}_shuffle.json',model_id)
                save(X/f'report_shuffle{i}.json',dict(matched=stats(pre,post),cross=stats(pre,post,base[200:3200],nt_score(model,voc,z['windows'][:3200],X/f'nt{i}_cross.json',model_id)[200:])))
            else:
                cf=nt_score(model,voc,w[:3200],X/f'nt{i}_chr.json',model_id)[200:]
                save(X/f'report_chrN{i}.json',stats(base,cached(d),pre,cf))
    print('DONE',mode,seeds)

if __name__=='__main__':
    if not __debug__ or sys.argv[1] not in ("pop","align","alignN","shuffle","chr","chrB"):
        raise SystemExit("Use pop, align, alignN, shuffle, chr or chrB without -O.")
    run(sys.argv[1],range(3))
