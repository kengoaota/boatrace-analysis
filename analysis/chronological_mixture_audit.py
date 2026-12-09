"""Research: chronological calibrated probability mixtures; realized payouts are diagnostics only."""
import sys
from pathlib import Path
assert len(sys.argv)==5
frozen=sys.argv.pop()
p=Path(__file__).with_name('candidate_coverage_profit_audit.py')
src=p.read_text()
anchor='for k in (6,12,18,24):'
assert src.count(anchor)==1
exec(compile(src.split(anchor)[0],str(p),'exec'),globals())
z=np.load(frozen,allow_pickle=False)
lookup={tuple(k):i for i,k in enumerate(np.asarray(z['keys'],str))}
ix=np.array([lookup[tuple(k)] for k in keys])
assert np.array_equal(z['truth3t'][ix],truth)
names=sorted(k for k in z.files if k.startswith('t_'))
assert len(names)==8
preds=np.stack([q]+[z[k][ix] for k in names],axis=1).astype(float)
assert preds.shape==(n,9,120) and np.allclose(preds.sum(2),1)
preds/=preds.sum(2,keepdims=True)
dt=days.astype('datetime64[D]')
prior=np.r_[.25,np.full(8,.75/8)]
# EM with positive pseudo-observations anchored to a predeclared prior.
def fit(likelihood,anchor,strength):
    w=anchor.copy()
    for _ in range(80):
        r=likelihood*w
        r/=np.maximum(r.sum(1,keepdims=True),1e-30)
        v=(r.sum(0)+strength*anchor)/(len(r)+strength)
        if np.max(abs(v-w))<1e-7:return v
        w=v
    return w
def score(p,y,mask):
    a=p[mask];b=y[mask];ii=np.arange(len(b));v=a[ii,b]
    rank=np.argsort(-a,axis=1,kind='stable')
    top=rank[:,0];conf=a[ii,top];hit=top==b
    brier=np.sum(a*a,axis=1)-2*v+1
    bins=[]
    for lo,hi in zip([0,.05,.1,.15,.2,.3,.4,.6,.8],[.05,.1,.15,.2,.3,.4,.6,.8,1.01]):
        take=(conf>=lo)&(conf<hi)
        if take.any():bins.append(dict(n=int(take.sum()),confidence=float(conf[take].mean()),accuracy=float(hit[take].mean())))
    return dict(n=len(b),logloss=float(-np.log(np.maximum(v,1e-30)).mean()),brier=float(brier.mean()),top1_pct=100*float(hit.mean()),
        ece=float(sum(r['n']*abs(r['confidence']-r['accuracy']) for r in bins)/len(b)),bins=bins)
report=dict(n=n,period=[str(days.min()),str(days.max())],families=['X20']+names,research_only=True,production_eligible=False,
    limitations=['Same historical cohort repeatedly studied; no independent prospective proof','Only earlier dates are used for fitting mixture weights; first dates use fixed prior','Payout groups are descriptive post-result diagnostics and never model inputs','No current odds used; no claim of future returns'],markets={})
for market,pp,y,ks,mi in [('3t',preds,truth,(1,6,12,18,24),0),('3f',preds@mapping,tf,(1,2,3,4),1)]:
    likelihood=pp[idx,:,y]
    models={'X20':pp[:,0], 'equal_eight':pp[:,1:].mean(1), 'fixed75':np.einsum('nmk,m->nk',pp,prior)}
    weights={}
    for window in (30,60):
        for scope in ('global','venue'):
            label=f'rolling{window}_{scope}'
            out=np.empty_like(pp[:,0]);used=np.zeros((n,9))
            for d in np.unique(dt):
                old=(dt<d)&(dt>=d-np.timedelta64(window,'D'))
                today=dt==d
                w=fit(likelihood[old],prior,300) if old.sum()>=1500 else prior
                if scope=='global':
                    used[today]=w
                else:
                    for v in np.unique(venues[today]):
                        h=old&(venues==v)
                        used[today&(venues==v)]=fit(likelihood[h],w,300) if h.sum()>=50 and old.sum()>=1500 else w
                out[today]=np.einsum('nmk,nm->nk',pp[today],used[today])
            models[label]=out;weights[label]=used
    res={}
    for label,p in models.items():
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
        ranks=np.argsort(-p,axis=1,kind='stable')
        rr=np.argmax(ranks==y[:,None],axis=1)+1
        r={'all':score(p,y,np.ones(n,bool)),'monthly':{d:score(p,y,np.char.startswith(days,d)) for d in sorted(set(s[:7] for s in days))},
            'coverage':{str(k):float(100*(rr<=k).mean()) for k in ks}}
        # Compare the actual outcome rank within historical realized payout bands.
        bounds=[0,1000,3000,10000,100000000] if mi==0 else [0,400,1000,3000,100000000]
        r['realized_payout_diagnostic']=[]
        for lo,hi in zip(bounds,bounds[1:]):
            a=(paid[:,mi]>=lo)&(paid[:,mi]<hi)
            if a.any():r['realized_payout_diagnostic'].append(dict(lower_yen=lo,upper_yen=hi,n=int(a.sum()),mean_actual_rank=float(rr[a].mean()),mean_actual_probability=float(p[idx,y][a].mean())))
        if label in weights:r['last_day_mean_weights']=weights[label][dt==dt.max()].mean(0).tolist()
        res[label]=r
    report['markets'][market]=res
Path('chronological-mixture-summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({m:{k:{'logloss':v['all']['logloss'],'brier':v['all']['brier'],'ece':v['all']['ece'],'top1_pct':v['all']['top1_pct'],'coverage':v['coverage']} for k,v in a.items()} for m,a in report['markets'].items()},ensure_ascii=False))
