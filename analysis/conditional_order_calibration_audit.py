"""Research only: chronological conditional order calibration within each unordered set."""
import sys,json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD
z=np.load(sys.argv[1],allow_pickle=False);c=np.load(sys.argv[2],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
days=np.array([str(k[0]) for k in z['keys']]);dates=days.astype('datetime64[D]')
venues=np.array([int(k[1]) for k in z['keys']])-1
N=len(days);ids=np.arange(N);cal=(days>='2026-09-01')&(days<'2026-10-01');test=days>='2026-10-01'
assert (N,int(cal.sum()),int(test.sum()))==(24078,4553,9795)
o=np.asarray(ORD,dtype=int);truth=z['truth3t'].astype(int)
sets=np.array(list(combinations(range(6),3)))
mapping=(~(o[:,:,None]==np.arange(6)).any(1))[:,sets].all(2)
group=mapping.argmax(1);assert np.all(mapping.sum(1)==1)
assert np.array_equal(c['truth'],group[truth])
gidx=np.stack([np.flatnonzero(group==i) for i in range(20)])
assert gidx.shape==(20,6)
q=z['t_G_independent_positions'].astype(float);q/=q.sum(1,keepdims=True)
marg=c['venue_calibrated_mean'].astype(float);marg/=marg.sum(1,keepdims=True)
base=q@mapping;assert np.all(base>0)
q=q*(marg/base)[:,group]
cond=q/marg[:,group];assert np.allclose(cond[:,gidx].sum(2),1,atol=1e-6)
logc=np.log(cond.clip(1e-15))
feat=np.eye(6)[o].reshape(120,18)
# Conditional likelihood of six legal orderings of the observed three-boat set.
idx=gidx[group[truth]];target=(idx==truth[:,None]).argmax(1)
def fit(mask,local):
    ix=np.flatnonzero(mask);assert len(ix)>100
    vv=venues[ix];x=feat[idx[ix]];lp=logc[ix[:,None],idx[ix]]
    rr=np.arange(len(ix));yy=target[ix]
    n=25 if local else 1
    def obj(w):
        w=w.reshape(n,18)
        effect=np.broadcast_to(w[0],(len(ix),18)).copy()
        if local:effect+=w[vv+1]
        s=lp+np.einsum('nkd,nd->nk',x,effect)
        p=s-logsumexp(s,axis=1,keepdims=True)
        residual=np.exp(p);residual[rr,yy]-=1
        gradrow=np.einsum('nk,nkd->nd',residual,x)/len(ix)
        grad=np.zeros_like(w);grad[0]=gradrow.sum(0)
        if local:np.add.at(grad,vv+1,gradrow)
        reg=np.full_like(w,.01);reg[0]=.002
        return float(-p[rr,yy].mean()+np.sum(reg*w*w)),(grad+2*reg*w).ravel()
    r=minimize(obj,np.zeros(n*18),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-9})
    assert r.success,r.message
    return r.x.reshape(n,18)
def apply(out,mask,w):
    ix=np.flatnonzero(mask);v=venues[ix]
    effect=np.broadcast_to(w[0],(len(ix),18)).copy()
    if len(w)>1:effect+=w[v+1]
    s=logc[ix]+effect@feat.T
    s=s[:,gidx];pc=np.exp(s-logsumexp(s,axis=2,keepdims=True))*marg[ix,:,None]
    pp=np.empty((len(ix),120));pp[:,gidx.ravel()]=pc.reshape(len(ix),120)
    assert np.allclose(pp@mapping,marg[ix],atol=1e-7)
    out[ix]=pp
models={'X18_reference':q}
for local in (False,True):
    out=q.copy();apply(out,test,fit(cal,local))
    models['fixed_sep_'+('venue' if local else 'global')]=out
    for window in (30,60):
        out=q.copy()
        for d in np.unique(dates[test]):
            hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
            apply(out,test&(dates==d),fit(hist,local))
        models['rolling_'+str(window)+'_'+('venue' if local else 'global')]=out
dd=np.unique(dates[test]);dm=[test&(dates==d) for d in dd];dn=np.array([m.sum() for m in dm])
rng=np.random.default_rng(20261209);draw=rng.integers(0,len(dd),(4000,len(dd)))
def paired(x,y):
    a=np.array([(x[m]-y[m]).sum() for m in dm]);b=a[draw].sum(1)/dn[draw].sum(1)
    return {'delta':float(a.sum()/test.sum()),'ci95':np.quantile(b,[.025,.975]).tolist()}
def evaluate(p,mask):
    count=int(mask.sum());pr=p[ids,truth];loss=-np.log(pr.clip(1e-15))
    closs=-np.log((pr/marg[ids,group[truth]]).clip(1e-15))
    rank=np.argsort(-p,axis=1,kind='stable');r=(rank==truth[:,None]).argmax(1)+1
    return {'n':count,'logloss':float(loss[mask].mean()),'conditional_order_logloss':float(closs[mask].mean()),
            'brier':float(((p*p).sum(1)-2*pr+1)[mask].mean()),
            'rank_coverage':{str(k):float(100*(r[mask]<=k).mean()) for k in (1,6,12,18,24,40,60)},
            'position_logloss':[float(-np.log((p@(o[:,j,None]==np.arange(6)))[ids,o[truth,j]][mask].clip(1e-15)).mean()) for j in range(3)]}
report={'research_only':True,'production_eligible':False,'n':int(test.sum()),'date_range':[str(dd.min()),str(dd.max())],
 'limitations':['Historical period previously examined; not a prospective holdout','Base unordered probabilities frozen from earlier September venue fit; all additional updates use prior dates only','Pointwise day-bootstrap intervals are descriptive','No odds, payouts, wagers or production changes'],'models':{}}
baseline=-np.log(q[ids,truth].clip(1e-15))
for name,p in models.items():
    assert np.allclose(p.sum(1),1,atol=1e-6)
    assert np.allclose(p@mapping,marg,atol=1e-6)
    report['models'][name]={'all':evaluate(p,test),'loss_delta_vs_reference':paired(-np.log(p[ids,truth].clip(1e-15)),baseline),
        'monthly':{m:evaluate(p,test&np.char.startswith(days,m)) for m in sorted(set(x[:7] for x in days[test]))},
        'venue':{str(v+1):evaluate(p,test&(venues==v)) for v in sorted(set(venues[test]))}}
Path('conditional-order-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{m:{k:v for k,v in a.items() if k not in ('monthly','venue')} for m,a in report['models'].items()}}
Path('conditional-order-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
