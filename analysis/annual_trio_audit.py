"""Trio membership and conditional substitution audit; retrospective research only."""
import json,sqlite3,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD,TRIOS,GROUP
from annual_return_audit import probabilities
from annual_form_audit import histories,relative

T=np.array(TRIOS)
IN=(T[:,:,None]==np.arange(6)[None,None,:]).any(axis=1)
OVER=(IN.astype(int)@IN.astype(int).T)
ADJ=OVER==2
def membership(q):
    return np.stack([q[:,GROUP==j].sum(axis=1) for j in range(20)],axis=1)
def features(x,h):
    a=np.concatenate([x[:,:,:13],h[:,:,[0,1,3,5,6,10,15]]],axis=2)
    # Pool strengths of candidate members and omitted boats, with within-trio dispersion.
    inside=a[:,T,:]
    outside=a[:,np.array([np.flatnonzero(~row) for row in IN]),:]
    s=inside.mean(axis=2)
    gap=s-outside.mean(axis=2)
    spread=inside[:,:,:,9:].std(axis=2)
    # Lane pattern and ability spread are computed only from pre-race entries.
    return np.concatenate([s,gap[:,:,6:],spread],axis=2)
def fit_trio(z,y):
    def objective(w):
        a=z@w; norm=logsumexp(a,axis=1)
        p=np.exp(a-norm[:,None]); p[np.arange(len(y)),y]-=1
        return float(np.mean(norm-a[np.arange(len(y)),y])+.005*np.dot(w,w)),np.einsum('nt,ntd->d',p,z)/len(y)+.01*w
    res=minimize(objective,np.zeros(z.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x
def softmax(z):
    return np.exp(z-logsumexp(z,axis=1)[:,None])
def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,cov=data(db)
        hist,matched=histories(db,keys)
    d=np.array([k[0] for k in keys])[matched];v=np.array([k[1] for k in keys])[matched]
    x=x[matched];hist=hist[matched];y=y[matched];pay=pay[matched]
    tr=d<=TRAIN_END
    z=np.concatenate([x,relative(x),hist,hist-hist.mean(axis=1,keepdims=True)],axis=2)
    w=[fit(z[tr],y[tr],j) for j in range(3)]
    q=probabilities(z[~tr],w)
    ty=np.array([np.flatnonzero((T==np.sort(row)).all(axis=1))[0] for row in y])
    ftrain=features(x[tr],hist[tr]);wt=fit_trio(ftrain,ty[tr]);del ftrain
    direct=softmax(features(x[~tr],hist[~tr])@wt)
    base=membership(q);n=len(q);ii=np.arange(n)
    dy=d[~tr];yy=y[~tr];pp=pay[~tr];truth=ty[~tr];vv=v[~tr]
    dev=dy<'2026-10-01';final=~dev
    if min(tr.sum(),dev.sum(),final.sum())<5000:raise ValueError('insufficient chronological coverage')
    base_trio=base.argmax(axis=1)
    pair_list=np.array([(a,b) for a in range(6) for b in range(a+1,6)])
    pair_mask=IN[:,pair_list[:,0]]&IN[:,pair_list[:,1]]
    def trio_from_pair(p):
        pair=(p@pair_mask.astype(float)).argmax(axis=1)
        return np.where(pair_mask[:,pair].T,p,-1).argmax(axis=1)
    def ordered(t):
        return ORD[np.where(GROUP[None,:]==t[:,None],q,-1).argmax(axis=1)]
    def report(t,m):
        pr=ordered(t); r=metrics(pr[m],yy[m],pp[m]);r['trio_exact_pct']=round(float(100*(t[m]==truth[m]).mean()),3)
        return r
    mixtures={str(a):(1-a)*base+a*direct for a in (0.,.25,.5,.75,1.)}
    def loss(p,m):
        return float(-np.log(np.clip(p[ii,truth][m],1e-15,1)).mean())
    pick=min(mixtures,key=lambda a:loss(mixtures[a],dev))
    mix=mixtures[pick]
    marg=mix@IN.astype(float)
    top3=np.sort(np.argsort(-marg,axis=1)[:,:3],axis=1)
    marginal_trio=(top3[:,None,:]==T[None,:,:]).all(axis=2).argmax(axis=1)
    methods={'baseline_joint_trio':base_trio,'direct_trio':direct.argmax(axis=1),'selected_mixture':mix.argmax(axis=1),
             'marginal_top3':marginal_trio,'pair_then_conditional_third':trio_from_pair(mix)}
    # Exactly-two subset is diagnostic only. No observed result is an input to any forecast.
    two=(OVER[base_trio,truth]==2)
    old=IN[base_trio]; actual=IN[truth]
    miss=old&~actual; added=actual&~old
    conditional=np.where(ADJ[base_trio],mix,0)
    norm=conditional.sum(axis=1)
    conditional=conditional/np.maximum(norm[:,None],1e-15)
    cm=conditional@IN.astype(float)
    weakest=np.where(old,marg,np.inf).argmin(axis=1)
    cond_drop=np.where(old,cm,np.inf).argmin(axis=1)
    added_marg=np.where(~old,marg,-1).argmax(axis=1)
    cond_add=np.where(~old,cm,-1).argmax(axis=1)
    replacement=conditional.argmax(axis=1)
    def diagnosis(m):
        m=m&two
        def pct(x):return round(float(100*x[m].mean()),3) if m.any() else None
        return dict(n=int(m.sum()),random_drop_baseline_pct=100/3,random_add_baseline_pct=100/3,
            random_swap_baseline_pct=100/9,weakest_marginal_drop_pct=pct(miss[ii,weakest]),
            conditional_drop_pct=pct(miss[ii,cond_drop]),marginal_add_pct=pct(added[ii,added_marg]),
            conditional_add_pct=pct(added[ii,cond_add]),joint_substitution_exact_pct=pct(replacement==truth))
    # Unconditional discrimination of exactly-two event, not conditioning the decision on actual results.
    def probability_bins(p,event,m):
        bins=[]
        for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.01,.1)):
            s=m&(p>=lo)&(p<hi)
            if s.any():bins.append(dict(n=int(s.sum()),range=[round(float(lo),1),round(float(hi),1)],
                 expected_pct=round(float(100*p[s].mean()),3),actual_pct=round(float(100*event[s].mean()),3)))
        return bins
    out=dict(research_only=True,training_n=int(tr.sum()),development_n=int(dev.sum()),final_n=int(final.sum()),
        mixture_selected_by_development_trio_logloss=pick,
        mixture_logloss={a:{'development':round(loss(p,dev),6),'final':round(loss(p,final),6)} for a,p in mixtures.items()},
        methods={k:{'development':report(t,dev),'final':report(t,final)} for k,t in methods.items()},
        exactly_two_diagnostic={'development':diagnosis(dev),'final':diagnosis(final)},
        exactly_two_calibration=probability_bins(norm,two,final),
        selected_monthly={m:report(methods['selected_mixture'],final&(dy.astype('U7')==m)) for m in sorted(set(dy[final].astype('U7')))},
        limitations=['exactly-two subgroup is retrospective diagnostic, never a known pre-race condition','same historical holdout previously examined; no prospective proof','no odds, no verified exhibition inputs, no live model or purchase decisions'])
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
