"""Failure-pattern audit: chronological conditional outcome regimes, research only."""
import json,sqlite3,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities
from annual_form_audit import histories,relative

# Mutually exclusive structural classes: 1 wins or loses, outer boat present or absent.
REG=(ORD[:,0]!=0).astype(int)*2+(ORD>=3).any(axis=1).astype(int)
def regime_prob(q):
    return np.stack([q[:,REG==j].sum(axis=1) for j in range(4)],axis=1)
def binary_fit(x,y):
    def fn(w):
        z=x@w;p=expit(z)
        return float(np.mean(np.logaddexp(0,z)-y*z)+.01*np.dot(w[1:],w[1:])), x.T@(p-y)/len(y)+np.r_[0.,.02*w[1:]]
    r=minimize(fn,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
    if not r.success:raise RuntimeError(str(r.message))
    return r.x
def race_features(x,h):
    a=x[:,:,9:13]; n=a[:,:,0]; m=a[:,:,2]
    f=np.column_stack([np.ones(len(x)),a[:,0],a[:,1:3].mean(axis=1),a[:,3:].mean(axis=1),
        n[:,0]-n[:,1:].max(axis=1),m[:,0]-m[:,1:].max(axis=1),n[:,3:].max(axis=1)-n[:,:3].max(axis=1),
        m[:,3:].max(axis=1)-m[:,:3].max(axis=1),n.std(axis=1),m.std(axis=1),
        h[:,0,0]-h[:,1:,0].max(axis=1),h[:,3:,0].max(axis=1)-h[:,:3,0].max(axis=1),
        h[:,0,3]-h[:,1:,3].max(axis=1)])
    return f
def audit(q,y,pay):
    truth=(ORD[None,:,:]==y[:,None,:]).all(axis=2).argmax(axis=1)
    rp=regime_prob(q); pred=ORD[q.argmax(axis=1)]
    result=metrics(pred,y,pay)
    result.update(log_loss=round(float(-np.log(q[np.arange(len(y)),truth].clip(1e-15)).mean()),5),
        regime_accuracy_pct=round(float(100*(rp.argmax(axis=1)==REG[truth]).mean()),3),
        lane1_loss_brier=round(float(((rp[:,2:].sum(axis=1)-(REG[truth]>=2))**2).mean()),5),
        outer_top3_brier=round(float(((rp[:,[1,3]].sum(axis=1)-(REG[truth]%2))**2).mean()),5))
    return result
def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,cov=data(db)
        hist,matched=histories(db,keys)
    d=np.array([k[0] for k in keys])[matched];v=np.array([k[1] for k in keys])[matched]
    x=x[matched];y=y[matched];pay=pay[matched];hist=hist[matched]
    tr=d<=TRAIN_END;dev=(d>'2026-06-30')&(d<'2026-10-01');te=d>='2026-10-01'
    if min(tr.sum(),dev.sum(),te.sum())<5000:raise ValueError('insufficient chronological cohort')
    z=np.concatenate([x,relative(x),hist,hist-hist.mean(axis=1,keepdims=True)],axis=2)
    def model(a):
        w=[fit(a[tr],y[tr],j) for j in range(3)]
        return probabilities(a[~tr],w)
    base=model(x); enhanced=model(z)
    f=race_features(x,hist)
    lose=y[:,0]!=0; outer=(y>=3).any(axis=1)
    # Independent conditional event estimates; no result or same-day features.
    wl=binary_fit(f[tr],lose[tr]); pl=expit(f[~tr]@wl)
    po=[]
    for value in (False,True):
        m=tr&(lose==value)
        wo=binary_fit(f[m],outer[m]);po.append(expit(f[~tr]@wo))
    regime=np.stack([(1-pl)*(1-po[0]),(1-pl)*po[0],pl*(1-po[1]),pl*po[1]],axis=1)
    rp=regime_prob(enhanced)
    conditional=enhanced/np.maximum(rp[:,REG],1e-15)
    models={'baseline':base,'combined':enhanced}
    for alpha in (.25,.5,.75,1.):
        q=conditional*((1-alpha)*rp[:,REG]+alpha*regime[:,REG])
        assert np.allclose(q.sum(axis=1),1)
        models['regime_mix_'+str(alpha)]=q
    dy=d[~tr]; yy=y[~tr]; pp=pay[~tr]; vv=v[~tr]; month=dy.astype('U7')
    de=dy<'2026-10-01'; final=~de
    # Choose calibration by proper probability score, not lucky payout.
    selected=min(models,key=lambda k:audit(models[k][de],yy[de],pp[de])['log_loss'])
    result={k:{'development':audit(q[de],yy[de],pp[de]),'final':audit(q[final],yy[final],pp[final])} for k,q in models.items()}
    pb=ORD[base.argmax(axis=1)];pe=ORD[enhanced.argmax(axis=1)]
    common=(pb!=yy).any(axis=1)&(pe!=yy).any(axis=1)
    def failure(mask):
        a=yy[mask]; b=pb[mask]
        ov=(b[:,:,None]==a[:,None,:]).any(axis=2).sum(axis=1)
        return dict(n=int(mask.sum()),lane1_lost_pct=round(float(100*(a[:,0]!=0).mean()),3),
          outer_in_top3_pct=round(float(100*(a>=3).any(axis=1).mean()),3),
          outer_winner_pct=round(float(100*(a[:,0]>=3).mean()),3),
          three_same_wrong_order_pct=round(float(100*((ov==3)&(b!=a).any(axis=1)).mean()),3),
          exactly_two_same_pct=round(float(100*(ov==2).mean()),3))
    q=models[selected]
    # Reliability table for lane-1 loss, using fixed bins (not optimized on outcome).
    p=regime_prob(q)[:,2:].sum(axis=1); bins=[]
    for lo,hi in zip(np.arange(0,1,.2),np.arange(.2,1.01,.2)):
        m=final&(p>=lo)&(p<hi)
        if m.any():bins.append(dict(range=[round(float(lo),1),round(float(hi),1)],n=int(m.sum()),predicted=round(float(p[m].mean()*100),3),observed=round(float((yy[m,0]!=0).mean()*100),3)))
    report=dict(research_only=True,train_n=int(tr.sum()),development_n=int(de.sum()),final_n=int(final.sum()),
        failure_all=failure(final),failure_common=failure(final&common),models=result,selected_by_development_logloss=selected,
        final_monthly={s:audit(q[final&(month==s)],yy[final&(month==s)],pp[final&(month==s)]) for s in sorted(set(month[final]))},
        lane1_loss_calibration=bins,limitations=['previously viewed historical holdout; not prospective','single-winner complete records only','no verified historical exhibition or pre-race actual course features in this test','no production or wagering decisions'])
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
