"""Historical probability calibration audit, not betting selection."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from annual_order_audit import ORD
z=np.load(sys.argv[1],allow_pickle=False);report=json.loads(Path(sys.argv[2]).read_text())
c=np.load(sys.argv[3],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=z['keys'];d=keys[:,0];v=keys[:,1].astype(int)-1;n=len(d);ii=np.arange(n)
assert n==len(set(map(tuple,keys)))==24078 and np.all((v>=0)&(v<24))
train=d<'2026-09-01';dev=(d>='2026-09-01')&(d<'2026-10-01');test=(d>='2026-10-01')&(d<='2026-12-06')
assert (train.sum(),dev.sum(),test.sum())==(9730,4553,9795)
a=ORD[:,0];y=z['truth3t'].astype(int);winner=a[y]
groups=np.stack([np.flatnonzero(a==l) for l in range(6)])
assert groups.shape==(6,20)
pos=np.empty(120,int)
for g in groups:pos[g]=np.arange(20)
def soft(x):return np.exp(x-logsumexp(x,axis=-1,keepdims=True))
def norm(q):return q/q.sum(axis=1,keepdims=True)
base=soft(np.log(z['t_A_current14'].astype(float).clip(1e-15))/report['calibration']['3t']['A_current14']['temperature'])
prior=norm(c['q3t'].astype(float).clip(1e-15))
def parts(q):
    joint=q[:,groups]
    p=joint.sum(axis=2)
    return p,joint/p[:,:,None]
p,h=parts(prior);lp=np.log(p.clip(1e-15));lh=np.log(h.clip(1e-15))
t=np.flatnonzero(train);vt=v[t];wt=winner[t];ot=pos[y[t]]
def fit_first(local,pen):
    # logit offsets; local venue effects shrink to zero under ridge.
    size=1+6+(144 if local else 0)
    def unpack(w):
        return w[0],w[1:7],w[7:].reshape(24,6) if local else np.zeros((24,6))
    def fun(w):
        temp,b,g=unpack(w);L=(1+temp)*lp[t]+b+g[vt]
        prob=soft(L);r=prob.copy();r[np.arange(len(t)),wt]-=1
        loss=-np.log(prob[np.arange(len(t)),wt].clip(1e-15)).mean()
        grad=[np.mean(np.sum(r*lp[t],axis=1))];grad.extend(r.mean(axis=0))
        if local:
            gr=np.zeros((24,6));np.add.at(gr,vt,r);grad.extend((gr/len(t)).ravel())
        weights=np.ones(size)*.01
        if local:weights[7:]=pen
        return loss+np.sum(weights*w*w),np.array(grad)+2*weights*w
    res=minimize(fun,np.zeros(size),jac=True,method='L-BFGS-B',bounds=[(-.7,2)]+[(-3,3)]*(size-1),options={'maxiter':250,'ftol':1e-11})
    assert res.success,res.message
    temp,b,g=unpack(res.x);return soft((1+temp)*lp+b+g[v]),res.x.tolist()
def fit_cond(local,pen):
    # conditional second/third calibration, winner-specific and venue-specific temperatures.
    # observed winner is only used to select training labels.
    size=7+(24 if local else 0)
    def inv(w,venues):
        return np.exp(w[0]+w[1:7][None,:]+(w[7:][venues,None] if local else 0))
    L=lh[t,wt]
    def fun(w):
        scale=inv(w,vt)[np.arange(len(t)) if local else np.zeros(len(t),int),wt]
        logits=L*scale[:,None];prob=soft(logits);r=prob.copy();r[np.arange(len(t)),ot]-=1
        g=(r*logits).sum(axis=1);grad=np.zeros(size);grad[0]=g.mean()
        np.add.at(grad[1:7],wt,g/len(t))
        if local:np.add.at(grad[7:],vt,g/len(t))
        weights=np.ones(size)*.01
        if local:weights[7:]=pen
        return -np.log(prob[np.arange(len(t)),ot].clip(1e-15)).mean()+np.sum(weights*w*w),grad+2*weights*w
    res=minimize(fun,np.zeros(size),jac=True,method='L-BFGS-B',bounds=[(-.8,.8)]*size,options={'maxiter':250,'ftol':1e-11})
    assert res.success,res.message
    sc=inv(res.x,v)
    return soft(lh*sc[:,:,None]),res.x.tolist()
def assemble(f,g):
    q=np.empty((n,120))
    q[:,groups]=f[:,:,None]*g
    assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
    return q
models={'A_current14':base,'N_two_head':prior};params={}
# Predeclared candidates, not optimized on evaluation period.
for label,local,pen in [('global',False,.1),('venue_strong',True,.1),('venue_weak',True,.01)]:
    f,fp=fit_first(local,pen);g,gp=fit_cond(local,pen)
    models[label+'_first']=assemble(f,h)
    models[label+'_joint']=assemble(f,g)
    params[label]={'first':fp,'conditional':gp}
def metrics(q,mask):
    idx=ii[mask];w=winner[idx];p,h=parts(q[idx]);actual=y[idx];nn=len(idx)
    qq=q[idx];qt=qq[np.arange(nn),actual];pt=p[np.arange(nn),w]
    fhat=p.argmax(axis=1);ohat=qq.argmax(axis=1);rank=1+(qq>qt[:,None]).sum(axis=1)
    onehot=np.eye(6)[w]
    return dict(n=nn,order_logloss=float(-np.log(qt.clip(1e-15)).mean()),first_logloss=float(-np.log(pt.clip(1e-15)).mean()),conditional23_logloss=float(-np.log((qt/pt).clip(1e-15)).mean()),first_brier=float(np.mean(np.sum((p-onehot)**2,axis=1))),first_accuracy_pct=100*float((fhat==w).mean()),order_accuracy_pct=100*float((ohat==actual).mean()),lane1_joint_pct=100*float((a[ohat]==0).mean()),mean_true_order_rank=float(rank.mean()),median_true_order_rank=float(np.median(rank)),mean_true_order_prob_pct=100*float(qt.mean()),mean_lane1_prob_pct=100*float(p[:,0].mean()),actual_lane1_pct=100*float((w==0).mean()),mean_first_probs_pct=(100*p.mean(axis=0)).tolist(),actual_first_pct=(100*onehot.mean(axis=0)).tolist())
scores={name:{'selection':metrics(q,dev),'evaluation':metrics(q,test)} for name,q in models.items()}
# Baseline included in the selection, so no unnecessary recalibration is required.
chosen=min((k for k in models if k!='A_current14'),key=lambda k:scores[k]['selection']['order_logloss'])
q=models[chosen]
def calibration(q,mask):
    idx=ii[mask];p,_=parts(q[idx]);w=winner[idx];bins=[]
    for lo in np.arange(10)/10:
        m=(p[:,0]>=lo)&(p[:,0]<(lo+.1) if lo<.9 else p[:,0]<=1)
        if m.any():bins.append({'lo':round(float(lo),1),'n':int(m.sum()),'pred':float(p[m,0].mean()),'actual':float((w[m]==0).mean())})
    return bins
j=ii[test];delta=-np.log(q[j,y[j]].clip(1e-15))+np.log(prior[j,y[j]].clip(1e-15))
days=sorted(set(d[j]));rows=np.array([[delta[d[j]==day].sum(),(d[j]==day).sum()] for day in days]);rng=np.random.default_rng(20261208)
boot=rows[rng.integers(0,len(days),(2000,len(days)))].sum(axis=1)
compare={'A_current14':base,'N_two_head':prior,'selected':q}
out=dict(n=n,training=int(train.sum()),selection=int(dev.sum()),evaluation=int(test.sum()),selected=chosen,scores=scores,
 strata={label:{name:metrics(p,test&m) for name,p in compare.items()} for label,m in [('lane1',winner==0),('lanes2_3',np.isin(winner,[1,2])),('lanes4_6',winner>=3)]},
 venues={str(j+1):{name:metrics(p,test&(v==j)) for name,p in compare.items()} for j in range(24) if (test&(v==j)).any()},
 calibration={name:calibration(p,test) for name,p in compare.items()},paired_order_logloss_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
 limitations=['no odds or payouts; probability research only','fixed historical cohort repeatedly explored, not prospective evidence','July-Aug inputs also used by upstream frozen model fitting; Sep selection and Oct-Dec6 evaluation','winner strata diagnostic uses observed winner after the fact only, never for inference','no production changes'])
Path('venue-order-calibration-audit.json').write_text(json.dumps({**out,'parameters':params},ensure_ascii=False,indent=2))
np.savez_compressed('venue-order-calibration-probabilities.npz',keys=keys,q3t=q.astype(np.float32))
print(json.dumps({k:v for k,v in out.items() if k not in ('venues','calibration')},ensure_ascii=False))
