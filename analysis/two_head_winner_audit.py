"""Research only: separate lane-1 win probability and conditional outside winner.
No current outcome, odds, or payout features. No production or purchase changes.
"""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from annual_order_audit import ORD

z=np.load(sys.argv[1],allow_pickle=False)
report=json.loads(Path(sys.argv[2]).read_text())
c=np.load(sys.argv[3],allow_pickle=False)
assert np.array_equal(z['keys'],c['keys']) and np.array_equal(z['truth3t'],c['truth3t'])
keys=z['keys'];d=keys[:,0];v=keys[:,1].astype(int);n=len(d);ix=np.arange(n)
assert n==len(set(map(tuple,keys)))==24078
train=d<'2026-09-01';dev=(d>='2026-09-01')&(d<'2026-10-01');test=(d>='2026-10-01')&(d<='2026-12-06')
assert (train.sum(),dev.sum(),test.sum())==(9730,4553,9795)
order=ORD[z['truth3t']];y=order[:,0];is1=(y==0).astype(int);a,b,k=ORD.T
def normal(q):
    q=np.asarray(q,dtype=float).clip(1e-15)
    return q/q.sum(axis=1,keepdims=True)
def margin(q):
    return np.column_stack([q[:,a==j].sum(axis=1) for j in range(6)])
def calibrated(name):
    q=z['t_'+name].astype(float)
    p=np.log(q.clip(1e-15))/report['calibration']['3t'][name]['temperature']
    return np.exp(p-logsumexp(p,axis=1,keepdims=True))
base=calibrated('A_current14');cond=normal(c['q3t'])
pbase=margin(base);pcond=margin(cond)
names=['A_current14','B_skill_course','C_exhibition','D_equipment','F_recent_form','G_independent_positions']
features=[pcond]
for name in names:
    q=calibrated(name);p=margin(q)
    t=np.column_stack([q[:,(ORD==j).any(axis=1)].sum(axis=1) for j in range(6)])
    features.extend([p,t,p[:,0,None]-p[:,1:],np.sort(p[:,1:],axis=1)])
X=np.column_stack([*features,np.eye(24)[v-1],keys[:,2].astype(int)/12])
X=np.clip((X-X[train].mean(axis=0))/np.maximum(X[train].std(axis=0),.02),-8,8)
# Train each head only with July-August labels; conditional head sees only
# historical non-lane-1 winners. At inference both heads run on every race.
outside=train&(y!=0)
B={'frozen':pcond[:,0]}
O={'frozen':normal(pcond[:,1:])}
for reg in (.01,.1,1.0):
    m=LogisticRegression(C=reg,max_iter=500,random_state=20261208)
    m.fit(X[train],is1[train]);assert np.array_equal(m.classes_,[0,1])
    B[f'logit_{reg}']=m.predict_proba(X)[:,1]
    m=LogisticRegression(C=reg,max_iter=500,random_state=20261208)
    m.fit(X[outside],y[outside]);assert np.array_equal(m.classes_,np.arange(1,6))
    O[f'logit_{reg}']=m.predict_proba(X)
for leaves in (7,15):
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=20261208)
    m.fit(X[train],is1[train]);assert np.array_equal(m.classes_,[0,1])
    B[f'tree_{leaves}']=m.predict_proba(X)[:,1]
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=leaves,min_samples_leaf=100,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=20261208)
    m.fit(X[outside],y[outside]);assert np.array_equal(m.classes_,np.arange(1,6))
    O[f'tree_{leaves}']=m.predict_proba(X)
def binary_loss(p,mask):
    p=p.clip(1e-15,1-1e-15)
    return float(-np.mean(np.where(is1[mask],np.log(p[mask]),np.log1p(-p[mask]))))
def outer_loss(q,mask):
    j=ix[mask&(y!=0)]
    return float(-np.log(q[j,y[j]-1].clip(1e-15)).mean())
# Predeclared selection: September proper scoring rules, never evaluation results.
s1=min(B,key=lambda name:binary_loss(B[name],dev))
s2=min(O,key=lambda name:outer_loss(O[name],dev))
p=B[s1];o=O[s2]
first=np.column_stack([p,(1-p[:,None])*o])
assert np.allclose(first.sum(axis=1),1)
# Retain frozen conditional P(2,3|1); enumerate all 120 possible orders.
new=cond*first[:,a]/pcond[:,a]
assert np.isfinite(new).all() and np.allclose(new.sum(axis=1),1)
def score(q,mask):
    j=ix[mask];p=margin(q);w=p.argmax(axis=1);t=q.argmax(axis=1);win=a[t]
    yy=y[j];nn=len(j);outerj=j[y[j]!=0];prob=p[:,0]
    actual1=yy==0
    qtrue=q[j,z['truth3t'][j]]
    firsttrue=p[j,yy]
    # First-place marginal decisions and first-place of joint modal order differ.
    return dict(n=nn,first_hit_pct=100*float((w[j]==yy).mean()),
      lane1_marginal_argmax_pct=100*float((w[j]==0).mean()),
      lane1_joint_argmax_pct=100*float((win[j]==0).mean()),
      actual_lane1_pct=100*float(actual1.mean()),mean_lane1_prob_pct=100*float(prob[j].mean()),
      binary_loss=binary_loss(prob,mask),binary_brier=float(np.mean((prob[j]-is1[j])**2)),
      binary_auc=float(roc_auc_score(is1[j],prob[j])) if len(set(is1[j]))==2 else None,
      non1_detection_pct=100*float((prob[outerj]<.5).mean()),
      outside_conditional_hit_pct=100*float((p[outerj,1:].argmax(axis=1)+1==y[outerj]).mean()),
      outside_n=len(outerj),first_logloss=float(-np.log(firsttrue.clip(1e-15)).mean()),
      conditional23_logloss=float(-np.log((qtrue/firsttrue).clip(1e-15)).mean()),
      order_logloss=float(-np.log(qtrue.clip(1e-15)).mean()),
      order_hit_pct=100*float((t[j]==z['truth3t'][j]).mean()),
      actual_counts=np.bincount(yy,minlength=6).tolist(),
      predicted_first_counts=np.bincount(w[j],minlength=6).tolist())
models={'A_current14':base,'K_conditional':cond,'N_two_head':new}
stats={name:{'selection':score(q,dev),'evaluation':score(q,test)} for name,q in models.items()}
# Paired day-block interval for probability score improvements.
j=ix[test];delta=-np.log(new[j,z['truth3t'][j]].clip(1e-15))+np.log(cond[j,z['truth3t'][j]].clip(1e-15))
days=sorted(set(d[j]));rows=np.array([[delta[d[j]==day].sum(),(d[j]==day).sum()] for day in days])
rng=np.random.default_rng(20261208);boot=rows[rng.integers(0,len(days),(2000,len(days)))].sum(axis=1)
out=dict(n=n,fit_n=int(train.sum()),outside_fit_n=int(outside.sum()),selection_n=int(dev.sum()),evaluation_n=int(test.sum()),selected_binary=s1,selected_outside=s2,
 binary_selection={name:binary_loss(p,dev) for name,p in B.items()},outside_selection={name:outer_loss(q,dev) for name,q in O.items()},
 models=stats,paired_order_logloss_delta_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
 venues={str(i):{name:score(q,test&(v==i)) for name,q in models.items()} for i in range(1,25) if (test&(v==i)).sum()>0 and (test&(v==i)&(y!=0)).sum()>0},
 limitations=['historical replay of repeatedly explored cohort; not prospective evidence','frozen inputs through historical date, train Jul-Aug, select Sep, evaluate Oct-Dec6','conditional second and third stages kept frozen, no current actual winner at inference','no odds or payouts, no betting decisions, no production change'])
Path('two-head-winner-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('two-head-winner-probabilities.npz',keys=keys,q3t=new.astype(np.float32),first=first.astype(np.float32))
print(json.dumps({k:v for k,v in out.items() if k!='venues'},ensure_ascii=False))
