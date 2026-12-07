"""Odds-free conditional finishing-order structure audit on frozen probabilities."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict,deque,Counter
from datetime import date
from scipy.optimize import minimize
from scipy.special import logsumexp
import numpy as np
from annual_order_audit import ORD,TRIOS,GROUP
dbpath,probpath,reportpath=sys.argv[1:]
z=np.load(probpath,allow_pickle=False);report=json.loads(Path(reportpath).read_text())
keys=[(d,int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);n=len(d);idx=np.arange(n)
cal=d<'2026-09-01';dev=(d>='2026-09-01')&(d<'2026-10-01');hold=d>='2026-10-01'
assert (cal.sum(),dev.sum(),hold.sum())==(9730,4553,9795)
truth={'3t':z['truth3t'],'3f':z['truth3f']}
markets={'3t':('3連単','３連単'),'3f':('3連複','３連複')}
settled={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for m,aliases in markets.items():
        a=defaultdict(set)
        for day,venue,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[day,venue,r].add((nums if m=='3t' else tuple(sorted(nums)),int(yen)))
        orders=ORD if m=='3t' else np.array(TRIOS)
        assert all(len(a[k])==1 and next(iter(a[k]))[0]==tuple(orders[truth[m][i]]) for i,k in enumerate(keys))
        settled[m]=np.array([next(iter(a[k]))[1] for k in keys])
    odds={}
    for (tab,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name) LIKE '%odds%'"):
        safe='"'+tab.replace('"','""')+'"';odds[tab]=db.execute('SELECT COUNT(*) FROM '+safe).fetchone()[0]


# Frozen models provide field-relative probability features, not realized results.
# Split the ordered joint distribution into P(1), P(2|1), P(3|1,2).
def softmax(q):
    return np.exp(q-logsumexp(q,axis=-1,keepdims=True))
def calibrated(name):
    q=z['t_'+name].astype(float);temp=report['calibration']['3t'][name]['temperature']
    return softmax(np.log(q.clip(1e-15))/temp)
base=calibrated('A_current14')
i,j,k=ORD.T
joint=np.zeros((n,6,6,6))
joint[:,i,j,k]=base
p12=joint.sum(axis=3);p1=p12.sum(axis=2)
p2=np.divide(p12,p1[:,:,None],out=np.zeros_like(p12),where=p1[:,:,None]>0)
p3=np.divide(joint,p12[:,:,:,None],out=np.zeros_like(joint),where=p12[:,:,:,None]>0)
assert np.allclose(p1.sum(axis=1),1)
assert np.allclose((p1[:,i]*p2[:,i,j]*p3[:,i,j,k]),base)
component=['A_current14','B_skill_course','C_exhibition','D_equipment','F_recent_form','G_independent_positions']
# Current race features are all deterministic transformations of pre-race predictions.
A=[]
for name in component:
    q=calibrated(name)
    first=np.stack([q[:,i==l].sum(axis=1) for l in range(6)],axis=1)
    top3=np.stack([q[:,(ORD==l).any(axis=1)].sum(axis=1) for l in range(6)],axis=1)
    A.extend([first,top3])
strength=np.stack(A,axis=2)
mean=strength[cal].mean(axis=(0,1));std=np.maximum(strength[cal].std(axis=(0,1)),.02)
strength=np.clip((strength-mean)/std,-5,5)
lane=np.arange(6);one=np.eye(6);vv=np.eye(24)[v-1]
y=ORD[truth['3t']]
def features(ix,prev,family):
    # prev contains assumed earlier finishers, not actual finishers at inference.
    nn=len(ix);st=strength[ix];blocks=[]
    ln=np.broadcast_to(one,(nn,6,6))
    if family in ('lane','full'):
        blocks.append(ln)
        for a in prev:
            aa=one[a]
            blocks.append((ln[:,:,:,None]*aa[:,None,None,:]).reshape(nn,6,36))
        if len(prev)==2:
            # Joint previous-lane geometry: gap and inside/outside of both predecessors.
            a,b=prev;lo=np.minimum(a,b);hi=np.maximum(a,b)
            blocks.append(np.stack([np.broadcast_to((a-b)[:,None]/5,(nn,6)),(lane[None,:]-lo[:,None])/5,(lane[None,:]-hi[:,None])/5,((lane[None,:]>lo[:,None])&(lane[None,:]<hi[:,None])).astype(float)],axis=2))
    if family in ('pressure','full'):
        blocks.append(st)
        # inner/outer pressure, first-place probability mass of boats inside/outside.
        inn=np.concatenate([st[:,:1],st[:,:-1]],axis=1)
        out=np.concatenate([st[:,1:],st[:,-1:]],axis=1)
        di=st-inn;do=st-out;di[:,0]=0;do[:,-1]=0
        blocks.extend([di,do])
        for a in prev:
            a_strength=st[np.arange(nn),a]
            gap=(lane[None,:]-a[:,None])/5
            blocks.extend([st-a_strength[:,None,:],st*a_strength[:,None,:],gap[:,:,None]*st,gap[:,:,None]*a_strength[:,None,:]])
    if family=='full':
        # Venue-lane interaction, shared across races in a venue.
        blocks.append((ln[:,:,:,None]*vv[ix,None,None,:]).reshape(nn,6,144))
    return np.concatenate(blocks,axis=2).astype(np.float64)
def getprior(ix,prev):
    if not prev:return p1[ix]
    if len(prev)==1:return p2[ix,prev[0]]
    return p3[ix,prev[0],prev[1]]
def fit_stage(stage,family,pen):
    ix=np.flatnonzero(cal);prev=[y[ix,a] for a in range(stage)];q=getprior(ix,prev)
    F=features(ix,prev,family)
    # Center over eligible candidates, so nuisance race-wide offsets cancel.
    valid=q>0
    center=(F*valid[:,:,None]).sum(axis=1,keepdims=True)/valid.sum(axis=1)[:,None,None]
    F=F-center
    scale=np.maximum(np.sqrt((F**2*valid[:,:,None]).sum(axis=(0,1))/valid.sum()),.10)
    X=np.clip(F/scale,-8,8);L=np.where(valid,np.log(q.clip(1e-15)),-np.inf);target=y[ix,stage];rr=np.arange(len(ix))
    def loss(w):
        logits=L+X@w;norm=logsumexp(logits,axis=1);p=np.exp(logits-norm[:,None]);p[rr,target]-=1
        return float(np.mean(norm-logits[rr,target])+pen*np.dot(w,w)),np.einsum('nc,ncd->d',p,X,optimize=True)/len(ix)+2*pen*w
    res=minimize(loss,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x,scale
def infer(ix,prev,family,params):
    q=getprior(ix,prev)
    if params is None:return q
    w,scale=params;F=features(ix,prev,family);valid=q>0
    F=F-(F*valid[:,:,None]).sum(axis=1,keepdims=True)/valid.sum(axis=1)[:,None,None]
    X=np.clip(F/scale,-8,8);return softmax(np.where(valid,np.log(q.clip(1e-15))+X@w,-np.inf))
def build(family,pen,stages):
    # Model fit observes prior positions ONLY on training races. At inference
    # all 6 x 5 possible predecessor contexts are enumerated and marginalized.
    par=[fit_stage(s,family,pen) if s in stages else None for s in range(3)]
    q=np.empty_like(base)
    for start in range(0,n,1024):
        ix=np.arange(start,min(n,start+1024));nn=len(ix)
        r1=infer(ix,[],family,par[0]);r2=np.zeros((nn,6,6));r3=np.zeros((nn,6,6,6))
        for a in range(6):
            p=[np.full(nn,a)]
            r2[:,a,:]=infer(ix,p,family,par[1])
            for b in range(6):
                if a==b:continue
                r3[:,a,b,:]=infer(ix,p+[np.full(nn,b)],family,par[2])
        q[ix]=r1[:,i]*r2[:,i,j]*r3[:,i,j,k]
    assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
    return q,[None if x is None else dict(weights=x[0].tolist(),scale=x[1].tolist()) for x in par]
def trio(q):
    return np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1)
def stats(q,mask,m):
    t=truth[m];pay=settled[m];ix=np.flatnonzero(mask);a=q[ix];y=t[ix];h=a.argmax(axis=1)==y;total=int(pay[ix][h].sum())
    return dict(n=len(ix),hits=int(h.sum()),hit_pct=round(100*float(h.mean()),3),roi=round(total/len(ix),3),stake=100*len(ix),paid=total,profit=total-100*len(ix),logloss=round(float(-np.log(a[np.arange(len(ix)),y].clip(1e-15)).mean()),6))
periods={'selection_sep':dev,'evaluation_oct_dec':hold,'all_jul_dec':np.ones(n,bool)}
candidates={'A_current14':base};parameters={}
for family in ('lane','pressure','full'):
    for pen in (.01,.05):
        name=f'{family}_{pen}_all';q,par=build(family,pen,(0,1,2));candidates[name]=q;parameters[name]=par
# Ablation: preserve first-place distribution, correct conditional second and third only.
for family in ('lane','pressure','full'):
    name=f'{family}_0.05_conditional';q,par=build(family,.05,(1,2));candidates[name]=q;parameters[name]=par
# Report observed first-place bias, first-stage/conditional-stage proper loss,
# and lane interaction diagnostics. No payout in fit or choice.
def stages(q,mask):
    ix=np.flatnonzero(mask);a=q[ix];y0=y[ix];nn=len(ix)
    jnt=np.zeros((nn,6,6,6));jnt[:,i,j,k]=a
    p12=jnt.sum(axis=3);p1=p12.sum(axis=2);rr=np.arange(nn)
    f=p1[rr,y0[:,0]]
    s=p12[rr,y0[:,0],y0[:,1]]/f
    t=jnt[rr,y0[:,0],y0[:,1],y0[:,2]]/p12[rr,y0[:,0],y0[:,1]]
    return dict(first_loss=round(float(-np.log(f).mean()),6),second_conditional_loss=round(float(-np.log(s).mean()),6),third_conditional_loss=round(float(-np.log(t).mean()),6),first_hit_pct=round(100*float((p1.argmax(axis=1)==y0[:,0]).mean()),3),first_lane1_pred_pct=round(100*float((p1.argmax(axis=1)==0).mean()),3),first_lane1_actual_pct=round(100*float((y0[:,0]==0).mean()),3),first_lane1_mean_prob_pct=round(100*float(p1[:,0].mean()),3))
results={}
for name,q in candidates.items():
    f=trio(q)
    results[name]={'3t':{p:stats(q,a,'3t') for p,a in periods.items()},'3f':{p:stats(f,a,'3f') for p,a in periods.items()},'stages':{p:stages(q,a) for p,a in periods.items()}}
sel={m:min(results,key=lambda k:results[k][m]['selection_sep']['logloss']) for m in ('3t','3f')}
details={}
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
for m in ('3t','3f'):
    q=candidates[sel[m]];b=base
    if m=='3f':q=trio(q);b=trio(b)
    t=truth[m];pay=settled[m]
    delta=-np.log(q[idx,t].clip(1e-15))+np.log(b[idx,t].clip(1e-15))
    money=pay*((q.argmax(axis=1)==t).astype(int)-(b.argmax(axis=1)==t).astype(int))
    rows=np.array([[delta[d==day].sum(),money[d==day].sum(),(d==day).sum()] for day in days]);boot=rows[draw].sum(axis=1)
    details[m]=dict(selected=sel[m],paired_ci95={'logloss_delta':np.round(np.quantile(boot[:,0]/boot[:,2],[.025,.975]),6).tolist(),'roi_delta_pp':np.round(np.quantile(boot[:,1]/boot[:,2],[.025,.975]),3).tolist()},monthly={mo:{'selected':stats(q,np.char.startswith(d,mo),m),'baseline':stats(b,np.char.startswith(d,mo),m)} for mo in ('2026-09','2026-10','2026-11','2026-12')},venues={str(vv):{'selected':stats(q,hold&(v==vv),m),'baseline':stats(b,hold&(v==vv),m)} for vv in range(1,25) if (hold&(v==vv)).any()})
a=results[sel['3t']]['3t']['evaluation_oct_dec'];b=results[sel['3f']]['3f']['evaluation_oct_dec']
out=dict(n=n,fit_n=int(cal.sum()),selection_n=int(dev.sum()),evaluation_n=int(hold.sum()),models=results,selected=sel,details=details,combined=dict(stake=a['stake']+b['stake'],paid=a['paid']+b['paid'],profit=a['profit']+b['profit'],roi=round((a['paid']+b['paid'])/(2*hold.sum()),3)),limitations=['no odds or payout training features, no actual predecessor positions at inference','conditional finish stages are not physical race simulation or winning-technique labels','all components frozen, residual fit July-Aug, choose Sep by logloss, Oct-Dec6 evaluation','same historical cohort repeatedly explored, no prospective evidence','no production change'])
Path('conditional-order-audit.json').write_text(json.dumps({**out,'parameters':parameters,'strength_mean':mean.tolist(),'strength_std':std.tolist(),'components':component},ensure_ascii=False,indent=2))
np.savez_compressed('conditional-order-probabilities.npz',keys=z['keys'],truth3t=truth['3t'],truth3f=truth['3f'],q3t=candidates[sel['3t']].astype(np.float32),q3f=trio(candidates[sel['3f']]).astype(np.float32))
print(json.dumps({**out,'details':{m:{k:v for k,v in a.items() if k!='venues'} for m,a in details.items()}},ensure_ascii=False))
