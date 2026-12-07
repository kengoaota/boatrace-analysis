"""Odds-free probability stacking, evaluated chronologically; market reference isolated."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD,TRIOS,GROUP
dbpath,probpath,reportpath,marketpath=sys.argv[1:]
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

# No odds, market probabilities, or payout labels are passed to the optimizer.
# All component models were trained January-June; mixture fits July-August.
def softmax(a):
    return np.exp(a-logsumexp(a,axis=-1,keepdims=True))
def metrics(q,t,pay,mask):
    ii=np.where(mask)[0];p=q[ii];y=t[ii];nn=len(ii)
    if not nn:return None
    top=p.argmax(axis=1);h=top==y;paid=int(pay[ii][h].sum())
    prob=p[np.arange(nn),y];confidence=p.max(axis=1)
    ece=0.
    for lo,hi in zip([0,.05,.1,.15,.2,.3,.4,.5,.7],[.05,.1,.15,.2,.3,.4,.5,.7,1.00001]):
        a=(confidence>=lo)&(confidence<hi)
        if a.any():ece+=a.sum()*abs(confidence[a].mean()-h[a].mean())
    return dict(n=nn,hits=int(h.sum()),hit_pct=round(100*float(h.mean()),3),roi=round(paid/nn,3),stake=100*nn,paid=paid,profit=paid-100*nn,logloss=round(float(-np.log(prob.clip(1e-15)).mean()),6),brier=round(float((np.sum(p*p,axis=1)-2*prob+1).mean()),6),ece_pct=round(100*ece/nn,3))
def feature_matrix(Q):
    # Only frozen component probability shapes, race venue and race number.
    top=Q.max(axis=2);second=np.partition(Q,-2,axis=2)[:,:,-2]
    ent=-np.sum(Q*np.log(Q.clip(1e-15)),axis=2)/np.log(Q.shape[2])
    return np.column_stack([top,top-second,ent,top.std(axis=1),ent.std(axis=1)])
def standardize(F):
    return np.clip((F-F[cal].mean(axis=0))/np.maximum(F[cal].std(axis=0),1e-6),-5,5)
def fit_gate(F,Q,t,penalty):
    # Mixture of experts using proper scoring rule, strongly regularized.
    # Fit only on July-August, then weights are immutable for Sep-Dec.
    A=F[cal];P=Q[cal];y=t[cal];M=Q.shape[1]
    correct=P[np.arange(len(y)),:,y]
    def loss(w):
        B=w.reshape(F.shape[1],M);g=softmax(A@B)
        mix=np.maximum(np.sum(g*correct,axis=1),1e-15)
        grad=A.T@(g*(1-correct/mix[:,None]))/len(y)+2*penalty*B
        return float(-np.log(mix).mean()+penalty*np.sum(B*B)),grad.ravel()
    res=minimize(loss,np.zeros(F.shape[1]*M),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-10})
    if not res.success:raise RuntimeError(str(res.message))
    B=res.x.reshape(F.shape[1],M);g=softmax(F@B)
    return np.einsum('nm,nmc->nc',g,Q,optimize=True),B,g
periods={'selection_sep':dev,'evaluation_oct_dec':hold,'all_jul_dec':np.ones(n,bool)}
models={};selected={};probabilities={};parameters={}
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
def paired_ci(q,base,t,pay):
    a=-np.log(q[idx,t].clip(1e-15))+np.log(base[idx,t].clip(1e-15))
    b=pay*((q.argmax(axis=1)==t).astype(int)-(base.argmax(axis=1)==t).astype(int))
    rows=np.array([[a[d==day].sum(),b[d==day].sum(),(d==day).sum()] for day in days]);s=rows[draw].sum(axis=1)
    return dict(logloss_delta=np.round(np.quantile(s[:,0]/s[:,2],[.025,.975]),6).tolist(),roi_delta_pp=np.round(np.quantile(s[:,1]/s[:,2],[.025,.975]),3).tolist())
for m,prefix in [('3t','t_'),('3f','f_')]:
    names=sorted(k[len(prefix):] for k in z.files if k.startswith(prefix))
    raw=[z[prefix+k].astype(float) for k in names]
    Q=np.stack([softmax(np.log(q.clip(1e-15))/report['calibration'][m][k]['temperature']) for k,q in zip(names,raw)],axis=1)
    t=truth[m];pay=settled[m];base=Q[:,names.index('A_current14')]
    assert np.allclose(Q.sum(axis=2),1)
    features=feature_matrix(Q);venue=np.eye(24)[v-1];race=np.array([k[2] for k in keys])[:,None]/12
    groups={'global':np.ones((n,1)),'venue':np.column_stack([np.ones(n),venue]),'shape':np.column_stack([np.ones(n),standardize(features)]),'venue_shape':np.column_stack([np.ones(n),venue,race,standardize(features)])}
    cand={'A_current14':base,'equal_calibrated':Q.mean(axis=1)}
    if m=='3f':cand['I_direct_trio']=Q[:,names.index('I_direct_trio')]
    params={}
    for tag,F in groups.items():
        for pen in (.001,.01,.05):
            k=f'{tag}_{pen}'
            q,B,g=fit_gate(F,Q,t,pen)
            cand[k]=q
            params[k]=dict(coefficients=B.tolist(),feature_group=tag,penalty=pen,mean_weights={nm:round(float(g[hold,j].mean()),5) for j,nm in enumerate(names)},component_names=names)
    results={k:{p:metrics(q,t,pay,mask) for p,mask in periods.items()} for k,q in cand.items()}
    best=min(cand,key=lambda k:results[k]['selection_sep']['logloss'])
    q=cand[best];selected[m]=best
    models[m]=dict(methods=results,selected=best,weights=params.get(best,{}).get('mean_weights'),paired_ci95=paired_ci(q,base,t,pay),monthly={k:metrics(q,t,pay,np.char.startswith(d,k)) for k in ('2026-09','2026-10','2026-11','2026-12')},baseline_monthly={k:metrics(base,t,pay,np.char.startswith(d,k)) for k in ('2026-09','2026-10','2026-11','2026-12')},venues={str(j):dict(selected=metrics(q,t,pay,hold&(v==j)),base=metrics(base,t,pay,hold&(v==j))) for j in range(1,25)},top_changed_pct=round(100*float((q[hold].argmax(axis=1)!=base[hold].argmax(axis=1)).mean()),3))
    probabilities[m]=q.astype(np.float32)
    parameters[m]=dict(selected=best,parameters=params,feature_mean=features[cal].mean(axis=0).tolist(),feature_std=features[cal].std(axis=0).tolist())
# Market odds reference is read only AFTER all model selection and calculations.
# This old comparison used different matched cohorts; do not claim paired comparison with new stack.
market=json.loads(Path(marketpath).read_text())
reference={m:{k:{'n':a['n'],'market':a.get('market'),'A_current14':a.get('models',{}).get('A_current14')} for k,a in b.items()} for m,b in market['matched_exact'].items()}
a=models['3t']['methods'][selected['3t']]['evaluation_oct_dec'];b=models['3f']['methods'][selected['3f']]['evaluation_oct_dec'];combined=dict(n=int(hold.sum()),stake=a['stake']+b['stake'],paid=a['paid']+b['paid'],profit=a['profit']+b['profit'],roi=round(100*(a['paid']+b['paid'])/(a['stake']+b['stake']),3))
out=dict(n=n,fit_n=int(cal.sum()),selection_n=int(dev.sum()),evaluation_n=int(hold.sum()),models=models,combined=combined,market_reference_separate=reference,limitations=['no market odds or payouts used as model inputs or training objective','same previously explored cohort; no prospective evidence','component calibration and stacking fit July-August, September selection by logloss, October-Dec6 evaluation','market comparison is prior baseline on separately matched subset, not comparison with new stack','historical exhibition availability at prediction time unproven','research only, no production change'])
Path('odds-free-stack-audit.json').write_text(json.dumps({**out,'parameters':parameters},ensure_ascii=False,indent=2))
np.savez_compressed('odds-free-stack-probabilities.npz',keys=z['keys'],truth3t=truth['3t'],truth3f=truth['3f'],**probabilities)
print(json.dumps({**out,'models':{m:{k:v for k,v in a.items() if k!='venues'} for m,a in models.items()}},ensure_ascii=False))
