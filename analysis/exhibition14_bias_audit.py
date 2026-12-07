"""Frozen production probability calibration: fit Jul-Aug, choose Sep, compare Oct-Nov, Dec diagnostic."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from datetime import date
from collections import defaultdict,deque
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from annual_order_audit import data,ORD
sys.path.insert(0,str(Path(sys.argv[3]).resolve()))
from model.exhibition14_features import shape_and_raw,past_row,extra
dbpath,expath,code,state=sys.argv[1:]
w=json.loads((Path(state)/'weights.json').read_text())
assert w['training_n']==27459 and w['training_end']=='2026-06-30'
W=np.asarray(w['weights'])
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    keys,x,y,p3t,_=data(db)
    payouts=defaultdict(set)
    for d,v,r,c,p in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN ('3連複','３連複') AND yen>0"):
        a=tuple(sorted(int(i)-1 for i in re.findall('[1-6]',unicodedata.normalize('NFKC',c))))
        if len(a)==len(set(a))==3:payouts[d,v,r].add((a,p))
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    rows=defaultdict(dict)
    for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition ORDER BY day,venue,race,lane'):
        rows[d,v,r][l]=(reg,t)
ix=[i for i,k in enumerate(keys) if k[0]>='2026-07-01' and set(rows[k])==set(range(1,7)) and len(payouts[k])==1 and next(iter(payouts[k]))[0]==tuple(sorted(y[i]))]
keys=[keys[i] for i in ix];x=x[ix];y=y[ix];p3t=p3t[ix];p3f=np.array([next(iter(payouts[k]))[1] for k in keys])
dd=np.array([k[0] for k in keys]);vv=np.array([k[1] for k in keys])
times=np.array([[rows[k][l][1] for l in range(1,7)] for k in keys]);shape,raw=shape_and_raw(times)
past=np.zeros((len(keys),6,5));requests=defaultdict(list);byday=defaultdict(list)
for i,k in enumerate(keys):requests[k[0]].append(i)
for k,b in rows.items():
    if set(b)==set(range(1,7)):byday[k[0]].append((k,b))
rider=defaultdict(deque);local=defaultdict(deque)
def sums(q,day):
    while q and q[0][0]<day-14:q.popleft()
    return sum(z[1] for z in q),len(q)
for d in sorted(set(requests)|set(byday)):
    day=date.fromisoformat(d).toordinal()
    for i in requests[d]:
        k=keys[i]
        for l in range(1,7):
            reg=rows[k][l][0];a,n=sums(rider[reg],day);b,m=sums(local[reg,k[1]],day)
            past[i,l-1]=past_row(raw[i,l-1],a,n,b,m)
    for k,b in byday[d]:
        tm=sum(z[1] for z in b.values())/6
        for l,(reg,t) in b.items():
            z=(day,(tm-t)/.1);rider[reg].append(z);local[reg,k[1]].append(z)
x=np.concatenate([x,extra(times,past)],axis=2);assert x.shape[2]==173
base=np.stack([x@a for a in W],axis=1)
fitmask=dd<'2026-09-01';dev=(dd>='2026-09-01')&(dd<'2026-10-01');hold=(dd>='2026-10-01')&(dd<'2026-12-01');dec=dd>='2026-12-01'
assert min(fitmask.sum(),dev.sum(),hold.sum())>3000
lane=np.broadcast_to(np.eye(6),(len(keys),6,6))
outer=lane[:,:,4:]
venue_lane=x[:,:,13:157]
# E: timing shape/rider history x lane, plus race-relative strength x time; residual only.
inter=np.concatenate([(lane[:,:,:,None]*np.concatenate([shape,past],axis=2)[:,:,None,:]).reshape(len(keys),6,-1),shape[:,:,0:1]*x[:,:,9:13]],axis=2)
def correction(features,stages,penalty):
    zz=base.copy();coefs={}
    a=features[fitmask];yy=y[fitmask];N=len(a);ii=np.arange(N)
    for j in stages:
        off=base[fitmask,j,:];allowed=np.ones((N,6),bool)
        for k in range(j):allowed[ii,yy[:,k]]=False
        def loss(beta):
            z=np.where(allowed,off+a@beta,-np.inf);norm=logsumexp(z,axis=1);prob=np.exp(z-norm[:,None]);prob[ii,yy[:,j]]-=1
            return float(np.mean(norm-z[ii,yy[:,j]])+penalty*np.dot(beta,beta)),np.einsum('nl,nld->d',prob,a)/N+2*penalty*beta
        res=minimize(loss,np.zeros(a.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
        if not res.success:raise RuntimeError(str(res.message))
        zz[:,j,:]+=features@res.x;coefs[str(j+1)]=res.x.tolist()
    return zz,coefs
def probabilities(z):
    z=np.exp(np.clip(z,-30,30));i,j,k=ORD.T
    q=z[:,0,i]/z[:,0].sum(axis=1)[:,None]
    q*=z[:,1,j]/(z[:,1].sum(axis=1)[:,None]-z[:,1,i])
    q*=z[:,2,k]/(z[:,2].sum(axis=1)[:,None]-z[:,2,i]-z[:,2,j])
    assert np.allclose(q.sum(axis=1),1)
    return q
models={'A_current':(base,{})}
models['B_first_lane']=correction(lane,(0,),.005)
models['C_outer_top3']=correction(outer,(0,1,2),.005)
models['D_venue_lane']=correction(np.concatenate([lane,venue_lane],axis=2),(0,1,2),.01)
models['E_exhibition_lane']=correction(inter,(0,1,2),.01)
truth=(ORD[None,:,:]==y[:,None,:]).all(axis=2).argmax(axis=1)
periods={'fit_jul_aug':fitmask,'selection_sep':dev,'evaluation_oct_nov':hold,'diagnostic_dec1_6':dec}
def evaluate(q,m):
    n=int(m.sum())
    if not n:return None
    pred=ORD[q[m].argmax(axis=1)];a=y[m];t=(pred==a).all(axis=1);overlap=(pred[:,:,None]==a[:,None,:]).any(axis=2).sum(axis=1);f=overlap==3
    tt=int(p3t[m][t].sum());ff=int(p3f[m][f].sum())
    return dict(n=n,first_pct=round(100*float((pred[:,0]==a[:,0]).mean()),2),two_plus_pct=round(100*float((overlap>=2).mean()),2),hits3t=int(t.sum()),hits3f=int(f.sum()),roi3t=round(tt/n,2),roi3f=round(ff/n,2),roi=round((tt+ff)/(2*n),2),stake=200*n,paid=tt+ff,profit=tt+ff-200*n,logloss=round(float(-np.log(q[m,truth[m]].clip(1e-15)).mean()),7),first_lane1_pct=round(100*float((pred[:,0]==0).mean()),2))
qs={k:probabilities(z) for k,(z,c) in models.items()}
report={k:{'periods':{n:evaluate(q,m) for n,m in periods.items()},'dec_daily':{d:evaluate(q,dd==d) for d in sorted(set(dd[dec]))},'monthly':{d:evaluate(q,np.char.startswith(dd,d)) for d in sorted(set(d[:7] for d in dd))}} for k,q in qs.items()}
selected=min(report,key=lambda k:report[k]['periods']['selection_sep']['logloss'])
# Paired daily bootstrap on evaluation period, selection already frozen.
def paid(q):
    p=ORD[q.argmax(axis=1)];t=(p==y).all(axis=1);f=(np.sort(p,axis=1)==np.sort(y,axis=1)).all(axis=1)
    return p3t*t+p3f*f
baseline=paid(qs['A_current']);days=sorted(set(dd[hold]));rng=np.random.default_rng(20261207);draw=rng.integers(0,len(days),(2000,len(days)))
for k,q in qs.items():
    delta=paid(q)-baseline
    a=np.array([[delta[dd==d].sum(),(dd==d).sum()] for d in days]);b=a[draw].sum(axis=1)
    report[k]['paired_roi_delta_ci95']=np.round(np.quantile(b[:,0]/(2*b[:,1]),[.025,.975]),2).tolist()
out=dict(selected_by_sep_logloss=selected,models=report,selected_by_venue={str(v):{k:evaluate(qs[k],hold&(vv==v)) for k in set(['A_current',selected])} for v in sorted(set(vv[hold]))},limitations=['hypotheses motivated by previously explored December outcomes; Oct-Nov also previously explored, not prospective validation','archive single winning payouts only; refund treatment and coverage differ from live replay','no odds features, no same-day/future rider history, frozen Jan-Jun weights; residual fit Jul-Aug only','no forced equal lane frequency, no production changes'])
Path('exhibition14-bias-audit.json').write_text(json.dumps({**out,'coefficients':{k:c for k,(z,c) in models.items()}},ensure_ascii=False,indent=2))
print(json.dumps({**out,'selected_by_venue':{v:{k:{'n':a['n'],'roi':a['roi']} for k,a in r.items()} for v,r in out['selected_by_venue'].items()}},ensure_ascii=False))
