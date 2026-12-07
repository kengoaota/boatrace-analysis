"""Read-only chronological audit of native ordered forecasts. No live decisions."""
import itertools,json,sqlite3,sys,unicodedata,re
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

START='2026-01-01'; TRAIN_END='2026-06-30'; END='2026-12-06'
ORD=np.array(list(itertools.permutations(range(6),3)))
TRIOS=list(itertools.combinations(range(6),3))
GROUP=np.array([TRIOS.index(tuple(sorted(x))) for x in ORD])
def data(db):
    rows=defaultdict(dict); bad=set()
    for d,v,r,l,g,n,local,m,b in db.execute("""SELECT DISTINCT day,venue,race,lane,grade,national,local,motor_rate,boat_rate FROM entries WHERE day BETWEEN ? AND ? ORDER BY day,venue,race,lane""",(START,END)):
        k=(d,v,r); row=(g,n,local,m,b)
        if l not in range(1,7) or any(x is None or not np.isfinite(x) for x in row[1:]):
            bad.add(k);continue
        if l in rows[k] and rows[k][l]!=row:bad.add(k)
        rows[k][l]=row
    wins=defaultdict(set)
    for d,v,r,market,c,y in db.execute("""SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN ? AND ? AND market IN ('３連単','3連単')""",(START,END)):
        a=re.findall('[1-6]',unicodedata.normalize('NFKC',c))
        if len(a)==3 and len(set(a))==3 and y and y>0:wins[d,v,r].add((tuple(int(i)-1 for i in a),y))
    keys=[];xs=[];ys=[];pay=[]
    for k in sorted(rows):
        if k in bad or set(rows[k])!=set(range(1,7)) or len(wins[k])!=1:continue
        order,y=next(iter(wins[k])); feats=[]
        for l in range(1,7):
            g,n,local,m,b=rows[k][l]
            lane=np.eye(6)[l-1]; grade=[g==a for a in ('A1','A2','B1')]
            rate=[(n-5)/2,((local or n)-n)/2,(m-35)/20 if m else 0,(b-35)/20 if b else 0]
            venue=np.eye(24)[k[1]-1]
            feats.append(np.r_[lane,grade,rate,np.outer(venue,lane).ravel(),(l-3.5)*rate[0],(l-3.5)*rate[2]])
        keys.append(k);xs.append(feats);ys.append(order);pay.append(y)
    return keys,np.asarray(xs,dtype=float),np.asarray(ys),np.asarray(pay),dict(entry_races=len(rows),conflicting_or_invalid_entry_races=len(bad),result_races=len(wins))
def fit(x,y,stage):
    n=len(x);idx=np.arange(n);allowed=np.ones((n,6),bool)
    for j in range(stage):allowed[idx,y[:,j]]=False
    def loss(w):
        z=x@w; z=np.where(allowed,z,-np.inf); norm=logsumexp(z,axis=1)
        p=np.exp(z-norm[:,None]);p[idx,y[:,stage]]-=1
        return float(np.mean(norm-z[idx,y[:,stage]])+.005*np.dot(w,w)),np.einsum('nl,nld->d',p,x)/n+.01*w
    res=minimize(loss,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-9})
    if not res.success:raise RuntimeError(str(res.message))
    return res.x
def forecast(x,w):
    z=np.exp(np.clip(np.stack([x@a for a in w],axis=1),-30,30))
    i,j,k=ORD.T
    q=z[:,0,i]/z[:,0].sum(axis=1)[:,None]
    q*=z[:,1,j]/(z[:,1].sum(axis=1)[:,None]-z[:,1,i])
    q*=z[:,2,k]/(z[:,2].sum(axis=1)[:,None]-z[:,2,i]-z[:,2,j])
    if not np.allclose(q.sum(axis=1),1):raise ValueError('probability normalization')
    trio=np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1)
    best=trio.argmax(axis=1)
    return ORD[q.argmax(axis=1)],ORD[np.where(GROUP[None,:]==best[:,None],q,-1).argmax(axis=1)]
def metrics(pred,y,pay):
    if not len(y):return None
    hit=(pred==y).all(axis=1); overlap=(pred[:,:,None]==y[:,None,:]).any(axis=2).sum(axis=1)
    return dict(n=len(y),exact=int(hit.sum()),exact_pct=round(100*hit.mean(),3),two_plus_pct=round(100*(overlap>=2).mean(),3),trio_pct=round(100*(overlap==3).mean(),3),first_pct=round(100*(pred[:,0]==y[:,0]).mean(),3),bias_123_pct=round(100*(pred==[0,1,2]).all(axis=1).mean(),3),virtual_stake=100*len(y),virtual_paid=int(pay[hit].sum()),roi_pct=round(float(pay[hit].sum()/len(y)),3))
def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,coverage=data(db)
    dates=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
    train=dates<=TRAIN_END; test=dates>TRAIN_END
    if train.sum()<5000 or test.sum()<5000:raise ValueError('insufficient chronological coverage')
    # All transformations are fixed; model fit uses Jan-Jun only. No odds or final outcomes as features.
    w=[fit(x[train],y[train],i) for i in range(3)]
    direct,trio=forecast(x[test],w)
    d=dates[test];v=venues[test];a=y[test];b=pay[test]
    methods={'fixed_123':np.tile([0,1,2],(len(a),1)),'native_joint_order':direct,'separate_trio_then_order':trio}
    groups={'jul_sep':d<'2026-10-01','oct_dec':d>='2026-10-01','all_holdout':np.ones(len(a),bool)}
    report=dict(research_only=True,source_release='unified-db-47743891460-1',train_period=[START,TRAIN_END],holdout_period=['2026-07-01',END],training_races=int(train.sum()),coverage=coverage,eligible_total=len(keys),metrics={g:{m:metrics(p[mask],a[mask],b[mask]) for m,p in methods.items()} for g,mask in groups.items()},monthly={month:{m:metrics(p[d.astype('U7')==month],a[d.astype('U7')==month],b[d.astype('U7')==month]) for m,p in methods.items()} for month in sorted(set(d.astype('U7')))},venue_final={str(i):{m:metrics(p[(v==i)&groups['oct_dec']],a[(v==i)&groups['oct_dec']],b[(v==i)&groups['oct_dec']]) for m,p in methods.items()} for i in range(1,25)},limitations=['single-winner races with complete consistent entry features only','fixed historical split; not a verified replay of the five legacy methods','no live model promotion or purchase'])
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
