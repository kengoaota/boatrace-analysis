"""Chronological research: field-relative strength and prior-day racer form."""
import json,sqlite3,sys
from collections import defaultdict,deque
from datetime import date
import numpy as np
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities

def histories(db,keys):
    ids=defaultdict(dict); conflicts=set()
    for d,v,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries ORDER BY day,venue,race,lane"):
        k=(d,v,r)
        if l in ids[k] and ids[k][l]!=reg:conflicts.add(k)
        ids[k][l]=reg
    results=defaultdict(dict); bad=set()
    for d,v,r,l,reg,f,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,start FROM finishes ORDER BY day,venue,race,lane"):
        try:
            f=int(f)
            if f not in range(1,7) or not reg:continue
            st=float(st) if st is not None and 0<=float(st)<=.5 else None
        except (TypeError,ValueError):continue
        k=(d,v,r); a=(reg,f,st)
        if l in results[k] and results[k][l]!=a:bad.add(k)
        results[k][l]=a
    by_day=defaultdict(list)
    for k,row in results.items():
        if k not in bad and len(row)==6 and len({z[1] for z in row.values()})==6:
            by_day[k[0]].append((k,row))
    requests=defaultdict(list)
    for i,k in enumerate(keys):requests[k[0]].append((i,k))
    recent=defaultdict(deque); local=defaultdict(deque); pairs=defaultdict(deque)
    out=np.zeros((len(keys),6,16)); matched=np.zeros(len(keys),bool)
    def trim(q,t):
        while q and q[0][0]<t-90:q.popleft()
        return q
    def form(q,t,days):
        a=[z for z in trim(q,t) if z[0]>=t-days]
        n=len(a); valid=[z[3] for z in a if z[3] is not None]
        return [(sum(3.5-z[1] for z in a))/(n+12),
                (sum((z[1]<=3)-.5 for z in a))/(n+12),
                (sum((z[1]==1)-1/6 for z in a))/(n+12),
                sum(.17-s for s in valid)/(len(valid)+12)*10,
                np.log1p(n)/5]
    for d in sorted(set(by_day)|set(requests)):
        t=date.fromisoformat(d).toordinal()
        # Never insert results from the same day until ALL forecasts for that day exist.
        for i,k in requests[d]:
            row=ids.get(k,{})
            if k in conflicts or set(row)!=set(range(1,7)) or None in row.values() or len(set(row.values()))!=6:continue
            matched[i]=True
            for l,reg in sorted(row.items()):
                f30=form(recent[reg],t,30); f90=form(recent[reg],t,90)
                lv=form(local[reg,k[1]],t,90)
                wins=0.; count=0
                for opp in row.values():
                    if opp==reg:continue
                    a=trim(pairs[tuple(sorted((reg,opp)))],t)
                    wins+=sum((z[1]==reg)-.5 for z in a);count+=len(a)
                out[i,l-1]=f30+f90+lv+[wins/(count+15)]
        for k,row in by_day[d]:
            for lane,(reg,f,st) in row.items():
                a=(t,f,lane,st)
                recent[reg].append(a);local[reg,k[1]].append(a)
            ordered=sorted(row.values(),key=lambda z:z[1])
            for j,a in enumerate(ordered):
                for b in ordered[j+1:]:pairs[tuple(sorted((a[0],b[0])))].append((t,a[0]))
    return out,matched
def relative(x):
    # Base data indices: six lane, three grade, four racecard strength features.
    a=x[:,:,9:13]
    mean=a.mean(axis=1,keepdims=True); std=a.std(axis=1,keepdims=True)
    rel=a-mean
    inner=np.concatenate([a[:,:1],a[:,:-1]],axis=1)
    outer=np.concatenate([a[:,1:],a[:,-1:]],axis=1)
    gap_in=a-inner;gap_out=a-outer
    gap_in[:,0]=0;gap_out[:,-1]=0
    top=a.max(axis=1,keepdims=True)
    return np.concatenate([rel,rel/(std+.1),a-top,gap_in,gap_out,np.repeat(std,6,axis=1)],axis=2)
def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,coverage=data(db)
        hist,matched=histories(db,keys)
    d=np.array([k[0] for k in keys])[matched];v=np.array([k[1] for k in keys])[matched]
    x=x[matched];hist=hist[matched];y=y[matched];pay=pay[matched]
    r=relative(x); hr=hist-hist.mean(axis=1,keepdims=True)
    train=d<=TRAIN_END;test=~train
    if min(train.sum(),test.sum())<5000:raise ValueError('insufficient matched history')
    groups={'jul_sep':(d[test]<'2026-10-01'),'oct_dec':(d[test]>='2026-10-01'),'all':np.ones(test.sum(),bool)}
    yy=y[test]; pp=pay[test]; month=d[test].astype('U7'); result={}
    for name,extra in [('baseline',None),('relative_field',r),('prior_day_form',np.concatenate([hist,hr],axis=2)),('combined',np.concatenate([r,hist,hr],axis=2))]:
        z=x if extra is None else np.concatenate([x,extra],axis=2)
        w=[fit(z[train],y[train],stage) for stage in range(3)]
        q=probabilities(z[test],w)
        pred=ORD[q.argmax(axis=1)]
        truth=(ORD[None,:,:]==yy[:,None,:]).all(axis=2).argmax(axis=1)
        def score(mask):
            a=metrics(pred[mask],yy[mask],pp[mask])
            if a:a['log_loss']=round(float(-np.log(np.maximum(q[np.arange(len(q)),truth][mask],1e-15)).mean()),5)
            return a
        result[name]={'periods':{k:score(m) for k,m in groups.items()},'monthly':{m:score(month==m) for m in sorted(set(month))},'venues_oct_dec':{str(i):score(groups['oct_dec']&(v[test]==i)) for i in range(1,25)}}
    print(json.dumps(dict(research_only=True,matched_races=int(matched.sum()),training_races=int(train.sum()),holdout_races=int(test.sum()),models=result,limitations=['prior-day archived finishes only; no same-day results or odds features','all methods same cohort; previously viewed aggregate holdout; not a new prospective test','no production changes']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
