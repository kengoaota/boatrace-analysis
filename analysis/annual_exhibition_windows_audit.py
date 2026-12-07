"""Historical exhibition time: race-relative, venue/lane, motor and prior-day rider effects."""
import json,sqlite3,sys
from collections import defaultdict,deque
from datetime import date
import numpy as np
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities
from preview_paired_pilot import centered

def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,cov=data(db)
    with sqlite3.connect('file:'+sys.argv[2]+'?mode=ro',uri=True) as db:
        rows=defaultdict(dict)
        for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition ORDER BY day,venue,race,lane'):
            rows[d,v,r][l]=(reg,t)
    ix=[i for i,k in enumerate(keys) if set(rows[k])==set(range(1,7))]
    keys=[keys[i] for i in ix];x=x[ix];y=y[ix];pay=pay[ix]
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys])
    tr=d<=TRAIN_END; test=~tr
    if min(tr.sum(),test.sum())<5000:raise ValueError('insufficient paired data')
    times=np.array([[rows[k][l][1] for l in range(1,7)] for k in keys])
    t=-centered(times,.04)
    raw=(times.mean(axis=1,keepdims=True)-times)/.1
    rank=((times[:,:,None]>times[:,None,:]).sum(axis=2)+.5*((times[:,:,None]==times[:,None,:]).sum(axis=2)-1))/5
    rank=.5-rank
    # Rider history uses exhibitions only from strictly earlier dates, even for later races on same day.
    # Race-centered time avoids confounding the absolute course/time measurement across venues.
    requests=defaultdict(list)
    for i,k in enumerate(keys):requests[k[0]].append(i)
    byday=defaultdict(list)
    for k,b in rows.items():
        if set(b)==set(range(1,7)):byday[k[0]].append((k,b))
    windows=(7,14,30,60,90)
    rider=defaultdict(deque);local=defaultdict(deque)
    past={n:np.zeros((len(keys),6,5)) for n in windows}
    def means(q,day):
        while q and q[0][0]<day-90:q.popleft()
        a=list(q)
        out={}
        for n in windows:
            z=[v[1] for v in a if v[0]>=day-n]
            out[n]=(sum(z)/(len(z)+12),len(z))
        return out
    for day in sorted(set(byday)|set(requests)):
        ordinal=date.fromisoformat(day).toordinal()
        for i in requests[day]:
            k=keys[i]
            for l in range(1,7):
                reg=rows[k][l][0]
                aa=means(rider[reg],ordinal);bb=means(local[reg,k[1]],ordinal)
                for win in windows:
                    a,n=aa[win];b,m=bb[win]
                    past[win][i,l-1]=[a,b,raw[i,l-1]-a,raw[i,l-1]-b,np.log1p(n)/5]
        for k,b in byday[day]:
            tm=sum(z[1] for z in b.values())/6
            for l,(reg,val) in b.items():
                z=(ordinal,(tm-val)/.1)
                rider[reg].append(z);local[reg,k[1]].append(z)
    # Stage-specific regularized models: all coefficients estimated on Jan-Jun only.
    shape=np.stack([t,raw,rank,t*np.abs(t)],axis=2)
    def rel(a):
        return np.concatenate([a,a-a.mean(axis=1,keepdims=True)],axis=2)
    prev={n:rel(past[n]) for n in windows}
    trend=np.concatenate([past[7][:,:,:2]-past[90][:,:,:2],past[14][:,:,:2]-past[90][:,:,:2],past[30][:,:,:2]-past[90][:,:,:2]],axis=2)
    yy=y[test];pp=pay[test];dd=d[test];vv=v[test];months=dd.astype('U7')
    truth=(ORD[None,:,:]==yy[:,None,:]).all(axis=2).argmax(axis=1)
    def train(extra):
        z=x if extra is None else np.concatenate([x,extra],axis=2)
        w=[fit(z[tr],y[tr],j) for j in range(3)]
        return probabilities(z[test],w)
    models={}
    candidates=[('baseline',None),('time_linear',t[:,:,None]),('time_shape',shape)]
    candidates += [(f'rider_{n}d',np.concatenate([shape,prev[n]],axis=2)) for n in windows]
    candidates += [('rider_90d_trend',np.concatenate([shape,prev[90],rel(trend)],axis=2)),
                   ('rider_multi_window',np.concatenate([shape,prev[14],prev[30],prev[90],rel(trend)],axis=2))]
    for name,extra in candidates:
        models[name]=train(extra)
    groups={'jul_sep':dd<'2026-10-01','oct_dec':dd>='2026-10-01','all':np.ones(len(yy),bool)}
    def score(q,m):
        if not m.any():return None
        p=ORD[q[m].argmax(axis=1)]
        r=metrics(p,yy[m],pp[m])
        r['log_loss']=round(float(-np.log(q[np.arange(len(q)),truth][m].clip(1e-15)).mean()),6)
        return r
    result={}
    base=(ORD[models['rider_90d'].argmax(axis=1)]==yy).all(axis=1)*pp
    final=groups['oct_dec'];days=sorted(set(dd[final]))
    rng=np.random.default_rng(20261207);draw=rng.integers(0,len(days),(2000,len(days)))
    for name,q in models.items():
        paid=(ORD[q.argmax(axis=1)]==yy).all(axis=1)*pp
        daily=np.array([[np.sum((paid-base)[final&(dd==k)]),np.sum(paid[final&(dd==k)]),np.sum(final&(dd==k))] for k in days])
        b=daily[draw].sum(axis=1)
        result[name]={'periods':{k:score(q,m) for k,m in groups.items()},
          'monthly':{k:score(q,months==k) for k in sorted(set(months))},
          'venue_final':{str(i):score(q,final&(vv==i)) for i in range(1,25)},
          'delta_vs_rider_90d_ci95':np.round(np.quantile(b[:,0]/b[:,2],[.025,.975]),3).tolist(),
          'roi_ci95':np.round(np.quantile(b[:,1]/b[:,2],[.025,.975]),3).tolist()}
    selected=min(result,key=lambda k:result[k]['periods']['jul_sep']['log_loss'])
    # Select once on Jul-Sep; report final per-venue scores without re-selection.
    by_venue={str(i):{'rider_90d':result['rider_90d']['venue_final'][str(i)],'selected':result[selected]['venue_final'][str(i)]} for i in range(1,25)}
    out=dict(research_only=True,matched_n=len(keys),training_n=int(tr.sum()),holdout_n=int(test.sum()),
      selected_by_development_logloss=selected,models=result,selected_vs_90d_by_venue=by_venue,
      limitations=['retrospective external exhibition data; timing availability not proven','no same-day history or odds or actual race outcomes as features','7/14/30/60/90-day race-relative exhibition means shrink toward race-average; no pre-2026 history','same previously explored historical holdout, no prospective confirmation','no production changes'])
    with open(sys.argv[3],'w') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    compact={**out,'models':{k:{'periods':r['periods'],'monthly_roi':{m:s['roi_pct'] for m,s in r['monthly'].items()},'delta_vs_rider_90d_ci95':r['delta_vs_rider_90d_ci95'],'roi_ci95':r['roi_ci95']} for k,r in result.items()}}
    compact['selected_vs_90d_by_venue']={k:{m:{'n':z['n'],'roi_pct':z['roi_pct']} if z else None for m,z in a.items()} for k,a in by_venue.items()}
    print(json.dumps(compact,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
