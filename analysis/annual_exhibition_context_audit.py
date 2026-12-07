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
    rider=defaultdict(deque);local=defaultdict(deque);past=np.zeros((len(keys),6,5))
    def mean(q,day):
        while q and q[0][0]<day-90:q.popleft()
        return sum(z[1] for z in q)/(len(q)+12),len(q)
    for day in sorted(set(byday)|set(requests)):
        ordinal=date.fromisoformat(day).toordinal()
        for i in requests[day]:
            k=keys[i]
            for l in range(1,7):
                reg=rows[k][l][0]; a,n=mean(rider[reg],ordinal);b,m=mean(local[reg,k[1]],ordinal)
                past[i,l-1]=[a,b,raw[i,l-1]-a,raw[i,l-1]-b,np.log1p(n)/5]
        for k,b in byday[day]:
            tm=sum(z[1] for z in b.values())/6
            for l,(reg,val) in b.items():
                z=(ordinal,(tm-val)/.1)
                rider[reg].append(z);local[reg,k[1]].append(z)
    lane=x[:,:,:6]
    venue_lane=x[:,:,13:157]
    venue=np.eye(24)[v-1]
    venue=np.broadcast_to(venue[:,None,:],(len(x),6,24))
    # Stage-specific regularized models: all coefficients estimated on Jan-Jun only.
    shape=np.stack([t,raw,rank,t*np.abs(t)],axis=2)
    inter=np.concatenate([t[:,:,None]*lane,t[:,:,None]*venue,t[:,:,None]*x[:,:,9:13]],axis=2)
    prev=np.concatenate([past,past-past.mean(axis=1,keepdims=True)],axis=2)
    yy=y[test];pp=pay[test];dd=d[test];vv=v[test];months=dd.astype('U7')
    truth=(ORD[None,:,:]==yy[:,None,:]).all(axis=2).argmax(axis=1)
    def train(extra):
        z=x if extra is None else np.concatenate([x,extra],axis=2)
        w=[fit(z[tr],y[tr],j) for j in range(3)]
        return probabilities(z[test],w)
    models={}
    for name,extra in [('baseline',None),('time_linear',t[:,:,None]),('time_shape',shape),
                       ('time_context',np.concatenate([shape,inter],axis=2)),
                       ('time_prior_rider',np.concatenate([shape,prev],axis=2)),
                       ('time_all_context',np.concatenate([shape,inter,prev],axis=2))]:
        models[name]=train(extra)
    groups={'jul_sep':dd<'2026-10-01','oct_dec':dd>='2026-10-01','all':np.ones(len(yy),bool)}
    def score(q,m):
        if not m.any():return None
        p=ORD[q[m].argmax(axis=1)]
        r=metrics(p,yy[m],pp[m])
        r['log_loss']=round(float(-np.log(q[np.arange(len(q)),truth][m].clip(1e-15)).mean()),6)
        return r
    result={}
    base=(ORD[models['time_linear'].argmax(axis=1)]==yy).all(axis=1)*pp
    final=groups['oct_dec'];days=sorted(set(dd[final]))
    rng=np.random.default_rng(20261207);draw=rng.integers(0,len(days),(2000,len(days)))
    for name,q in models.items():
        paid=(ORD[q.argmax(axis=1)]==yy).all(axis=1)*pp
        daily=np.array([[np.sum((paid-base)[final&(dd==k)]),np.sum(paid[final&(dd==k)]),np.sum(final&(dd==k))] for k in days])
        b=daily[draw].sum(axis=1)
        result[name]={'periods':{k:score(q,m) for k,m in groups.items()},
          'monthly':{k:score(q,months==k) for k in sorted(set(months))},
          'venue_final':{str(i):score(q,final&(vv==i)) for i in range(1,25)},
          'delta_vs_time_linear_ci95':np.round(np.quantile(b[:,0]/b[:,2],[.025,.975]),3).tolist(),
          'roi_ci95':np.round(np.quantile(b[:,1]/b[:,2],[.025,.975]),3).tolist()}
    # Descriptive association, not a causal estimate: observed top-three frequency by venue and lane.
    diag={}
    hit=(np.arange(6)[None,:,None]==y[test,None,:]).any(axis=2)
    for i in range(1,25):
        m=final&(vv==i);a=t[test][m];b=hit[m]
        if not m.any():continue
        diag[str(i)]={'n':int(m.sum()),'by_lane':[
           {'lane':l+1,'fast_n':int((a[:,l]>=.5).sum()),'slow_n':int((a[:,l]<=-.5).sum()),
            'fast_top3_pct':round(float(100*b[a[:,l]>=.5,l].mean()),2) if (a[:,l]>=.5).any() else None,
            'slow_top3_pct':round(float(100*b[a[:,l]<=-.5,l].mean()),2) if (a[:,l]<=-.5).any() else None}
           for l in range(6)]}
    selected=min(result,key=lambda k:result[k]['periods']['jul_sep']['log_loss'])
    out=dict(research_only=True,matched_n=len(keys),training_n=int(tr.sum()),holdout_n=int(test.sum()),
      selected_by_development_logloss=selected,models=result,venue_lane_diagnostics=diag,
      limitations=['retrospective external exhibition data; timing availability not proven','no same-day history or odds or actual race outcomes as features','prior 90-day exhibition means shrink toward race-average; not absolute seconds across venues','same previously explored historical holdout, no prospective confirmation','no production changes'])
    with open(sys.argv[3],'w') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    compact={**out,'models':{k:{'periods':r['periods'],'monthly_roi':{m:s['roi_pct'] for m,s in r['monthly'].items()},'delta_vs_time_linear_ci95':r['delta_vs_time_linear_ci95'],'roi_ci95':r['roi_ci95']} for k,r in result.items()}}
    compact.pop('venue_lane_diagnostics')
    print(json.dumps(compact,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
