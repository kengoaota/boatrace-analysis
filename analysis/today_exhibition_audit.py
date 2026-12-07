"""Historical exhibition time: race-relative, venue/lane, motor and prior-day rider effects."""
import json,sqlite3,sys
from collections import defaultdict,deque
from datetime import date
import numpy as np
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities
from preview_paired_pilot import centered
import annual_order_audit as order
from today_exhibition_inputs import collect,DAY
from pathlib import Path

def main():
    races,sources,coverage=collect(Path(sys.argv[4]),Path(sys.argv[5]))
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        # Temp tables shadow main only in this connection; original DB remains read-only.
        db.execute('CREATE TEMP TABLE entries AS SELECT day,venue,race,lane,grade,national,local,motor_rate,boat_rate FROM main.entries WHERE day<?',(DAY,))
        db.execute('CREATE TEMP TABLE payouts AS SELECT day,venue,race,market,combination,yen FROM main.payouts WHERE day<?',(DAY,))
        for (d,v,r),(b,p,t) in races.items():
            if not t:continue
            db.executemany('INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?)',[(d,v,r,l,*z[1:]) for l,z in b.items()])
            db.execute('INSERT INTO payouts VALUES(?,?,?,?,?,?)',(d,v,r,'3連単',p[0],p[1]))
        order.END=DAY
        keys,x,y,pay,cov=data(db)
    with sqlite3.connect('file:'+sys.argv[2]+'?mode=ro',uri=True) as db:
        rows=defaultdict(dict)
        for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition ORDER BY day,venue,race,lane'):
            rows[d,v,r][l]=(reg,t)
    for k,(b,p,t) in races.items():
        if t:rows[k]={l:(b[l][0],t[l]) for l in range(1,7)}
    ix=[i for i,k in enumerate(keys) if set(rows[k])==set(range(1,7))]
    keys=[keys[i] for i in ix];x=x[ix];y=y[ix];pay=pay[ix]
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys])
    tr=d<=TRAIN_END; test=d==DAY
    if tr.sum()<5000 or not test.any():raise ValueError('no eligible today races or insufficient training')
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
    today=[k for k,m in zip(keys,test) if m]
    def score(q,m):
        if not m.any():return None
        p=ORD[q[m].argmax(axis=1)];return metrics(p,yy[m],pp[m])
    groups={'all':np.ones(len(today),bool),'saved_predeadline':np.array([sources[k]=='saved_predeadline' for k in today]),
        'retrospective':np.array([sources[k]!='saved_predeadline' for k in today])}
    res={n:{g:score(q,m) for g,m in groups.items()} for n,q in models.items()}
    byvenue={str(v):{n:score(q,vv==v) for n,q in models.items()} for v in sorted(set(vv))}
    details=[]
    for i,k in enumerate(today):
        details.append({'venue':k[1],'race':k[2],'result':'-'.join(str(a+1) for a in yy[i]),'payout':int(pp[i]),'source':sources[k],
          'predictions':{n:'-'.join(str(a+1) for a in ORD[q[i].argmax()]) for n,q in models.items()}})
    out={'research_only':True,'day':DAY,'training_n':int(tr.sum()),'coverage':coverage,'evaluated_n':len(today),
      'models':res,'by_venue':byvenue,'details':details,
      'limitations':['Retrospective replay, not previously issued forecasts; fixed Jan-Jun training, previous-day history through Dec 6','today outcomes used only for scoring; no odds used','late recovered exhibition shown separately; source snapshot pinned; partial day only','single-winner results with complete entries and preview only; no real purchases']}
    with open(sys.argv[3],'w') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({**out,'by_venue':{k:{n:{'n':z['n'],'roi_pct':z['roi_pct']} if z else None for n,z in a.items()} for k,a in byvenue.items()},'details':details},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
