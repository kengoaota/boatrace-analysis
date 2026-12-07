"""Small paired pilot of fixed exhibition adjustments, not a fitted betting model."""
import json,sqlite3,sys,re
from datetime import datetime,timedelta
from collections import defaultdict,Counter
import numpy as np
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities
from scipy.special import logsumexp

def snapshots(db):
    items=defaultdict(dict); conflicts=set(); deadlines=defaultdict(set); rejected=Counter()
    sql="""SELECT l.day,l.venue,l.race,o.payload FROM live_records l
      JOIN inputs i ON i.id=l.input JOIN objects o USING(sha) WHERE l.kind='timed'"""
    for day,v,r,raw in db.execute(sql):
        doc=json.loads(raw); page=doc.get('pages',{}).get('beforeinfo',{})
        if not isinstance(page,dict) or not page.get('preview'):continue
        k=(day,v,r)
        try:
            at=datetime.fromisoformat(page['fetched_at']);cut=datetime.fromisoformat(doc['deadline'])
            if at.tzinfo is None or cut.tzinfo is None or cut.date().isoformat()!=day or not at<cut:raise ValueError('timestamp')
            b=sorted(page['preview']['boats'],key=lambda x:int(x['boat']))
            if [int(x['boat']) for x in b]!=list(range(1,7)):raise ValueError('boat')
            t=np.array([float(x['exhibition_time']) for x in b])
            c=np.array([int(x['exhibition_course']) for x in b])
            if not np.all(np.isfinite(t)&(t>5)&(t<9)) or sorted(c)!=list(range(1,7)):raise ValueError('preview')
            # Flying/late exhibition starts are not silently treated as ordinary starts.
            st=[]
            for x in b:
                s=str(x.get('exhibition_st_raw','')).strip()
                if not re.fullmatch(r'[FL]?\.\d{2}',s):raise ValueError('ST')
                st.append(float(s) if s.startswith('.') else None)
        except (ValueError,TypeError,KeyError) as e:
            rejected[str(e)]+=1;continue
        deadlines[k].add(cut)
        val=(tuple(t),tuple(c),tuple(st)); stamp=(at,cut)
        if stamp in items[k] and items[k][stamp]!=val:conflicts.add(k)
        items[k][stamp]=val
    cohorts={'strict_10min':{},'slot8_reference':{}}
    for k,rows in items.items():
        if k in conflicts or len(deadlines[k])!=1:continue
        for label,rule in [('strict_10min',lambda gap:gap>=600),('slot8_reference',lambda gap:390<=gap<=480)]:
            valid=[(stamp,val) for stamp,val in rows.items() if rule((stamp[1]-stamp[0]).total_seconds())]
            if valid:cohorts[label][k]=max(valid,key=lambda x:x[0][0])[1]
    return cohorts,dict(rejected),len(conflicts),sum(len(v)>1 for v in deadlines.values())

def centered(a,floor):
    return np.clip((a-a.mean(axis=1,keepdims=True))/np.maximum(a.std(axis=1,keepdims=True),floor),-2.5,2.5)
def evaluate(q,y,pay):
    pred=ORD[q.argmax(axis=1)]
    truth=(ORD[None,:,:]==y[:,None,:]).all(axis=2).argmax(axis=1)
    r=metrics(pred,y,pay)
    r['log_loss']=round(float(-np.log(q[np.arange(len(q)),truth].clip(1e-15)).mean()),6)
    return r
def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,coverage=data(db)
        cohorts,rejected,conflicts,cutoff_conflicts=snapshots(db)
    dates=np.array([k[0] for k in keys]);train=dates<=TRAIN_END
    w=[fit(x[train],y[train],j) for j in range(3)]
    indices={k:i for i,k in enumerate(keys)}
    reports={}
    for label,rows in cohorts.items():
        ks=sorted(k for k in rows if k in indices and k[0]>TRAIN_END)
        if not ks:reports[label]={'n':0};continue
        idx=np.array([indices[k] for k in ks]); yy=y[idx]; pp=pay[idx]
        q=probabilities(x[idx],w)
        times=np.array([rows[k][0] for k in ks])
        course=np.array([rows[k][1] for k in ks])
        start=np.array([[np.nan if t is None else t for t in rows[k][2]] for k in ks])
        # Missing special ST receives neutral correction, never a synthetic fast start.
        valid=np.isfinite(start);mu=np.nansum(start,axis=1)/np.maximum(valid.sum(axis=1),1)
        start=np.where(valid,start,mu[:,None])
        t=-centered(times,.04); s=-centered(start,.04); s=np.where(valid,s,0)
        c=np.clip((np.arange(1,7)[None,:]-course)/2,-2,2)
        # Fixed, predeclared weak adjustments of ordered outcome probabilities.
        # They are illustrative sensitivity tests, not calibrated effects.
        def tilt(signal):
            a=np.log(q.clip(1e-15))+signal[:,ORD[:,0]]+0.7*signal[:,ORD[:,1]]+0.5*signal[:,ORD[:,2]]
            return np.exp(a-logsumexp(a,axis=1)[:,None])
        methods={'entry_only':q,'exhibition_time_fixed':tilt(.12*t),
                 'exhibition_start_fixed':tilt(.12*s),'exhibition_course_fixed':tilt(.12*c),
                 'combined_fixed':tilt(.12*t+.12*s+.12*c)}
        reports[label]=dict(n=len(ks),date_range=[ks[0][0],ks[-1][0]],
             days=len(set(k[0] for k in ks)),venues=len(set(k[1] for k in ks)),
             scores={name:evaluate(p,yy,pp) for name,p in methods.items()},
             same_races=True,all_methods_fixed=True)
    print(json.dumps(dict(research_only=True,training_n=int(train.sum()),snapshot_release='unified-db-47743891460-1',
       cohorts=reports,rejected=rejected,conflicting_snapshot_races=conflicts,conflicting_cutoff_races=cutoff_conflicts,
       limitations=['small retrospective December sample; no claim of annual or prospective profitability','8-minute reference is separate and is not a 10-minute forecast','adjustments fixed for sensitivity audit; no coefficient fitting or model promotion','no current odds and no production decisions']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
