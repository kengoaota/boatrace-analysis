"""Prepare frozen Jan-Jun coefficients and previous-14-day aggregate exhibition state."""
import sys,json,sqlite3
from collections import defaultdict,deque
from datetime import date,timedelta,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.exhibition14_features import VERSION,shape_and_raw,past_row,extra,probabilities
from exhibition14_train_core import data,fit,ORD
import exhibition14_import as importer
from model.runtime import boat_data
from model.preview_policy import select_preview
from model.runtime import read
TRAIN_END='2026-06-30'
SNAPSHOT_END='2026-12-06'
def historical_rows(db):
    rows=defaultdict(dict)
    for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition ORDER BY day,venue,race,lane'):
        rows[d,v,r][l]=(reg,t)
    return rows
def training(dbpath,temp):
    importer.START=date(2026,1,1);importer.END=date(2026,6,30)
    old=sys.argv;sys.argv=['import',dbpath,str(temp/'training.sqlite'),str(temp/'training-coverage.json')]
    try:importer.main()
    finally:sys.argv=old
    coverage=json.loads((temp/'training-coverage.json').read_text())
    if coverage['day_status_counts'].get('ok')!=181:raise ValueError('training day coverage')
    with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:keys,x,y,pay,_=data(db)
    with sqlite3.connect(temp/'training.sqlite') as db:rows=historical_rows(db)
    ix=[i for i,k in enumerate(keys) if k[0]<=TRAIN_END and set(rows[k])==set(range(1,7))]
    keys=[keys[i] for i in ix];x=x[ix];y=y[ix]
    if len(keys)!=27459:raise ValueError('training cohort differs from verified research: '+str(len(keys)))
    times=np.array([[rows[k][l][1] for l in range(1,7)] for k in keys])
    _,raw=shape_and_raw(times);past=np.zeros((len(keys),6,5))
    requests=defaultdict(list);byday=defaultdict(list)
    for i,k in enumerate(keys):requests[k[0]].append(i)
    for k,b in rows.items():byday[k[0]].append((k,b))
    rider=defaultdict(deque);local=defaultdict(deque)
    def mean(q,day):
        while q and q[0][0]<day-14:q.popleft()
        return sum(z[1] for z in q),len(q)
    for day in sorted(set(requests)|set(byday)):
        n=date.fromisoformat(day).toordinal()
        for i in requests[day]:
            k=keys[i]
            for l in range(1,7):
                reg=rows[k][l][0];a,c=mean(rider[reg],n);b,d=mean(local[reg,k[1]],n)
                past[i,l-1]=past_row(raw[i,l-1],a,c,b,d)
        for k,b in byday[day]:
            tm=sum(z[1] for z in b.values())/6
            for l,(reg,val) in b.items():
                z=(n,(tm-val)/.1);rider[reg].append(z);local[reg,k[1]].append(z)
    z=np.concatenate([x,extra(times,past)],axis=2)
    w=[fit(z,y,j) for j in range(3)]
    assert np.isfinite(w).all() and z.shape[2]==173
    return dict(version=VERSION,training_end=TRAIN_END,training_n=len(keys),weights=[a.tolist() for a in w])
def live_identity(root,day):
    path=root/day; schedule=read(path/'schedule.json',{}).get('races',{})
    ids={};previews={}
    for k,r in schedule.items():
        try:
            v,n=map(int,k.split('-'));cut=datetime.fromisoformat(f"{day}T{r['deadline_jst']}:00+09:00")
        except (TypeError,KeyError,ValueError):continue
        rev=cut.strftime('%H%M');rec=[read(path/'timed'/k/f'{rev}-{s:02}.json',{}) for s in (20,15,10,8)]
        choices=[read(path/f/f'{k}.json',{}) for f in ('morning_entries','recovery_entries')]+[q.get('pages',{}).get('racelist',{}) for q in rec]
        b=next((a for e in choices if e.get('status')=='saved' and (a:=boat_data(e)) and set(a)==set(range(1,7))),{})
        if not b:continue
        ids[v,n]={l:z[0] for l,z in b.items()}
        p=select_preview(rec,cut,cut-timedelta(microseconds=1))
        if p:previews[v,n]=[(int(x['boat']),ids[v,n][int(x['boat'])],float(x['exhibition_time'])) for x in p['preview']['boats']]
    return ids,previews,len(schedule)
def history(dbpath,live,day):
    sums=defaultdict(lambda:[0.,0]);local=defaultdict(lambda:[0.,0]);coverage={}
    with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
        for i in range(14,0,-1):
            d=day-timedelta(days=i);ds=d.isoformat()
            if ds<=SNAPSHOT_END:
                ids=defaultdict(dict);conflicts=set()
                for v,r,l,reg in db.execute('SELECT DISTINCT venue,race,lane,registration FROM entries WHERE day=?',(ds,)):
                    if l in ids[v,r] and ids[v,r][l]!=reg:conflicts.add((v,r))
                    ids[v,r][l]=reg
                ids={k:b for k,b in ids.items() if k not in conflicts and set(b)==set(range(1,7))}
                saved={};expected=len(ids)
            else:ids,saved,expected=live_identity(live,ds)
            _,doc,url,sha,err=importer.fetch(d)
            if err in ('http_401','http_403','http_429'):raise ValueError('source access refused '+err)
            found=0
            for (v,r),b in ids.items():
                a=None
                if doc:
                    try:
                        race=doc['programs']['stadiums'][str(v)]['races'][str(r)]
                        cand=importer.normalize(ds,v,r,race)
                        if all(b[l]==reg for l,reg,*_ in cand):a=[(l,reg,t) for l,reg,t,c,s in cand]
                    except (KeyError,TypeError,ValueError):pass
                if a is None:a=saved.get((v,r))
                if not a:continue
                tm=sum(z[2] for z in a)/6
                for l,reg,t in a:
                    val=(tm-t)/.1
                    for store,key in ((sums,str(reg)),(local,f'{reg}:{v}')):
                        store[key][0]+=val;store[key][1]+=1
                found+=1
            coverage[ds]=dict(expected=expected,matched=found,source_sha256=sha,source_error=err)
            if expected==0 or found/expected<.85:raise ValueError(f'prior-day coverage insufficient {ds}: {found}/{expected}')
    return dict(version=VERSION,as_of_day=day.isoformat(),history_through=(day-timedelta(days=1)).isoformat(),window_days=14,
        coverage=coverage,rider=dict(sums),local=dict(local))
def main():
    db,live,out,temp,previous=sys.argv[1:]
    out=Path(out);out.mkdir(parents=True,exist_ok=True);temp=Path(temp);temp.mkdir(parents=True,exist_ok=True)
    previous=Path(previous)
    weights=read(previous/'weights.json',{})
    if weights.get('version')!=VERSION or weights.get('training_n')!=27459:weights=training(db,temp)
    if np.asarray(weights['weights']).shape!=(3,173) or not np.isfinite(weights['weights']).all():raise ValueError('invalid weights')
    day=datetime.now(ZoneInfo('Asia/Tokyo')).date()
    state=history(db,Path(live),day)
    for name,obj in [('weights.json',weights),('history.json',state)]:
        (out/name).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False))
    print(json.dumps({'version':VERSION,'training_n':weights['training_n'],'day':day.isoformat(),'coverage':state['coverage']},indent=2))
if __name__=='__main__':main()
