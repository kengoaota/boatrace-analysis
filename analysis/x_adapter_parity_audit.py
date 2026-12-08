"""Verify X adapter against archived research probabilities and export verified history."""
import sys,json,gzip,hashlib,sqlite3
from pathlib import Path
from datetime import date,timedelta
from collections import defaultdict
import numpy as np
from x_frozen_feature_adapter import index_history,build,predict
db,ex,frozen,consensus,statepath=sys.argv[1:]
state=json.loads(Path(statepath).read_text())
assert state['schema']=='X-frozen-research-state-v1'
z=np.load(frozen,allow_pickle=False);c=np.load(consensus,allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
end=date.fromisoformat(state['history_through'])
start=end-timedelta(days=2);lo=start-timedelta(days=180)
lanes=set(range(1,7))
entries=defaultdict(dict);fin=defaultdict(dict);exh=defaultdict(dict)
bad=set();badf=set();bade=set()
def put(rows,bad,k,l,v):
    if l in rows[k] and rows[k][l]!=v:bad.add(k)
    rows[k][l]=v
def num(v):
    try:
        v=float(v);return v if np.isfinite(v) else None
    except (TypeError,ValueError):return None
with sqlite3.connect('file:'+db+'?mode=ro',uri=True) as conn:
    for d,v,r,l,reg in conn.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN ? AND ?",(str(lo),str(end))):
        put(entries,bad,(d,v,r),l,reg)
    for d,v,r,l,reg,f,st in conn.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,start FROM finishes WHERE day BETWEEN ? AND ?",(str(lo),str(end))):
        try:f=int(f)
        except (TypeError,ValueError):continue
        if f in lanes:put(fin,badf,(d,v,r),l,(reg,f,num(st)))
with sqlite3.connect('file:'+ex+'?mode=ro',uri=True) as conn:
    for d,v,r,l,reg,t,st in conn.execute("SELECT day,venue,race,lane,registration,exhibition_time,exhibition_st FROM exhibition WHERE day BETWEEN ? AND ?",(str(start),str(end))):
        t=num(t)
        if t is not None and 5<t<9:put(exh,bade,(d,v,r),l,(reg,t,num(st)))
def valid(k):
    a=entries.get(k,{})
    return k not in bad and set(a)==lanes and all(a.values()) and len(set(a.values()))==6
records=[]
for k,a in sorted(fin.items()):
    if valid(k) and k not in badf and set(a)==lanes and {v[1] for v in a.values()}==lanes and all(a[l][0]==entries[k][l] for l in lanes):
        records.append((date.fromisoformat(k[0]).toordinal(),k[1],k[2],[(l,int(reg),f,st) for l,(reg,f,st) in sorted(a.items())]))
idx=index_history(records)
diff=defaultdict(float);n=0;missing=0;noex=0;temporal_checks=0
for i,k in enumerate(keys):
    if not str(start)<=k[0]<=str(end):continue
    if not valid(k):
        missing+=1;continue
    a=entries[k];regs=[int(a[l]) for l in range(1,7)]
    b=exh.get(k,{})
    exhibition=None
    if k not in bade and set(b)==lanes and all(b[l][0]==a[l] for l in lanes):
        exhibition=[(b[l][1],b[l][2]) for l in range(1,7)]
    else:noex+=1
    t=date.fromisoformat(k[0]).toordinal()
    feat=build(regs,exhibition,idx,t)
    # Explicit test that future rows cannot affect feature generation.
    if n%25==0:
        h,p=idx
        trimmed=({r:[x for x in h.get(r,[]) if x[0]<t] for r in regs},
                 {(r,s):[x for x in p.get((r,s),[]) if x[0]<t] for r in regs for s in regs if r!=s})
        for a,b in zip(feat,build(regs,exhibition,trimmed,t)):assert np.array_equal(a,b)
        temporal_checks+=1
    ps,ordered=predict(z['t_G_independent_positions'][i],feat,k[1],state)
    for m,p in ps.items():diff[m]=max(diff[m],float(np.max(np.abs(p-c[m][i]))))
    n+=1
assert n>100 and missing==0
assert max(diff.values())<2e-6,dict(diff)
# Retain authenticated historical records for the next-date bridge, not future rows.
retain=[r for r in records if r[0]>=(end-timedelta(days=180)).toordinal()]
history=Path('x-history-180d.json.gz')
history.write_bytes(gzip.compress(json.dumps(retain,separators=(',',':')).encode(),mtime=0))
report={'schema':'x-adapter-parity-v1','research_only':True,'production_eligible':False,
 'status':'historical_feature_parity_verified_live_inputs_not_verified',
 'replay_n':n,'replay_dates':[str(start),str(end)],'missing_identity':missing,'missing_exhibition':noex,
 'max_abs_probability_difference':dict(diff),'strict_date_boundary_checks':temporal_checks,
 'history_through':str(end),'history_races':len(retain),'history_sha256':hashlib.sha256(history.read_bytes()).hexdigest(),
 'state_sha256':hashlib.sha256(Path(statepath).read_bytes()).hexdigest(),
 'limitations':['Uses archived G forecasts, not independently authenticated live G input','Final snapshot order parameters checked for normalization and unordered probability preservation, not rolling-order replay parity','New-date entries, exhibition timestamps and incremental verified history still require connection','No new prospective forecasts or profitability claims']}
Path('x-adapter-parity-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False))
