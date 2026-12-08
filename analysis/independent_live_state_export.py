"""Export compact feature history and verify the live adapter against the frozen forecasts."""
import sys,json,gzip,hashlib,sqlite3
from pathlib import Path
from datetime import date,timedelta
from collections import defaultdict
import numpy as np,joblib
from independent_live_features import indices,build,predict
src,db,ex,code,state,frozen,linear,gstate,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src.resolve()/'analysis'))
p=src/'analysis/independent_markets_audit.py'
s=p.read_text();anchor='train=dd<='
assert s.count(anchor)==1
prefix=s[:s.index(anchor)]
sys.argv=[str(p),str(db),str(ex),str(code),str(state)]
scope={'__name__':'__main__'};exec(compile(prefix,str(p),'exec'),scope)
keys=scope['keys'];x=scope['x'];y=scope['y'];rows=scope['rows']
end=date(2026,12,6);lo=(end-timedelta(days=100)).isoformat()
st={'exhibitions':[],'finishes':[],'short':[]}
for (d,v,r),b in sorted(rows.items()):
    if d>=lo and len(b)==6 and set(b)==set(range(1,7)):
        st['exhibitions'].append([date.fromisoformat(d).toordinal(),v,r,[[l,int(reg),float(t)] for l,(reg,t) in b.items()]])
# Reproduce annual_form_audit.histories input and order exactly.
with sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True) as conn:
    results=defaultdict(dict);bad=set()
    for d,v,r,l,reg,f,start in conn.execute('SELECT DISTINCT day,venue,race,lane,registration,finish,start FROM finishes WHERE day>=? AND day<=? ORDER BY day,venue,race,lane',(lo,str(end))):
        try:
            f=int(f)
            if f not in range(1,7) or not reg:continue
            start=float(start) if start is not None and 0<=float(start)<=.5 else None
        except (ValueError,TypeError):continue
        k=d,v,r;z=(int(reg),f,start)
        if l in results[k] and results[k][l]!=z:bad.add(k)
        results[k][l]=z
    for (d,v,r),b in results.items():
        if (d,v,r) not in bad and len(b)==6 and len({z[1] for z in b.values()})==6:
            st['finishes'].append([date.fromisoformat(d).toordinal(),v,r,[[l,*z] for l,z in b.items()]])
    card=defaultdict(dict)
    for d,v,r,l,reg,g,n,local,m,b in conn.execute('SELECT DISTINCT day,venue,race,lane,registration,grade,national,local,motor_rate,boat_rate FROM entries WHERE day>=? ORDER BY day,venue,race,lane',(lo,)):
        card[d,v,r][l]=(int(reg),g,n,local,m,b) if reg else None
for i,(d,v,r) in enumerate(keys):
    if d>=lo:
        st['short'].append([date.fromisoformat(d).toordinal(),v,r,[[l,int(rows[d,v,r][l][0]),int(y[i,0]==l-1),int(l-1 in y[i])] for l in range(1,7)]])
idx=indices(st)
def check_file(folder,name):
    m=json.loads((folder/'manifest.json').read_text());p=folder/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['files'][name]
    return p
weights=json.loads(check_file(linear,'linear.json').read_text())
assert len(weights)==6
gm=json.loads((gstate/'manifest.json').read_text());assert gm['status']=='G_exact_recovered' and gm['changed_modes']==0
models=joblib.load(check_file(gstate,'G_exact_recovered.joblib'))
# Last three full historical days: exercise the same adapter to compare features
# and exact full distributions, with strict previous-day window on each row.
diff=defaultdict(float);feature=defaultdict(float);count=0;changed=defaultdict(int)
with np.load(frozen,allow_pickle=False) as old:
    lookup={tuple((str(d),int(v),int(r))):i for i,(d,v,r) in enumerate(old['keys'])}
    for i,k in enumerate(keys):
        if k[0]<'2026-12-04':continue
        boats=card[k]
        assert set(boats)==set(range(1,7)) and all(boats.values())
        # Use entry stats but historical exhibition registration for the short
        # and exhibition-specific features; identity must match on this cohort.
        if any(boats[l][0]!=rows[k][l][0] for l in boats):raise ValueError(('identity mismatch',k))
        z=build(boats,k[1],[rows[k][l][1] for l in range(1,7)],idx,date.fromisoformat(k[0]).toordinal())
        feature['A_current14']=max(feature['A_current14'],float(np.max(np.abs(z['A_current14']-x[i]))))
        pred=predict(z,weights,models);j=lookup[k];count+=1
        for name,q in pred.items():
            p=old['t_'+name][j];diff[name]=max(diff[name],float(np.max(np.abs(q-p))));changed[name]+=int(q.argmax()!=p.argmax())
assert count>100
verified=[k for k,v in diff.items() if v<2e-6 and changed[k]==0]
manifest=dict(version='independent-live-feature-state-v1',history_through=str(end),historical_replay_n=count,verified=verified,replay_max_abs=dict(diff),changed_modes=dict(changed),feature_max_abs=dict(feature),status='exact_replay' if len(verified)==8 else 'partial_replay',source='frozen DB and original exhibition cohort; not prospective performance')
(out/'history.json.gz').write_bytes(gzip.compress(json.dumps(st,separators=(',',':')).encode(),mtime=0))
(out/'linear.json').write_text(json.dumps(weights,separators=(',',':')))
(out/'G.joblib').write_bytes((gstate/'G_exact_recovered.joblib').read_bytes())
manifest['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
