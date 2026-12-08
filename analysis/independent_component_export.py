"""Restore exact independent component parameters for subsequent live adapters."""
import sys,json,hashlib,gzip
from pathlib import Path
import numpy as np,joblib
src,db,ex,code,state,frozen,out=sys.argv[1:]
src=Path(src).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
p=src/'analysis/independent_markets_audit.py'
sys.path.insert(0,str(p.parent))
s=p.read_text()
anchor="qf={m:np.stack("
assert s.count(anchor)==1
s=s.split(anchor)[0]
target="pp.append(model.predict_proba(b)[:,1].reshape(-1,6).clip(1e-8,1))"
assert s.count(target)==1
s=s.replace(target,"captured.append(model); "+target)
sys.argv=[str(p),db,ex,code,state]
scope={'__name__':'__main__','captured':[]}
exec(compile(s,str(p),'exec'),scope)
with np.load(frozen,allow_pickle=False) as z:
    assert np.array_equal(np.asarray(scope['testkeys'],str),z['keys'])
    diffs={}
    for k,q in scope['qs'].items():
        expected=z['t_'+k]
        diff=float(np.max(np.abs(q-expected)))
        assert np.allclose(q.sum(axis=1),1) and diff<2e-6,(k,diff)
        diffs[k]=diff
assert len(scope['captured'])==3
joblib.dump(scope['captured'],out/'G.joblib',compress=3)
(out/'linear.json').write_text(json.dumps({'A_current14':scope['W'].tolist(),**scope['weights']},separators=(',',':')))
manifest=dict(version='independent-component-state-v1',historical_rows=len(scope['testkeys']),fit_through='2026-06-30',replay_max_abs=diffs,status='historical parameters only; exact live feature adapter required',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
