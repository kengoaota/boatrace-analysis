"""Restore exact independent component parameters for subsequent live adapters."""
import sys,json,hashlib,gzip
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_limits,threadpool_info
from sklearn.ensemble import HistGradientBoostingClassifier
from itertools import permutations
src,db,ex,code,state,frozen,out=sys.argv[1:]
src=Path(src).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
p=src/'analysis/independent_markets_audit.py'
sys.path.insert(0,str(p.parent))
s=p.read_text()
anchor="# Verify reproduced forecasts against the frozen ledger"
assert s.count(anchor)==1
s=s.split(anchor)[0]
target="pp.append(model.predict_proba(b)[:,1].reshape(-1,6).clip(1e-8,1))"
assert s.count(target)==1
s=s.replace(target,"captured.append(model); "+target)
sys.argv=[str(p),db,ex,code,state]
scope={'__name__':'__main__','captured':[]}
exec(compile(s,str(p),'exec'),scope)
# Compare exact full probability vectors directly against the immutable source run,
# not just the modal order of the older ledger. Retain strict parity tolerance.
with np.load(frozen,allow_pickle=False) as z:
    testkeys=[k for k,t in zip(scope['keys'],scope['test']) if t]
    assert np.array_equal(np.asarray(testkeys,str),z['keys'])
    diffs={}; details={}
    for k,q in scope['qs'].items():
        expected=z['t_'+k]
        diff=float(np.max(np.abs(q-expected)))
        assert np.allclose(q.sum(axis=1),1)
        diffs[k]=diff
        details[k]=dict(max_abs=diff,changed_modes=int((q.argmax(axis=1)!=expected.argmax(axis=1)).sum()))
    expected=z['t_G_independent_positions']
    attempts=[dict(threads='original_environment',**details['G_independent_positions'])]
    # Original training run did not force OMP_NUM_THREADS=1. If the default
    # replay still differs, isolate only the nonlinear learner and test distinct
    # OpenMP configurations. No repeat of linear fit or historical extraction.
    if diffs['G_independent_positions']>=2e-6:
        A,B=scope['a'],scope['b']; yall=scope['yall'];train=scope['train']
        ii,jj,kk=scope['ORD'].T
        for threads in (1,2,4):
            if attempts and attempts[0].get('threads')==threads:continue
            models=[];pp=[]
            with threadpool_limits(limits=threads,user_api='openmp'):
                for j in range(3):
                    target=(np.arange(6)[None,:]==yall[train,j,None]).astype(int).ravel()
                    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,l2_regularization=5,min_samples_leaf=100,early_stopping=False,random_state=20261207)
                    model.fit(A,target)
                    pp.append(model.predict_proba(B)[:,1].reshape(-1,6).clip(1e-8,1))
                    models.append(model)
            q=pp[0][:,ii]*pp[1][:,jj]*pp[2][:,kk];q/=q.sum(axis=1,keepdims=True)
            diff=float(np.max(np.abs(q-expected)));changed=int((q.argmax(axis=1)!=expected.argmax(axis=1)).sum())
            attempts.append(dict(threads=threads,max_abs=diff,changed_modes=changed))
            if diff<diffs['G_independent_positions']:
                diffs['G_independent_positions']=diff;scope['captured']=models;scope['qs']['G_independent_positions']=q
            if diff<2e-6:break
    # H is derived from the individual components; recheck it after G recovery.
    qs=scope['qs'];q=np.mean([v for k,v in qs.items() if k!='H_ensemble'],axis=0)
    diffs['H_ensemble']=float(np.max(np.abs(q-z['t_H_ensemble'])))
    verified=[k for k,v in diffs.items() if v<2e-6]
    missing=[k for k in diffs if k not in verified]
    print(json.dumps(dict(initial=details,nonlinear_attempts=attempts,verified=verified,unverified=missing,threadpools=threadpool_info())),flush=True)
assert len(scope['captured'])==3
if 'G_independent_positions' in verified:
    joblib.dump(scope['captured'],out/'G.joblib',compress=3)
linear={'A_current14':scope['W'].tolist(),**scope['weights']}
(out/'linear.json').write_text(json.dumps({k:v for k,v in linear.items() if k in verified},separators=(',',':')))
manifest=dict(version='independent-component-state-v2',historical_rows=len(testkeys),fit_through='2026-06-30',replay_max_abs=diffs,verified=verified,unverified=missing,nonlinear_attempts=attempts,status='complete_historical_parameters' if not missing else 'partial_historical_parameters; unverified components blocked',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
