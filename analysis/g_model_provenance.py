"""Audit original G input provenance; reconstruct only G, never overwrite verified A-F."""
import hashlib,json,os,sys,platform
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_info

src,db,ex,code,state,frozen,original_coverage,market_coverage,current_coverage,out=sys.argv[1:]
src=Path(src).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src/'analysis'))
def read(p):return json.loads(Path(p).read_text())
def day_compare(a,b):
    a=read(a)['days'];b=read(b)['days'];diff=[]
    for day in sorted(set(a)|set(b)):
        x=a.get(day,{}) or {};y=b.get(day,{}) or {}
        if any(x.get(k)!=y.get(k) for k in ('status','sha256','matched')):
            diff.append(dict(day=day,old_status=x.get('status'),new_status=y.get('status'),old_sha=x.get('sha256'),new_sha=y.get('sha256'),old_matched=x.get('matched'),new_matched=y.get('matched')))
    return dict(days=len(set(a)|set(b)),changed=len(diff),training_changed=sum(x['day']<='2026-06-30' for x in diff),evaluation_changed=sum(x['day']>'2026-06-30' for x in diff),differences=diff)
sources={'original_vs_market':day_compare(original_coverage,market_coverage),'market_vs_current':day_compare(market_coverage,current_coverage)}
print(json.dumps(sources,ensure_ascii=False),flush=True)
def digest_array(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(a.view(np.uint8)).hexdigest()
p=src/'analysis/independent_markets_audit.py';s=p.read_text()
start='def linear(name,z):';end='# Verify reproduced forecasts against the frozen ledger'
assert s.count(start)==s.count(end)==1
prefix=s.split(start)[0]
body=s[s.index('def rel(a):'):s.index(end)]
# Do not retrain verified linear components. Use the exact historical source code
# for feature construction and nonlinear fit, capturing only G's three learners.
body='\n'.join(line for line in body.splitlines() if not line.startswith("linear(") and not line.startswith("qs['H_ensemble']"))
target="pp.append(model.predict_proba(b)[:,1].reshape(-1,6).clip(1e-8,1))"
assert body.count(target)==1
body=body.replace(target,"captured.append(model); "+target)
sys.argv=[str(p),db,ex,code,state]
scope={'__name__':'__main__','captured':[]}
exec(compile(prefix+'\n'+body,str(p),'exec'),scope)
q=scope['qs']['G_independent_positions'];keys=[k for k,t in zip(scope['keys'],scope['test']) if t]
with np.load(frozen,allow_pickle=False) as old:
    assert np.array_equal(np.asarray(keys,str),old['keys'])
    expected=old['t_G_independent_positions'];assert q.shape==expected.shape
    assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
    diff=float(np.max(np.abs(q-expected)));changed=int((q.argmax(axis=1)!=expected.argmax(axis=1)).sum())
    truth=old['truth3t'];ix=np.arange(len(keys));days=old['keys'][:,0]
    def metrics(mask):
        return dict(n=int(mask.sum()),old_logloss=float(-np.log(expected[ix,truth][mask].clip(1e-15)).mean()),candidate_logloss=float(-np.log(q[ix,truth][mask].clip(1e-15)).mean()),changed_modes=int((q.argmax(axis=1)[mask]!=expected.argmax(axis=1)[mask]).sum()))
    comparison={'jul_aug':metrics(days<'2026-09-01'),'sep':metrics((days>='2026-09-01')&(days<'2026-10-01')),'oct_dec':metrics(days>='2026-10-01')}
    # H's exact historical definition is the mean of A-G, not a separately fitted model.
    names=['A_current14','B_skill_course','C_exhibition','D_equipment','E_venue','F_recent_form']
    h=(sum(old['t_'+k].astype(float) for k in names)+q)/7
    hd=float(np.max(np.abs(h-old['t_H_ensemble'])))
    assert np.allclose(h.sum(axis=1),1)
    # Keep this artifact separately named even if recovered; downstream must
    # verify exact parity before treating it as the original historical model.
    label='G_exact_recovered' if diff<2e-6 and changed==0 and hd<2e-6 else 'G_reconstructed_research_only'
    joblib.dump(scope['captured'],out/(label+'.joblib'),compress=3)
    np.savez_compressed(out/'candidate_probabilities.npz',keys=old['keys'],q3t=q.astype(np.float32),h3t=h.astype(np.float32))
manifest=dict(version='G-provenance-reconstruction-v1',status=label,source_comparison=sources,feature_sha256={'training':digest_array(scope['a']),'evaluation':digest_array(scope['b']),'labels':digest_array(scope['yall'][scope['train']])},training_rows=int(len(scope['a'])),evaluation_races=len(keys),max_abs=diff,changed_modes=changed,H_max_abs=hd,comparison=comparison,platform=platform.platform(),cpu=platform.processor(),numpy=np.__version__,threadpools=threadpool_info(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()},limitations=['Only training dates through June 30 supply labels. Historical evaluation is not a prospective test.','A-F verified state and original G/H records are not changed.','An unmatched reconstructed candidate is never silently substituted into K/Q/T3/U/V.'])
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in manifest.items() if k!='source_comparison'},ensure_ascii=False),flush=True)
