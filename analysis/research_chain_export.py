"""One-time reconstruction of research parameter state, not live predictions."""
import sys,json,hashlib,gzip
from pathlib import Path
import numpy as np
import joblib

src,db,ex,inputs,out=sys.argv[1:]
src=Path(src).resolve(); inputs=Path(inputs).resolve(); out=Path(out).resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src/'analysis'))
def report(folder,name):
    return json.loads((inputs/folder/name).read_text())
def path(folder,name):
    return str(inputs/folder/name)
def dump(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
def execute(name,args,edits=(),end=None):
    p=src/'analysis'/name
    code=p.read_text()
    if end:
        assert code.count(end)==1
        code=code.split(end)[0]
    for old,new in edits:
        assert code.count(old)==1,(name,old)
        code=code.replace(old,new)
    sys.argv=[str(p),*args]
    scope={'__name__':'__main__','captured':{}}
    exec(compile(code,str(p),'exec'),scope)
    return scope
def parity(pred,folder,file,keys):
    with np.load(path(folder,file),allow_pickle=False) as f:
        assert np.array_equal(keys,f['keys'])
        expected=f['q3t']
        assert pred.shape==expected.shape and np.isfinite(pred).all()
        assert np.allclose(pred.sum(axis=1),1)
        diff=float(np.max(np.abs(pred-expected)))
        assert diff<2e-6,(folder,diff)
        return diff
frozen=path('base','independent-market-probabilities.npz')
base_report=path('base','independent-markets-audit.json')
k=report('k','conditional-order-audit.json')
o=report('o','venue-order-calibration-audit.json')
qreport=report('q','conditional-context-audit.json')
ureport=report('u','conditional-mixture-audit.json')
# K and O4 were already fitted and saved in immutable source reports.
dump('K.json',dict(selected=k['selected']['3t'],parameters=k['parameters'].get(k['selected']['3t']),strength_mean=k['strength_mean'],strength_std=k['strength_std'],components=k['components'],temperatures={name:report('base','independent-markets-audit.json')['calibration']['3t'][name]['temperature'] for name in k['components']},requires='exact independent component distributions'))
dump('O4.json',dict(selected=o['selected'],parameters=o['parameters'],requires='exact N_two_head'))
# Recreate N heads and their normalization; compare all historical rows with the saved N artifact.
n=execute('two_head_winner_audit.py',[frozen,base_report,path('k','conditional-order-probabilities.npz')],[
("X=np.clip((X-X[train].mean(axis=0))/np.maximum(X[train].std(axis=0),.02),-8,8)","xm=X[train].mean(axis=0); xs=np.maximum(X[train].std(axis=0),.02); X=np.clip((X-xm)/xs,-8,8)"),
("B[f'logit_{reg}']=m.predict_proba(X)[:,1]","B[f'logit_{reg}']=m.predict_proba(X)[:,1]; captured['B_logit_'+str(reg)]=m"),
("O[f'logit_{reg}']=m.predict_proba(X)","O[f'logit_{reg}']=m.predict_proba(X); captured['O_logit_'+str(reg)]=m"),
("B[f'tree_{leaves}']=m.predict_proba(X)[:,1]","B[f'tree_{leaves}']=m.predict_proba(X)[:,1]; captured['B_tree_'+str(leaves)]=m"),
("O[f'tree_{leaves}']=m.predict_proba(X)","O[f'tree_{leaves}']=m.predict_proba(X); captured['O_tree_'+str(leaves)]=m")],end="def score(q,mask):")
nr=report('n','two-head-winner-audit.json')
assert n['s1']==nr['selected_binary'] and n['s2']==nr['selected_outside']
ndiff=parity(n['new'],'n','two-head-winner-probabilities.npz',n['keys'])
joblib.dump(dict(binary=n['captured'].get('B_'+n['s1']),outside=n['captured'].get('O_'+n['s2']),selected_binary=n['s1'],selected_outside=n['s2'],mean=n['xm'],scale=n['xs'],components=n['names']),out/'N.joblib',compress=3)
del n
# Reconstruct Q and capture the selected first and conditional stage coefficients.
q=execute('conditional_context_audit.py',[db,ex,frozen,path('o','venue-order-calibration-probabilities.npz')],[
("def fit(F,pen):","def fit(F,pen):"),
("return soft(logp+X@res.x)","captured['last_first']=(res.x.tolist(),scale.tolist()); return soft(logp+X@res.x)"),
("for pen in (.01,.05):models[f'{name}_{pen}']=fit(F,pen)","for pen in (.01,.05):\n        label=f'{name}_{pen}'; models[label]=fit(F,pen); captured[label]=captured['last_first']"),
("par2=trainstage(F,1,pen);par3=trainstage(F,2,pen)","par2=trainstage(F,1,pen);par3=trainstage(F,2,pen); captured[f'{label}_{pen}_stage']=[par2,par3]")],end="j=ii[test];base=candidates['Q_first']")
assert q['first_name']==qreport['selected_first'] and q['chosen']==qreport['selected']
qdiff=parity(q['best'],'q','conditional-context-probabilities.npz',q['z']['keys'])
sel=q['chosen'];stages=None
if sel not in ('O4_frozen','Q_first'):
    fam,pen,kind=sel.rsplit('_',2)
    stages=q['captured'][fam+'_'+pen+'_stage']
    stages=[None if (i==0 and kind=='third') or (i==1 and kind=='second') else dict(weights=p[0].tolist(),scale=p[1].tolist()) for i,p in enumerate(stages)]
first=q['captured'].get(q['first_name'])
dump('Q.json',dict(selected=sel,selected_first=q['first_name'],first=None if first is None else dict(weights=first[0],scale=first[1]),conditional=stages,requires='exact O4 distribution and prior actual-course context'))
# Exact historical history state, including actual courses and venue-specific guard rows.
def history_rows(mapping):
    return [[list(k) if isinstance(k,tuple) else k,[list(x) for x in v]] for k,v in mapping.items() if v]
hist={name:history_rows(q[name]) for name in ('H','L','G','GV','GN')}
(out/'course_history.json.gz').write_bytes(gzip.compress(json.dumps(hist,separators=(',',':')).encode(),mtime=0))
del q,hist
# Export the exact T2 tree model and verify U on the frozen cohort using original T1/T2 predictions.
t=execute('conditional_mixture_audit.py',[db,ex,frozen,path('q','conditional-context-probabilities.npz')],[
("m1=trainstage(F,0);m2=trainstage(F,1);m3=trainstage(F,2)","m1=trainstage(F,0);m2=trainstage(F,1);m3=trainstage(F,2); captured[str(F.shape[-1])]=[m1,m2,m3]")],end="j=ii[test];delta=")
assert t['selected']==ureport['selected']
udiff=parity(t['best'],'u','conditional-mixture-probabilities.npz',t['z']['keys'])
t3=.8543478675720584*t['q']+.14565213242794164*t['t1']
t3diff=parity(t3,'t','multiwindow-trend-probabilities.npz',t['z']['keys'])
assert len(t['captured'])==2
for key,models in t['captured'].items():
    if int(key)>183:joblib.dump(models,out/'T2.joblib',compress=3)
assert (out/'T2.joblib').exists()
dump('mixtures.json',dict(T3=[.8543478675720584,.14565213242794164],U_selected=t['selected'],U_weights=t['tables'].get(t['selected'],{'global':[1,0,0]}),U_specs=t['specs'].get(t['selected']),requires=['exact Q','exact T1','exact T2']))
manifest=dict(version='research-chain-parameters-v1',history_through='2026-12-06',historical_rows=24078,training_n=9730,selection_n=4553,evaluation_n=9795,replay_max_abs={'N':ndiff,'Q':qdiff,'T3':t3diff,'U':udiff},status='historical_parameters_only; exact independent component and live feature adapters still required',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})
dump('manifest.json',manifest)
print(json.dumps(manifest))
