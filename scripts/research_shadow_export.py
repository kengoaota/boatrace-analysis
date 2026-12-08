"""Export exact T-1 model from pinned historical audit, never use live outcomes for fitting."""
import sys,json,hashlib,gzip,os
from pathlib import Path
from datetime import date
import joblib
src,db,ex,frozen,prior,dest=sys.argv[1:]
src=Path(src).resolve();dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src/'analysis'))
original=(src/'analysis/multiwindow_trend_audit.py').read_text()
anchor="models={'Q_frozen':q}"
assert original.count(anchor)==1
sys.argv=[str(src/'analysis/multiwindow_trend_audit.py'),db,ex,frozen,prior]
# The pinned audit constructs all training features and stage training functions.
scope={'__name__':'__main__'}
exec(compile(original.split(anchor)[0],str(src/'analysis/multiwindow_trend_audit.py'),'exec'),scope)
np=scope['np']; F=scope['multifield'](False); train=scope['trainstage']
models=[train(F,j) for j in range(3)]
ix=scope['ii'][scope['test']];ORD=scope['ORD'];aa,bb,cc=ORD.T
infer=scope['infer'];hits=0;loss=0.
for start in range(0,len(ix),512):
    jj=ix[start:start+512];nn=len(jj);p1=infer(models[0],F,jj,[]);r2=np.zeros((nn,6,6));r3=np.zeros((nn,6,6,6))
    for a in range(6):
        prev=[np.full(nn,a)]
        r2[:,a,:]=infer(models[1],F,jj,prev)
        for b in range(6):
            if a!=b:r3[:,a,b,:]=infer(models[2],F,jj,prev+[np.full(nn,b)])
    prob=p1[:,aa]*r2[:,aa,bb]*r3[:,aa,bb,cc];truth=scope['truth'][jj]
    assert np.allclose(prob.sum(axis=1),1)
    hits+=int((prob.argmax(axis=1)==truth).sum());loss+=float(-np.log(prob[np.arange(nn),truth].clip(1e-15)).sum())
assert len(ix)==9795 and hits==941 and abs(loss/len(ix)-3.841254376795706)<1e-7,(hits,loss/len(ix))
joblib.dump(models,dest/'T1.joblib',compress=3)
base=date(2026,12,6);earliest=base.toordinal()-89
history={str(k):[list(x) for x in v if x[0]>=earliest] for k,v in scope['H'].items()}
history={k:v for k,v in history.items() if v}
(dest/'history.json.gz').write_bytes(gzip.compress(json.dumps(history,separators=(',',':')).encode(),mtime=0))
manifest=dict(version='research-shadow-T1-v1',adapter='T1',research_sha='5dbdf1d7d474984597685387bf7071bbacadd12e',source_run=47988982283,training_end='2026-08-31',training_n=9730,history_through=base.isoformat(),evaluation_n=len(ix),evaluation_hits=hits,evaluation_order_logloss=loss/len(ix),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir()})
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest))
