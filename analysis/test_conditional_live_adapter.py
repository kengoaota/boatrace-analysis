import sys,json,hashlib
from pathlib import Path
import numpy as np,joblib
from conditional_live_adapter import infer
state,base,kfile,nfile,ofile,out=map(Path,sys.argv[1:])
m=json.loads((state/'manifest.json').read_text())
def verified(name):
    p=state/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['files'][name]
    return p
k=json.loads(verified('K.json').read_text());n=joblib.load(verified('N.joblib'));o=json.loads(verified('O4.json').read_text())
with np.load(base,allow_pickle=False) as z,np.load(kfile,allow_pickle=False) as K,np.load(nfile,allow_pickle=False) as N,np.load(ofile,allow_pickle=False) as O:
    assert np.array_equal(z['keys'],K['keys']) and np.array_equal(z['keys'],N['keys']) and np.array_equal(z['keys'],O['keys'])
    refs={'K_conditional':K['q3t'],'N_two_head':N['q3t'],'O4_venue':O['q3t']}
    diffs={name:0. for name in refs};changed={name:0 for name in refs}
    for start in range(0,len(z['keys']),256):
        ix=slice(start,start+256);keys=z['keys'][ix]
        qs={name:z['t_'+name][ix] for name in k['components']}
        p=infer(qs,k,n,o,keys[:,1].astype(int),keys[:,2].astype(int))
        for name,q in p.items():
            x=refs[name][ix];diffs[name]=max(diffs[name],float(np.max(np.abs(q-x))));changed[name]+=int((q.argmax(axis=1)!=x.argmax(axis=1)).sum())
    result=dict(version='conditional-live-KNO4-v1',n=len(z['keys']),max_abs=diffs,changed_modes=changed,verified=[name for name in diffs if diffs[name]<2e-6 and changed[name]==0])
    result['status']='exact_replay' if len(result['verified'])==3 else 'partial_replay'
    print(json.dumps(result));out.write_text(json.dumps(result,indent=2))
    assert result['status']=='exact_replay'
