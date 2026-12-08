"""Freeze reproducible X research parameters; no live predictions or wagering."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
root=Path(__file__).resolve().parent
db,ex,frozen,consensus=sys.argv[1:]
# Original context study did not persist fitted weights. Reconstruct exactly once.
src=(root/'context_exclusion_audit.py').read_text()
anchor='    s=np.log(q.clip(1e-15))+(f@r.x)@inc.T'
assert src.count(anchor)==1
src=src.replace(anchor,'    frozen_context_params.append({"scale":scale.tolist(),"weights":r.x.tolist()})\n'+anchor)
sys.argv=[str(root/'context_exclusion_audit.py'),db,ex,frozen]
g={'frozen_context_params':[],'__name__':'__main__','__file__':sys.argv[0]}
exec(compile(src,sys.argv[0],'exec'),g)
z=np.load(frozen,allow_pickle=False);c=np.load(consensus,allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
models=g['models'];inc=g['inc'];truth=g['truth'];dev=g['dev'];days=g['days'];venues=g['venues']-1
for name,p in models.items():assert np.max(np.abs(p-c[name]))<2e-6,name
mean=np.mean(list(models.values()),axis=0)
idx=np.flatnonzero(dev);ii=np.arange(len(idx));lp=np.log(mean.clip(1e-15))
def obj(w):
    w=w.reshape(25,6);s=lp[idx]+(w[0]+w[venues[idx]+1])@inc.T
    p=s-logsumexp(s,axis=1,keepdims=True);r=np.exp(p);r[ii,truth[idx]]-=1
    b=r@inc/len(idx);grad=np.zeros_like(w);grad[0]=b.sum(0);np.add.at(grad,venues[idx]+1,b)
    reg=np.full_like(w,.008);reg[0]=.002
    return float(-p[ii,truth[idx]].mean()+np.sum(reg*w*w)),(grad+2*reg*w).ravel()
fit=minimize(obj,np.zeros(150),jac=True,method='L-BFGS-B',options={'maxiter':200})
assert fit.success,fit.message
w=fit.x.reshape(25,6);s=lp+(w[0]+w[venues+1])@inc.T
p=np.exp(s-logsumexp(s,axis=1,keepdims=True))
err=float(np.max(np.abs(p-c['venue_calibrated_mean'])));assert err<2e-6
# Use original X20 definitions, but stop before all rolling fits and reporting.
src20=(root/'conditional_order_calibration_audit.py').read_text()
anchor20="models={'X18_reference':q}"
assert src20.count(anchor20)==1
sys.argv=[str(root/'conditional_order_calibration_audit.py'),frozen,consensus]
h={'__name__':'__main__','__file__':sys.argv[0]}
exec(compile(src20.split(anchor20)[0],sys.argv[0],'exec'),h)
dates=h['dates'];cut=dates.max()+np.timedelta64(1,'D')
mask=(dates<cut)&(dates>=cut-np.timedelta64(60,'D'))&(h['days']>='2026-09-01')
# Fixed snapshot weights for new-date evaluation; do not claim rolling model parity.
wg=h['fit'](mask,False);wv=h['fit'](mask,True)
out=Path('x-frozen-research-state.json')
state={'schema':'X-frozen-research-state-v1','research_only':True,'production_eligible':False,
 'status':'parameters_frozen_live_adapter_not_verified',
 'history_through':str(dates.max()),'next_date':str(cut),'order_fit_n':int(mask.sum()),
 'context_models':dict(zip(('X_recent','X_opponents','X_exhibition','X_combined'),g['frozen_context_params'])),
 'venue_offsets':w.tolist(),'order_60d_global':wg.tolist(),'order_60d_venue':wv.tolist(),
 'context_parity_max_abs':{m:float(np.max(np.abs(a-c[m]))) for m,a in models.items()},
 'venue_parity_max_abs':err,'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ('context_exclusion_audit.py','consensus_exclusion_audit.py','conditional_order_calibration_audit.py')},
 'limitations':['Frozen context and venue probabilities reproduce existing historical artifacts; order weights are final-date snapshot, not live replay parity','Live X feature adapter and 180-day verified opponent history still required','No retrospective race is a prospective test; require actual predeadline immutable timestamp and future result','No production activation or real wagering']}
out.write_text(json.dumps(state,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in state.items() if k not in ('context_models','venue_offsets','order_60d_global','order_60d_venue')}))
