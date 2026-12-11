"""Export exact historical December axis coefficients and verify December replay parity.
Research-only prerequisite; does not emit new race predictions."""
import argparse,hashlib,json,sqlite3
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from axis_rider_pair_replay import MODELS as XMODELS,INC,PRESENT,EVENT,PAIRS,pair_features,historical_features,calibration,fit_pair,pair_predict,choose_axis
from axis_confidence_replay import MODELS,readgz,key

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def main(a):
    z=np.load(a.consensus,allow_pickle=False);g=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z["keys"],g["keys"])
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]]
    assert len(keys)==len(set(keys))
    ix={k:i for i,k in enumerate(keys)};days=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
    prior=(days>="2026-08-01")&(days<"2026-12-01");assert prior.sum()>=1000
    target=(days>="2026-12-01")&(days<="2026-12-05")
    # Exact same source distributions, features and fitting functions as the archived full_shrunk axis.
    p=np.mean([z[m].astype(float) for m in XMODELS],axis=0)
    p/=p.sum(1,keepdims=True);logp=np.log(p.clip(1e-15))
    x=pair_features(z,g)
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        hx,coverage=historical_features(db,keys)
    x=np.concatenate([x,hx],axis=2)
    truthset=z["truth"].astype(int);pairtruth=EVENT[truthset]
    w=calibration(logp,venues,truthset,prior)
    fit=fit_pair(x,pairtruth,venues,prior,True)
    ti=np.flatnonzero(target)
    s=logp[ti]+(w[0]+w[venues[ti]])@INC.T
    q=np.exp(s-logsumexp(s,axis=1,keepdims=True))
    pair=.5*pair_predict(x[ti],venues[ti],fit,True)+.5*(q@EVENT)
    replay={keys[i]:choose_axis(pair[j]) for j,i in enumerate(ti)}
    rows=[r for r in readgz(a.axes) if "2026-12-01"<=r["day"]<="2026-12-05"]
    assert len(rows)==691
    matches=sum(tuple(r["variants"]["full_shrunk"]["axis"])==replay[key(r)] for r in rows)
    assert matches==len(rows),f"axis parity {matches}/{len(rows)}"
    # Freeze the separate historical December order calibration exactly.
    ps=[]
    for m in MODELS:
        v=g["t_"+m].astype(float);v/=v.sum(1,keepdims=True);ps.append(v)
    mean=np.mean(ps,axis=0);truth=g["truth3t"].astype(int)
    order_prior=np.flatnonzero(days<"2026-12-01")
    def temp_prob(t):
        v=mean[order_prior].clip(1e-15)**(1/t);return v/v.sum(1,keepdims=True)
    temp=min((.65,.8,1.,1.25,1.5,2.),key=lambda t:-np.log(temp_prob(t)[np.arange(len(order_prior)),truth[order_prior]].clip(1e-15)).mean())
    calibrated=temp_prob(temp);obs=np.bincount(truth[order_prior],minlength=120);expected=calibrated.sum(0)
    global_ratio=(obs+30)/(expected+30);ratios=[]
    for v in range(1,25):
        m=venues[order_prior]==v
        ratios.append((np.bincount(truth[order_prior][m],minlength=120)+30*global_ratio)/(calibrated[m].sum(0)+30))
    a.out.mkdir(parents=True,exist_ok=True)
    params=a.out/"december-frozen-coefficients.npz"
    np.savez_compressed(params,exclusion_offsets=w,pair_weights=fit[0],pair_feature_mean=fit[1],pair_feature_scale=fit[2],order_temperature=np.asarray(temp),order_venue_ratios=np.asarray(ratios))
    report={"research_only":True,"status":"historical_coefficients_exported_live_adapter_not_verified","training_through":str(max(days[prior])),"axis_training_n":int(prior.sum()),"order_training_n":len(order_prior),"december_replay":{"n":len(rows),"axis_matches":matches},"feature_coverage":coverage,"feature_dimension":int(x.shape[2]),"required_x_family":list(XMODELS),"required_order_models":list(MODELS),"parameter_sha256":sha(params),"source_sha256":{"consensus":sha(a.consensus),"independent":sha(a.independent),"db":sha(a.db),"saved_axes":sha(a.axes),"axis_source":sha(Path(__file__).with_name("axis_rider_pair_replay.py"))},"remaining_gates":["Verify each of five historical X-family components has an equivalent live pre-cutoff probability producer; X20 alone is not equivalent.","Implement and parity-test prior-day rider/pair feature state and historical technique/frequency state in the same feature order.","Record versioned inputs and immutable research outputs before race cutoff; verify timestamps and model identifiers; evaluate only subsequently observed results.","No retrospective reconstruction counts as prospective; no production promotion."],"limitations":["Re-exported parameters from historical data. December 1-5 is previously examined data and checks implementation parity only, not independent performance. No new race forecast, actual wagering or production change."]}
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","axes","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
