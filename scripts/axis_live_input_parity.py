"""Independent research input adapter parity and saved pre-cutoff input coverage audit.
Does not generate future forecasts or publish to the production branch."""
import argparse,collections,hashlib,json,sqlite3
from pathlib import Path
from datetime import date,datetime
import numpy as np
from scipy.special import logsumexp
from axis_rider_pair_replay import MODELS as XMODELS,INC,EVENT,PAIRS,pair_features,historical_features,pair_predict,choose_axis
from axis_confidence_replay import MODELS,readgz,key
from axis_frozen_state_export import sha

LANES=set(range(1,7))
class History:
    """Input records must have independently verified six matching registrations/finishes."""
    def __init__(self):
        self.h=collections.defaultdict(collections.deque)
        self.p=collections.defaultdict(collections.deque)
        self.v=collections.defaultdict(collections.deque)
        self.last=None
    def add(self,k,boats):
        d,v,r=k;t=date.fromisoformat(d).toordinal()
        assert self.last is None or d>=self.last
        self.last=d
        assert set(boats)==LANES and {f for reg,f in boats.values()}==LANES and len({reg for reg,f in boats.values()})==6
        for l,(reg,f) in boats.items():self.h[reg].append((t,l,v,int(f<=3)))
        for l,m in PAIRS:
            reg,other=boats[l][0],boats[m][0];hit=int(boats[l][1]<=3 and boats[m][1]<=3)
            self.p[tuple(sorted((reg,other)))].append((t,hit,(l,m),reg<other))
            self.v[v,l,m].append((t,hit))
    def features(self,d,v,regs):
        assert self.last is None or self.last<d
        assert set(regs)==LANES and len(set(regs.values()))==6 and min(regs.values())>0
        t=date.fromisoformat(d).toordinal()
        def recent(q,w):return [x for x in q if t-w<=x[0]<t]
        def rate(xs,fn,prior,n0):return (sum(fn(x) for x in xs)+prior*n0)/(len(xs)+n0)
        rider={}
        for l in LANES:
            h=self.h[regs[l]]
            while h and h[0][0]<t-180:h.popleft()
            a=[rate(recent(h,w),lambda x:x[3],.5,12) for w in (14,30,90,180)]
            h0=recent(h,180);course=[x for x in h0 if x[1]==l];venue=[x for x in h0 if x[2]==v]
            a += [rate(course,lambda x:x[3],.5,12),rate(venue,lambda x:x[3],.5,12),np.log1p(len(course))/5,np.log1p(len(venue))/5]
            rider[l]=np.asarray(a)
        result=np.zeros((15,32),np.float32)
        for j,(l,m) in enumerate(PAIRS):
            a,b=rider[l],rider[m]
            h=self.p[tuple(sorted((regs[l],regs[m])))];vq=self.v[v,l,m]
            while h and h[0][0]<t-180:h.popleft()
            while vq and vq[0][0]<t-180:vq.popleft()
            rv=np.r_[a+b,np.minimum(a,b),np.abs(a[:4]-b[:4])]
            pv=[]
            for w in (30,90,180):
                hs=recent(h,w);pv += [rate(hs,lambda x:x[1],.2,15),np.log1p(len(hs))/4]
            same=[x for x in h if x[2]==(l,m) and x[3]==(regs[l]<regs[m])]
            pv += [rate(same,lambda x:x[1],.2,15),np.log1p(len(same))/4,rate(vq,lambda x:x[1],.2,20),np.log1p(len(vq))/6,rate(h,lambda x:x[1],.2,15)-a[2]*b[2],1.]
            result[j]=np.r_[rv,pv]
        assert np.isfinite(result).all()
        return result

def stamp(s):
    d=datetime.fromisoformat(s)
    if d.tzinfo is None:raise ValueError("timezone missing")
    return d
def read(p):return json.loads(p.read_text())
def audit_live(root,live):
    out={}
    for day in sorted(root.glob("2026-*")):
        d=day.name
        sch=live/d/"schedule.json"
        if not sch.exists():continue
        counts=collections.Counter();methods=collections.Counter();hist=collections.Counter()
        for k,r in read(sch).get("races",{}).items():
            counts["scheduled"]+=1
            try:cut=stamp(f"{d}T{r['deadline_jst']}:00+09:00")
            except (ValueError,KeyError,TypeError):counts["missing_cutoff"]+=1;continue
            rev=cut.strftime("%H%M");p=day/"predictions"/k/rev
            valid=[]
            for name in MODELS:
                try:
                    q=read(p/(name+".json"));t=stamp(q["calculated_at"]);e=stamp(q["entry_fetched_at"])
                    x=stamp(q["exhibition_fetched_at"]) if q.get("exhibition_fetched_at") else e
                    prob=np.asarray(q["probabilities"],float)
                    assert q["key"]==k and q["model"]==name and q["status"]=="saved" and q["odds_used"] is False and q["virtual_only"] is True
                    assert stamp(q["cutoff"])==cut and max(e,x)<=t<cut and prob.shape==(120,) and np.isfinite(prob).all() and (prob>=0).all() and np.isclose(prob.sum(),1)
                    methods[name]+=1;valid.append(q)
                except (OSError,KeyError,TypeError,ValueError,AssertionError):pass
            if len(valid)==len(MODELS):
                counts["six_structural_valid"]+=1
                if all(x.get("history_status") in ("verified_prior_day","not_required") for x in valid):counts["six_verified_history_status"]+=1
                else:counts["six_coverage_limited"]+=1
                # Stored policy and source SHA are provenance, not proof of exact historical weight parity.
                for q in valid:hist[q.get("history_status","missing")]+=1
            if (day/"x20_predictions"/k/rev/"X20_60d_venue_frozen.json").exists():counts["x20_file_present"]+=1
        out[d]={"counts":dict(counts),"method_counts":dict(methods),"history_status":dict(hist)}
    return out
def main(a):
    params=np.load(a.params,allow_pickle=False);frozen=read(a.frozen_report)
    assert sha(a.params)==frozen["parameter_sha256"]
    assert sha(a.db)==frozen["source_sha256"]["db"] and sha(a.consensus)==frozen["source_sha256"]["consensus"] and sha(a.independent)==frozen["source_sha256"]["independent"] and sha(a.axes)==frozen["source_sha256"]["saved_axes"]
    z=np.load(a.consensus,allow_pickle=False);g=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z["keys"],g["keys"])
    keys=[(str(d),int(v),int(r)) for d,v,r in z["keys"]];ix={k:i for i,k in enumerate(keys)}
    rows=[r for r in readgz(a.axes) if "2026-12-01"<=r["day"]<="2026-12-05"];assert len(rows)==691
    E=collections.defaultdict(dict);F=collections.defaultdict(dict);bad=set()
    def put(rows,k,l,val):
        if l in rows[k] and rows[k][l]!=val:bad.add(k)
        rows[k][l]=val
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:put(E,(d,int(v),int(r)),int(l),int(reg))
            except (ValueError,TypeError):pass
        for d,v,r,l,reg,f in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:put(F,(d,int(v),int(r)),int(l),(int(reg),int(f)))
            except (ValueError,TypeError):pass
        reference,_=historical_features(db,[key(r) for r in rows])
    history=sorted((k,b) for k,b in F.items() if k not in bad and set(b)==set(E[k])==LANES and len(set(E[k].values()))==6 and min(E[k].values())>0 and {f for reg,f in b.values()}==LANES and all(b[l][0]==E[k][l] for l in LANES))
    state=History();h=0;maxdiff=0.;axis_matches=0;feature_matches=0
    indices=np.asarray([ix[key(r)] for r in rows]);zs={m:z[m][indices] for m in XMODELS};gs={"t_"+m:g["t_"+m][indices] for m in MODELS}
    feature=pair_features(zs,gs);p=np.mean([zs[m].astype(float) for m in XMODELS],axis=0);p/=p.sum(1,keepdims=True)
    for j,r in enumerate(rows):
        k=key(r);d,v,_=k
        while h<len(history) and history[h][0][0]<d:state.add(*history[h]);h+=1
        assert k not in bad
        x=state.features(d,v,E[k]);maxdiff=max(maxdiff,float(np.max(np.abs(x-reference[j]))));feature_matches+=int(np.array_equal(x,reference[j]))
        logp=np.log(p[j].clip(1e-15));w=params["exclusion_offsets"];s=logp+(w[0]+w[v])@INC.T
        q=np.exp(s-logsumexp(s));x45=np.concatenate([feature[j],x],axis=1)[None,:,:]
        fit=(params["pair_weights"],params["pair_feature_mean"],params["pair_feature_scale"])
        pp=.5*pair_predict(x45,np.asarray([v]),fit,True)[0]+.5*(q@EVENT)
        axis_matches+=int(choose_axis(pp)==tuple(r["variants"]["full_shrunk"]["axis"]))
    assert feature_matches==axis_matches==691 and maxdiff==0
    live=audit_live(a.saved,a.live)
    report={"research_only":True,"status":"historical_history_adapter_parity_passed_live_version_gate_pending","replay_n":691,"identical_32_history_features":feature_matches,"combined_feature_dimension":45,"axis_matches":axis_matches,"max_abs_history_feature_difference":maxdiff,"saved_input_audit":live,"limitations":["No new race probabilities produced. Stored pre-cutoff timestamp checks are structural, not authentication of the exact historical model versions or training histories. X-family component output is not yet stored independently by existing live bridge. Exact historical state requires prior-day identity-verified results and matching model-state SHA. No production changes or actual wagers."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("consensus","independent","db","axes","params","frozen_report","saved","live","out"):p.add_argument("--"+k.replace("_","-"),dest=k,type=Path,required=True)
    main(p.parse_args())
