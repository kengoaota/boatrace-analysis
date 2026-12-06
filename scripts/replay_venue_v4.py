"""Venue V4 research, chronological probability comparison only.
Untimed odds are an explicitly separate sensitivity analysis.
"""
import argparse,json
from collections import defaultdict,deque,Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scripts.replay_untimed_odds import snapshots, START, END, EXCLUDE, SOURCE_COMMIT
from scripts.replay_three_models import Research,program,results,text,COMBOS,KEYS,TKEYS,VENUES
from itertools import permutations

ORDER=list(permutations(range(1,7),3))
GROUP=np.array([COMBOS.index(tuple(sorted(x))) for x in ORDER])
assert ["-".join(map(str,x)) for x in ORDER]==list(TKEYS)
METHODS=("global","venue","blend","recent","ensemble","fixed123","venue_v4")
ODDS_METHODS=("market","blend_market","venue_v4_market")
EVAL=date(2026,10,1)
DEV=date(2026,7,1)
def norm(x):
    x=np.maximum(np.asarray(x,float),1e-12)
    return x/x.sum()
def summary():
    return {"n":0,"hits":0,"paid":0,"loss_sum":0.,"brier_sum":0.,"profit":0,"peak":0,"max_drawdown":0,"max_payout":0}
def add(s,q,y,paid):
    j=int(np.argmax(q));hit=j==y;ret=int(paid) if hit else 0
    s["n"]+=1;s["hits"]+=int(hit);s["paid"]+=ret
    s["loss_sum"]-=float(np.log(max(q[y],1e-12)))
    s["brier_sum"]+=float(np.dot(q,q)-2*q[y]+1)
    s["profit"]+=ret-100;s["peak"]=max(s["peak"],s["profit"])
    s["max_drawdown"]=max(s["max_drawdown"],s["peak"]-s["profit"])
    s["max_payout"]=max(s["max_payout"],ret)
def finish(s):
    n=s["n"]
    return {"races":n,"hits":s["hits"],"hit_rate_percent":100*s["hits"]/n,"stake":100*n,
            "paid":s["paid"],"profit":s["profit"],"roi_percent":s["paid"]/n,
            "roi_without_largest_payout":(s["paid"]-s["max_payout"])/n,
            "log_loss":s["loss_sum"]/n,"brier":s["brier_sum"]/n,"max_drawdown":s["max_drawdown"]}
def fixed_dist(q):
    # Keep the probability distribution honest; fixed pick is handled separately.
    return q
def prior_weights(history,d):
    # Only earlier settled days. Four windows, shrink to equal prior.
    logits=np.zeros(5)
    for window,w in ((7,.1),(14,.2),(28,.3),(56,.4)):
        rows=[(n,x) for day,n,x in history if d-timedelta(days=window)<=day<d]
        n=sum(z[0] for z in rows)
        loss=np.sum([z[1] for z in rows],axis=0) if rows else np.zeros(5)
        logits-=w*8*(loss-loss.mean())/(n+100)
    return norm(np.exp(logits-logits.max()))
def record(s,q,y,payout,pick=None):
    if pick is None:add(s,q,y,payout);return
    # Baseline fixed 123: same log-loss distribution, fixed decision only.
    j=int(np.argmax(q));add(s,q,y,payout)
    old=int(j==y);new=int(pick==y);delta=(new-old)*int(payout)
    s["hits"]+=new-old;s["paid"]+=delta;s["profit"]+=delta
    # Drawdown for fixed baseline is maintained separately in the caller instead.
def main(a):
    state=Research();stats=defaultdict(summary);coverage=Counter();missing=[]
    freq=np.zeros((24,120));global_freq=np.zeros(120);recent=defaultdict(deque)
    hist=defaultdict(deque)
    for di in range((END-START).days+1):
        d=START+timedelta(days=di);bp=a.raw/str(d)/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
        if not bp.is_file() or not kp.is_file():missing.append(str(d));continue
        pp=program(text(bp));out=results(text(kp))
        ee=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not ee:continue
        f=state.predict(ee,d,details=True);Q=f[2]
        snaps=snapshots(a.odds,d) if d not in EXCLUDE else {}
        weights={(v,k):prior_weights(hist[v,k],d) for v in range(1,25) for k in ("3f","3t")}
        loss=defaultdict(lambda:np.zeros(5));count=Counter();pending=[]
        for i,(v,r,b) in enumerate(ee):
            base=Q[i];q3=np.stack([*base,base.mean(0)])
            # Conditional ordering given the unordered triple, with shrinkage to
            # global frequencies. No same-day results enter this distribution.
            g=global_freq+10
            local=freq[v-1]+30*g/np.bincount(GROUP,weights=g,minlength=20)[GROUP]
            conditional=local/np.bincount(GROUP,weights=local,minlength=20)[GROUP]
            qord=q3[:,GROUP]*conditional
            distributions={"3f":q3,"3t":qord}
            snap=snaps.get((v,r))
            lanes,pay,_=out.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values() if isinstance(x[1],int)}!=set(range(1,7)):continue
            p3=pay.get("３連複",{});pt=pay.get("３連単",{})
            if len(p3)!=1 or len(pt)!=1:continue
            c3=next(iter(p3));ct=next(iter(pt))
            if c3 not in COMBOS or ct not in ORDER or min(next(iter(p3.values())),next(iter(pt.values())))<70 or tuple(sorted(ct))!=c3:continue
            ys={"3f":COMBOS.index(c3),"3t":ORDER.index(ct)}
            payouts={"3f":next(iter(p3.values())),"3t":next(iter(pt.values()))}
            pending.append((v,ys["3t"]));coverage["normal_settled"]+=1
            if snap is not None:coverage["paired_untimed_settled"]+=1
            for k,qs in distributions.items():
                y=ys[k];payout=payouts[k]
                loss[v,k]-=np.log(np.maximum(qs[:,y],1e-12));count[v,k]+=1
                v4=weights[v,k]@qs
                ds=dict(zip(METHODS[:5],qs));ds["venue_v4"]=v4
                # 123 uses a deterministic distribution only for the fixed benchmark.
                fixed=np.full(len(v4),1e-12);fixed[0]=1;ds["fixed123"]=norm(fixed)
                if d<DEV:continue
                period="evaluation" if d>=EVAL else "development"
                scopes=(period,"month:"+str(d)[:7],"venue:"+str(v)+":"+period)
                for scope in scopes:
                    for m,q in ds.items():add(stats["no_odds",scope,k,m],q,y,payout)
                if snap is not None:
                    market=norm(1/snap[0 if k=="3f" else 1])
                    ods={**ds,"market":market,"blend_market":norm((qs[2]+market)/2),
                         "venue_v4_market":norm((v4+market)/2)}
                    for scope in scopes:
                        for m,q in ods.items():add(stats["untimed_reference",scope,k,m],q,y,payout)
        for key,n in count.items():
            hist[key].append((d,n,loss[key]))
            while hist[key] and hist[key][0][0]<d-timedelta(days=56):hist[key].popleft()
        for v,y in pending:freq[v-1,y]+=1;global_freq[y]+=1
        state.learn(d,ee,f,out)
        if di%30==0:print(str(d),dict(coverage),flush=True)
    report={"status":"research_only","period":[str(START),str(END)],"development_from":str(DEV),
            "evaluation_from":str(EVAL),"coverage":dict(coverage),"missing_official_days":missing,
            "source_commit":SOURCE_COMMIT,"excluded_odds_dates":sorted(map(str,EXCLUDE)),
            "policy":"Daily prior-day learning; venue adaptive weights based on prior log loss only; fixed weights and windows specified before replay. Same-race comparison within each dataset. Untimed prices cannot validate preclose forecasts. Previously viewed historical evaluation; independent future verification required. Fixed123 log loss is a deterministic benchmark, not calibrated probabilities.",
            "results":{}}
    for (dataset,scope,k,m),s in sorted(stats.items()):
        report["results"].setdefault(dataset,{}).setdefault(scope,{}).setdefault(k,{})[m]=finish(s)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"coverage":report["coverage"],"evaluation":{k:v.get("evaluation") for k,v in report["results"].items()}},ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","odds","output"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
