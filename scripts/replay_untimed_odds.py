"""Untimed snapshot research replay; never a pre-cutoff backtest."""
import argparse, gzip, json
from collections import defaultdict, deque, Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scripts.replay_three_models import (complete, KEYS, TKEYS, V3START,
    v3_candidates, old_ticket, read, Research, Selector, Config, candidates,
    COMBOS, program, results, text, validate, VENUES)
EXCLUDE={date(2026,4,d) for d in range(24,29)}
START=date(2026,1,1)
END=date(2026,12,5)
SOURCE_COMMIT="55a131ea65430e8a515069e824531ad5030262c3"
def snapshots(root,d):
    p=root/(str(d)+".json.gz")
    if not p.is_file():return {}
    z=json.loads(gzip.decompress(p.read_bytes()))
    if z["date"]!=str(d) or z["status"]!="untimed_reference_only":raise ValueError("identity")
    out={}
    for row in z["races"]:
        k=row["venue"],row["race"]
        if k in out:raise ValueError("duplicate")
        for source in ("turnmark","boatraceodds"):
            snap=row["snapshots"].get(source)
            if not snap:continue
            if snap["observed_at"] is not None or snap["precutoff_eligible"]:raise ValueError("unexpected timing")
            a=complete(snap["odds"]["trio"],KEYS)
            b=complete(snap["odds"]["tierce"],TKEYS)
            if a is not None and b is not None:
                out[k]=(a,b,source)
                break
    return out
def normal(b,lanes,pay):
    return (set(lanes)==set(b) and all(lanes[t][0]==b[t][0] for t in b)
        and {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7))
        and len(pay)==1)
def main(args):
    state=Research();selector=Selector(Config());hist=defaultdict(lambda:deque(maxlen=20))
    qh=defaultdict(list);chosen={};agg=defaultdict(Counter);coverage=Counter();missing=[]
    weights=read(args.weights)["weights"]
    def score(d,v,m,hit,paid):
        for scope in ("all","month:"+str(d)[:7],"venue:"+str(v)):
            c=agg[scope,m];c["races"]+=1;c["hits"]+=int(hit);c["stake"]+=100;c["paid"]+=int(paid) if hit else 0
    for i in range((END-START).days+1):
        d=START+timedelta(days=i);bp=args.raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        if not bp.exists() or not kp.exists():missing.append(str(d));continue
        pp=program(text(bp));outcomes=results(text(kp))
        ee=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not ee:continue
        snaps=snapshots(args.odds,d) if d not in EXCLUDE else {}
        coverage["paired_snapshot_program_races"]+=sum((v,r) in snaps for v,r,_ in ee)
        plan=selector.begin(d)
        if d>=V3START and (d-V3START).days%7==0:
            chosen={}
            for v in range(1,25):
                past=[x for dd,x in qh[v] if max(date(2026,8,8),d-timedelta(days=28))<=dd<d]
                keys=set(k for x in past for k in x)
                opts=[]
                for k in keys:
                    ret=[x[k] for x in past if k in x]
                    if len(ret)>=25:
                        s=(100*(sum(ret)-max(ret))+75*35)/(len(ret)+35)
                        if s>=100:opts.append((s,k,len(ret)))
                if opts:chosen[v]=max(opts)[1]
        forecast=state.predict(ee,d,details=True);Q=forecast[2]
        rows=[];pending=[];hp=[]
        for i,(v,r,b) in enumerate(ee):
            snap=snaps.get((v,r))
            # A single untimed market is used only as a scenario input. No odds movement.
            kwargs={"odds10":snap[0]} if snap is not None else {}
            picks=candidates(base=Q[i,0],venue=Q[i,1],recent=Q[i,3],**kwargs)
            # The fixed v0.3 payout adapter requires a time feature; 600 is a
            # hypothetical sensitivity assumption, NOT an observed time.
            pair=(snap[0],snap[1],600,None) if snap is not None else None
            qp=v3_candidates(b,v,hist,pair,weights) if pair is not None and d>=date(2026,8,8) else {}
            old=old_ticket(b,v,hist,pair) if pair is not None and d>=V3START else (None,None)
            lanes,pay,_=outcomes.get((v,r),({}, {},''))
            p=pay.get('３連複',{})
            if not normal(b,lanes,p) or next(iter(p)) not in COMBOS or next(iter(p.values()))<70:continue
            y=COMBOS.index(next(iter(p)));result_key=KEYS[y];payment=next(iter(p.values()))
            rows.append((v,r,picks,y,payment/100))
            if snap is not None:
                coverage["paired_normal_settled_3f"]+=1
                coverage["source_"+snap[2]]+=1
                score(d,v,"3f_fixed123",result_key=="1-2-3",payment)
                score(d,v,"3f_market_favorite",int(np.argmin(snap[0]))==y,payment)
                m,w=plan.get(v,(None,0))
                if m in picks and w>0:score(d,v,"V1_single_untimed_3f",picks[m]==y,payment)
                if old[1]=="対象" and old[0]:score(d,v,"v03_base_assumed_600s_3f",old[0]==result_key,payment)
                if d>=V3START and v in chosen and qp.get(chosen[v],-1)>=0:
                    score(d,v,"V3_untimed_3f",qp[chosen[v]]==y,payment)
                pt=pay.get("３連単",{})
                if len(pt)==1 and next(iter(pt.values()))>=70:
                    key="-".join(map(str,next(iter(pt))))
                    if key in TKEYS:
                        coverage["paired_normal_settled_3t"]+=1
                        score(d,v,"3t_fixed123",key=="1-2-3",next(iter(pt.values())))
                        score(d,v,"3t_market_favorite",TKEYS[int(np.argmin(snap[1]))]==key,next(iter(pt.values())))
            if qp:pending.append((v,{k:payment/100*(j==y) for k,j in qp.items() if j>=0}))
            if d>=date(2026,5,1):
                bb={k:(x[0],'',*x[1:]) for k,x in b.items()}
                if validate(bb,lanes,pay)=='分析対象':
                    for t in b:hp.append(((v,b[t][0]),(t,lanes[t][1],lanes[t][2],lanes[t][3])))
        selector.settle(d,rows)
        if outcomes:state.learn(d,ee,forecast,outcomes)
        for v,x in pending:qh[v].append((d,x))
        for v in qh:qh[v]=[(dd,x) for dd,x in qh[v] if dd>=d-timedelta(days=28)]
        for k,x in hp:hist[k].append(x)
        if i%30==0:print(str(d),dict(coverage),flush=True)
    report={"status":"untimed_scenario_only_not_pre_cutoff_validated","source_commit":SOURCE_COMMIT,
       "period":[str(START),str(END)],"missing_official_days":missing,
       "excluded_odds_dates":sorted(map(str,EXCLUDE)),"coverage":dict(coverage),
       "limitations":["No observation time; possible post-close information; do not use as live validation.",
       "V1 single snapshot through market input only; no movement.",
       "v0.3 base-family only, hypothetical time feature 600 seconds; not formal 8-minute replay.",
       "V3 and v0.3 evaluated from Aug 18, frozen coefficients with historical training overlap possible.",
       "Different method selection sets; 3t favorite and fixed benchmarks only.",
       "Actual official payout used solely for settlement and prior-day learning; no real wagers."],
       "results":{}}
    for (scope,m),c in sorted(agg.items()):
        n=c["stake"];report["results"].setdefault(scope,{})[m]={**c,"profit":c["paid"]-n,"roi_percent":100*c["paid"]/n if n else None}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"coverage":report["coverage"],"all":report["results"].get("all",{})},ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("raw","odds","weights","output"):p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
