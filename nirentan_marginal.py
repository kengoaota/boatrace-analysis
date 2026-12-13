"""Paired research-only two-order probability replay on existing forecasts."""
import collections as C
import datetime as dt
import itertools
import json
import math
import re
import subprocess
from pathlib import Path
from nirentan_annual import PAIRS, TRIPLES, collect, git, metric, score, finish, pair

def time(x):
    try:
        t=dt.datetime.fromisoformat(x)
        return t if t.tzinfo else None
    except (TypeError, ValueError):
        return None

def blobs(ref, paths):
    p=subprocess.Popen(["git","cat-file","--batch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for path in paths:
            p.stdin.write((ref+":"+path+"\n").encode());p.stdin.flush()
            h=p.stdout.readline().split()
            if len(h)!=3 or h[1]!=b"blob":
                yield path,None
                continue
            b=p.stdout.read(int(h[2]))
            if p.stdout.read(1)!=b"\n":raise ValueError("git batch framing")
            try:yield path,json.loads(b)
            except (ValueError,UnicodeError):yield path,None
    finally:
        p.stdin.close();p.stdout.close()
        if p.wait()!=0:raise RuntimeError("git cat-file failed")

def ranked(x):
    ps=x.get("probabilities")
    if not isinstance(ps,list) or len(ps)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in ps):
        return None
    if abs(sum(ps)-1)>0.001:return None
    p3=x.get("trifecta","")
    t=tuple(map(int,re.findall("[1-6]",str(p3))))
    if len(t)!=3 or t not in TRIPLES:return None
    if ps[TRIPLES.index(t)]<max(ps)-1e-10:return None
    probs={t:0.0 for t in PAIRS}
    for t3,p in zip(TRIPLES,ps):probs[t3[:2]]+=p
    return sorted(PAIRS,key=lambda t:(-probs[t],t)),probs

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live","origin/research-independent-live")]
    research=refs[-1]
    paths=[p for p in git("ls-tree","-r","--name-only",research).decode().splitlines()
           if re.fullmatch(r"2026-\d\d-\d\d/(?:predictions|x20_predictions)/\d\d-\d\d/\d{4}/[^/]+\.json",p)]
    dates=sorted({p.split("/")[0] for p in paths})
    if not dates:raise ValueError("no probability files")
    days,rows=collect(refs[:2],refs[2],dt.date.fromisoformat(dates[0]),dt.date.fromisoformat(dates[-1]))
    metrics=C.defaultdict(lambda:C.defaultdict(metric)); bad=C.Counter()
    best={}; unique=C.Counter(); labels={}
    for path,x in blobs(research,paths):
        if not isinstance(x,dict):bad["bad_json"]+=1;continue
        day,kind,key,slot,file=path.split("/")
        if x.get("key")!=key:bad["identity"]+=1;continue
        if x.get("status")!="saved":bad["not_saved"]+=1;continue
        cut=time(x.get("cutoff")); calc=time(x.get("calculated_at"))
        if not cut or not calc or calc>cut or cut.date().isoformat()!=day or cut.strftime("%H%M")!=slot:
            bad["timestamp"]+=1;continue
        inputs=[time(x.get(k)) for k in ("entry_fetched_at","exhibition_fetched_at","g_calculated_at") if x.get(k)]
        if any(t is None or t>calc for t in inputs):
            bad["input_timestamp"]+=1;continue
        out=ranked(x)
        if out is None:bad["probability_validation"]+=1;continue
        rank,prob=out
        old=pair(x.get("trifecta"))
        model=str(x.get("model") or file[:-5])
        history=str(x.get("history_status") or "unknown")
        rkey=tuple(map(int,key.split("-")))
        if rkey not in rows.get(day,{}):bad["missing_verified_payout"]+=1;continue
        limits=[("before_deadline_reference",cut)]
        if calc<=cut-dt.timedelta(minutes=10):
            limits.append(("at_least_10min_reference",cut-dt.timedelta(minutes=10)))
        for cohort,limit in limits:
            k=(day,rkey,model,cohort)
            if k in best and best[k][0]>=calc:
                bad["duplicate_older"]+=1;continue
            best[k]=(calc,rank,prob,old,history,cut)
    quality=C.defaultdict(lambda:dict(n=0,changed=0,logloss=0.0,brier=0.0,history=C.Counter()))
    for (day,key,model,cohort),(calc,rank,prob,old,history,cut) in sorted(best.items()):
        win,y=rows[day][key]
        base=cohort+"/"+model
        q=quality[base];q["n"]+=1;q["changed"]+=int(rank[0]!=old)
        q["logloss"]-=math.log(max(prob[win],1e-15))
        q["brier"]+=sum((p-int(t==win))**2 for t,p in prob.items())
        q["history"][history]+=1
        score(metrics,base+"/simple_top1",day,key[0],[old],win,y)
        for n in range(1,31):
            score(metrics,base+f"/marginal_top{n}",day,key[0],rank[:n],win,y)
    result=dict(research_only=True,production_eligible=False,
        input_sha=refs,available_forecast_dates=dates,source_files=len(paths),
        validated_forecast_rows=len(best),rejected=dict(bad),days=days,
        quality={k:dict(v,mean_logloss=v["logloss"]/v["n"],mean_brier=v["brier"]/v["n"]) for k,v in quality.items()},
        models={name:{bucket:finish(m) for bucket,m in bs.items()} for name,bs in metrics.items()},
        limitations=["No annual reconstruction of missing forecasts. Only stored probability vectors.",
        "Cutoff timestamp provenance does not guarantee prospective publication; history coverage limitations remain.",
        "All point counts are descriptive comparisons, no winner-based parameter selection or production promotion.",
        "Normal six-finisher verified payouts only; no two-order odds snapshots."])
    Path("nirentan_marginal.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("available_forecast_dates","source_files","validated_forecast_rows","rejected")},ensure_ascii=False))
    for k,v in quality.items():
        if k.startswith("at_least_10min_reference/"):
            print(k, "n",v["n"],"changed",v["changed"],"simple",result["models"][k+"/simple_top1"]["overall"]["roi"],"marginal",result["models"][k+"/marginal_top1"]["overall"]["roi"])

if __name__=="__main__":
    main()
