"""Conditional second-place diagnostics with timestamp-verified stored exhibition.
Historical research only. Actual first is used solely for diagnostic statistics."""
import collections as C
import datetime as dt
import json
import math
from pathlib import Path
import re
from nirentan_annual import git, PAIRS
from nirentan_marginal import blobs, ranked, time
from nirentan_paired_diagnostic import official_results

def order(values):
    return sorted(values,key=lambda t:(-values[t],t))

def preview_index(ref,dates):
    paths=[p for p in git("ls-tree","-r","--name-only",ref,"live").decode().splitlines()
           if re.fullmatch(r"live/2026-12-\d\d/(?:exhibition_live|timed)/\d\d-\d\d/\d{4}(?:-\d\d)?\.json",p)
           and p.split("/")[1] in dates]
    rows={}
    for path,raw in blobs(ref,paths):
        if not isinstance(raw,dict):continue
        day=path.split("/")[1];race=path.split("/")[3]
        x=raw.get("pages",{}).get("beforeinfo",{})
        at=time(x.get("fetched_at"))
        if not at or at.date().isoformat()!=day or x.get("status")!="saved":continue
        try:
            bs=x["preview"]["boats"]
            times={int(b["boat"]):float(b["exhibition_time"]) for b in bs}
            if set(times)!=set(range(1,7)) or not all(math.isfinite(t) and 5<t<9 for t in times.values()):continue
            sts={}
            for b in bs:
                st=str(b.get("exhibition_st_raw",""))
                if re.fullmatch(r"\.\d{2}",st):sts[int(b["boat"])]=float(st)
            rows[(day,race,at)]=(times,sts)
        except (KeyError,ValueError,TypeError):continue
    return rows

def report(c):
    return dict(c,first_pct=100*c["first_hit"]/max(1,c["n"]),
       second_given_first_pct=100*c["both_hit"]/max(1,c["first_hit"]),
       oracle_second_top1_pct=100*c["oracle_second_top1"]/max(1,c["n"]),
       oracle_second_top2_pct=100*c["oracle_second_top2"]/max(1,c["n"]),
       independent_second_pct=100*c["oracle_independent_top1"]/max(1,c["n"]),
       reversed_pct=100*c["reversed"]/max(1,c["n"]))

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live","origin/research-independent-live")]
    paths=[p for p in git("ls-tree","-r","--name-only",refs[-1]).decode().splitlines()
      if re.fullmatch(r"2026-12-\d\d/(?:predictions|x20_predictions)/\d\d-\d\d/\d{4}/[^/]+\.json",p)]
    dates=sorted({p.split("/")[0] for p in paths})
    official,offbad=official_results(refs,dates)
    previews=preview_index(refs[2],dates)
    best={};bad=C.Counter()
    for path,x in blobs(refs[-1],paths):
        day,kind,key,slot,file=path.split("/")
        if not isinstance(x,dict) or x.get("key")!=key or x.get("status")!="saved":continue
        cut=time(x.get("cutoff"));calc=time(x.get("calculated_at"))
        if not cut or not calc or calc>cut-dt.timedelta(minutes=10) or cut.date().isoformat()!=day or cut.strftime("%H%M")!=slot:continue
        inputs=[time(x.get(k)) for k in ("entry_fetched_at","exhibition_fetched_at","g_calculated_at") if x.get(k)]
        if any(t is None or t>calc for t in inputs):continue
        a=ranked(x)
        if a is None:bad["probabilities"]+=1;continue
        rk=(day,tuple(map(int,key.split("-"))))
        if rk not in official:bad["official"]+=1;continue
        model=str(x.get("model") or file[:-5]);k=(model,rk)
        if k not in best or calc>best[k][0]:
            best[k]=(calc,a[1],time(x.get("exhibition_fetched_at")))
    stats=C.defaultdict(C.Counter);lane=C.defaultdict(C.Counter)
    comparisons=C.defaultdict(C.Counter);ex=C.defaultdict(C.Counter)
    for (m,rk),(calc,p,at) in sorted(best.items()):
        day,(v,r)=rk;t,y2,y3=official[rk];a,b=t[:2]
        first={i:sum(p[i,j] for j in range(1,7) if i!=j) for i in range(1,7)}
        second={j:sum(p[i,j] for i in range(1,7) if i!=j) for j in range(1,7)}
        joint=order(p); head=order(first)[0]
        conditional=order({j:p[a,j] for j in range(1,7) if j!=a})
        ind=order({j:second[j] for j in range(1,7) if j!=a})
        # Actual first is used only for oracle diagnostics, never for scored predictions.
        for c in (stats[m],lane[(m,a)]):
            c["n"]+=1;c["first_hit"]+=int(joint[0][0]==a);c["both_hit"]+=int(joint[0]==(a,b))
            c["reversed"]+=int(joint[0]==(b,a))
            c["oracle_second_top1"]+=int(conditional[0]==b)
            c["oracle_second_top2"]+=int(b in conditional[:2])
            c["oracle_independent_top1"]+=int(ind[0]==b)
            c["first_marginal_hit"]+=int(head==a)
        # Fixed, non-fitted alternatives for diagnostic comparison. No live selection.
        factor=order({(i,j):first[i]*second[j]/max(1-second[i],1e-15) for i,j in PAIRS})
        head_first=[(head,j) for j in order({j:p[head,j] for j in range(1,7) if j!=head})]
        head_first+= [x for x in joint if x not in head_first]
        for name,ranking in (("joint",joint),("independent_positions",factor),("first_marginal_then_conditional",head_first)):
            for k in (1,2,3,5,8):
                c=comparisons[m,name,k];hit=(a,b) in ranking[:k]
                c.update(n=1,points=k,hits=int(hit),paid=y2*int(hit))
        # Strict exact match to the recorded exhibition input; no later preview substitution.
        preview=previews.get((day,f"{v:02}-{r:02}",at))
        if not preview or at>calc:continue
        ts,sts=preview
        c=ex[m];c["matched"]+=1
        rank=sorted((i for i in ts if i!=a),key=lambda i:(ts[i],i))
        c["actual_second_exhibition_top1"]+=int(b==rank[0])
        c["actual_second_exhibition_top2"]+=int(b in rank[:2])
        c["oracle_second_top1"]+=int(conditional[0]==b)
        c["oracle_second_top2"]+=int(b in conditional[:2])
        c["conditional_wrong_exhibition_faster_actual"]+=int(conditional[0]!=b and ts[b]<ts[conditional[0]])
        c["conditional_wrong"]+=int(conditional[0]!=b)
        if len(sts)==6:
            st=sorted((i for i in sts if i!=a),key=lambda i:(sts[i],i))
            c["st_complete"]+=1;c["actual_second_st_top1"]+=int(b==st[0]);c["actual_second_st_top2"]+=int(b in st[:2])
    res=dict(research_only=True,production_eligible=False,dates=dates,source_sha=refs,official_rejected=offbad,
      rejected=dict(bad),models={m:report(c) for m,c in stats.items()},
      by_actual_first={f"{m}/{i}":report(c) for (m,i),c in lane.items()},exhibition={m:dict(c) for m,c in ex.items()},
      comparisons={},limitations=["Actual first is an oracle diagnostic only; scored alternatives use no result inputs.",
       "Exact recorded exhibition timestamp only; unmatched observations excluded from exhibition analysis.",
       "Short December interval; fixed alternative rankings descriptive, no production promotion."])
    for (m,name,k),c in comparisons.items():
        res["comparisons"][f"{m}/{name}/{k}"]=dict(c,hit_pct=100*c["hits"]/c["n"],roi=c["paid"]/c["points"],profit=c["paid"]-100*c["points"])
    Path("nirentan_second_diagnostic.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
    print("SECOND_SUMMARY",json.dumps({"dates":dates,"models":len(stats),"records":len(best),"matched_preview_keys":len(previews)}),flush=True)
    for m in sorted(stats):
        print("SECOND_MODEL",m,json.dumps(res["models"][m]),flush=True)
    for m in stats:
        if "X20" in m:
            print("X20_EXHIBITION",json.dumps(res["exhibition"].get(m,{})),flush=True)
            print("X20_LANES",json.dumps({k:v for k,v in res["by_actual_first"].items() if k.startswith(m+"/")}),flush=True)
            print("X20_COMPARE",json.dumps({k:v for k,v in res["comparisons"].items() if k.startswith(m+"/")}),flush=True)
if __name__=="__main__":main()
