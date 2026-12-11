"""Retrospective fixed-cohort selective vs full coverage, no new predictions."""
import argparse,collections,gzip,json
from datetime import date,timedelta
from pathlib import Path
AXES=("baseline","full_shrunk")
SCOPES=("12_to_8","24_to_8")
RULES=("all","roi85","roi95","roi100","top6","top12","agreement6","agreement7","top12_agreement6")
def metric(rows,total):
    n=len(rows);hits=sum(x["hit"] for x in rows);paid=sum(x["paid"] for x in rows);stake=800*n
    return {"eligible":total,"n":n,"skipped":total-n,"coverage_pct":100*n/total if total else None,"hits":hits,"hit_pct":100*hits/n if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if stake else None}
def evaluate(src):
    by=collections.defaultdict(list)
    for r in src:by[r["day"]].append(r)
    out=[]
    history=collections.defaultdict(collections.deque)
    for day,rs in sorted(by.items()):
        cutoff=str(date.fromisoformat(day)-timedelta(days=30))
        selectors={}
        for ax in AXES:
            for scope in SCOPES:
                ratios={}
                for v in range(1,25):
                    h=history[ax,scope,v]
                    while h and h[0][0]<cutoff:h.popleft()
                    if len(h)>=50:ratios[v]=100*sum(x[1] for x in h)/(800*len(h))
                ranking=sorted(ratios,key=lambda v:(-ratios[v],v))
                selectors[ax,scope]=(ratios,set(ranking[:6]),set(ranking[:12]))
        for r in rs:
            if day<"2026-10-01":continue
            v=int(r["venue"]);x={"day":day,"venue":v,"race":r["race"],"groups":{}}
            for ax in AXES:
                for scope in SCOPES:
                    val=r["variants"][ax][scope]
                    ratio,t6,t12=selectors[ax,scope]
                    agreement=len(set(r["variants"]["baseline"][scope]["tickets"])&set(r["variants"]["full_shrunk"][scope]["tickets"]))
                    rr=ratio.get(v,-1)
                    flags={"all":True,"roi85":rr>=85,"roi95":rr>=95,"roi100":rr>=100,"top6":v in t6,"top12":v in t12,"agreement6":agreement>=6,"agreement7":agreement>=7,"top12_agreement6":v in t12 and agreement>=6}
                    x["groups"][ax+"_"+scope]={"hit":val["hit"],"paid":val["paid"],"eligible":flags}
            out.append(x)
        # All settled races, including unselected ones, contribute to future history.
        for r in rs:
            for ax in AXES:
                for scope in SCOPES:
                    history[ax,scope,int(r["venue"])].append((day,r["variants"][ax][scope]["paid"]))
    return out
def summarize(rows):
    return {ax+"_"+scope:{rule:metric([r["groups"][ax+"_"+scope] for r in rows if r["groups"][ax+"_"+scope]["eligible"][rule]],len(rows)) for rule in RULES} for ax in AXES for scope in SCOPES}
def main(a):
    with gzip.open(a.rows,"rt",encoding="utf8") as f:src=json.load(f)
    assert len(src)==13500
    rows=evaluate(src)
    assert len(rows)==9193
    dev=[r for r in rows if r["day"]<"2026-11-01"];hold=[r for r in rows if r["day"]>="2026-11-01"]
    ds=summarize(dev);hs=summarize(hold)
    # No selection based on evaluation data: choose by development net profit,
    # subject to >=25% coverage, and disclose all variants separately.
    chosen={}
    for group,v in ds.items():
        eligible=[k for k in RULES if v[k]["coverage_pct"]>=25]
        chosen[group]=max(eligible,key=lambda k:(v[k]["profit"],v[k]["n"]))
    report={"research_only":True,"retrospective":True,"source_run":48792917634,"source_n":len(src),"evaluation_n":len(rows),"warmup":"2026-09-01 through 2026-09-30","evaluation_range":[rows[0]["day"],rows[-1]["day"]],"all":summarize(rows),"monthly":{m:summarize([r for r in rows if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rows})},"development":ds,"holdout":hs,"development_selected":chosen,"limitations":["Selection only, same saved 8-ticket predictions. September warm-up; October development; November through December 5 evaluation. Prior 30 calendar days ending yesterday, minimum 50 settled races per venue. Insufficient history means not selected under venue rules.","Agreement uses saved pre-race ticket overlap only; no result or payout from current date. No odds, real wagers, or production change. Previously inspected historical reference, not prospective; no guarantee of profitability. Lower total loss can reflect less exposure, not positive edge."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,separators=(",",":"))
    print(json.dumps({"evaluation_n":len(rows),"all":report["all"],"development_selected":chosen},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("rows","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
