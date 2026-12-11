"""Audit full realized payout contributions; no removal of high payouts or changes to tickets."""
import argparse,collections,gzip,json,random
from pathlib import Path
AXES=("baseline","full_shrunk")
SCOPES=("12_to_8","24_to_8")
BANDS=((0,1000),(1000,3000),(3000,5000),(5000,10000),(10000,20000),(20000,None))
def load(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def summarize(rs,bootstrap=False):
    n=len(rs);hits=sum(x["hit"] for x in rs);paid=sum(x["paid"] for x in rs);stake=800*n
    d=collections.defaultdict(list)
    for r in rs:d[r["day"]].append(r)
    daily=[(len(v),sum(x["paid"] for x in v)) for _,v in sorted(d.items())]
    bands=[]
    for lo,hi in BANDS:
        xs=[x for x in rs if x["hit"] and x["paid"]>=lo and (hi is None or x["paid"]<hi)]
        p=sum(x["paid"] for x in xs)
        bands.append({"payout_min_yen":lo,"payout_max_exclusive_yen":hi,"hits":len(xs),"hits_per_100_races":100*len(xs)/n if n else None,"paid":p,"share_of_total_paid_pct":100*p/paid if paid else None,"roi_contribution_pct_points":100*p/stake if stake else None})
    out={"n":n,"hits":hits,"hit_pct":100*hits/n if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if stake else None,"active_days":len(d),"profitable_days":sum(p>800*k for k,p in daily),"payout_bands":bands,"max_paid":max((x["paid"] for x in rs),default=0)}
    if bootstrap and len(daily)>=10:
        rng=random.Random(20261211);samples=[]
        for _ in range(2000):
            s=[rng.choice(daily) for _ in daily]
            samples.append(100*sum(p for k,p in s)/(800*sum(k for k,p in s)))
        samples.sort();out["descriptive_day_bootstrap_roi_95pct"]=[samples[50],samples[1949]]
    return out
def main(a):
    full=load(a.scope);odds=load(a.odds)
    assert len(full)==13500
    result={"research_only":True,"historical_full_n":13500,"matched_odds_n":283,"full":{},"odds":{},"limitations":["Primary metric includes every actual payout, including high payouts. Payout bands describe outcomes after the race, never a pre-race selection rule.","All fixed historical tickets, no odds-based change to picks. Full cohort and timestamped odds cohort are separate. Odds estimates uncalibrated, only four days of matched data. Day bootstrap descriptive, not proof of future profitability. No actual purchase or production modification."]}
    for ax in AXES:
        for scope in SCOPES:
            name=ax+"_"+scope
            rs=[{"day":r["day"],"hit":r["variants"][ax][scope]["hit"],"paid":r["variants"][ax][scope]["paid"]} for r in full]
            result["full"][name]={"all":summarize(rs,True),"monthly":{m:summarize([r for r in rs if r["day"].startswith(m)]) for m in sorted({r["day"][:7] for r in rs})}}
            xs=odds[name];assert len(xs)==283
            bands=[(None,.8),(.8,1),(1,1.2),(1.2,None)]
            result["odds"][name]={"all":summarize(xs),"estimate_bands":[{"lower":lo,"upper":hi,**summarize([r for r in xs if (lo is None or r["estimate"]>=lo) and (hi is None or r["estimate"]<hi)])} for lo,hi in bands]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"full":{k:{m:v["all"][m] for m in ("n","profit","roi")} for k,v in result["full"].items()},"odds_n":283},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("scope","odds","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
