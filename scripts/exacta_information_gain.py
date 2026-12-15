"""Matched-cohort exacta information-gain audit: program -> market -> later market.
No fitting, no production forecasts, fixed five-point descriptive reference."""
import argparse, collections, json, math
from pathlib import Path
from entry_market_reference_audit import choose, fixed_models
from annual_program_gap_cohort import normal_live
from annual_program_reference_audit import accum, summarize
from odds_trajectory_research import load, stamp, outcome, observations, PAIRS

def losses(p,win):
    first=sum(v for k,v in p.items() if k[0]==win[0])
    joint=p[win]
    return -math.log(max(first,1e-15)),-math.log(max(joint/max(first,1e-15),1e-15))

def run(root,days):
    coverage=collections.defaultdict(collections.Counter)
    scores=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    change=collections.defaultdict(collections.Counter)
    for day in days:
        base=root/day
        sch=load(base/"schedule.json")
        if sch.get("date")!=day:continue
        for key,meta in sch.get("races",{}).items():
            scopes=("all","period/early" if day<"2026-12-14" else "period/pilot",f"day/{day}",f"venue/{key[:2]}")
            for s in scopes:coverage[s]["scheduled"]+=1
            try:cut=stamp(f"{day}T{meta['deadline_jst']}:00+09:00")
            except (KeyError,TypeError,ValueError):continue
            raw=load(base/"results"/(key+".json"))
            res=outcome(raw,key,cut)
            if not res or not normal_live(raw,res[0]):continue
            win,yen=res
            for s in scopes:coverage[s]["normal_exacta"]+=1
            e,reason=choose(base,key,cut,raw)
            if not e:continue
            at,src,b=e
            p=fixed_models(b)["lane_national"]
            for s in scopes:coverage[s]["verified_program"]+=1
            obs=observations(base,key,cut)
            pairs=[("early_observed_60plus",f"converted_{m}") for m in (20,15,10,8)]
            # Direct two-leg market compared only where its recorded timing is valid.
            pairs += [("early_observed_60plus",f"direct_{m}") for m in (20,15,10,8)]
            for left,right in pairs:
                if left not in obs or right not in obs:continue
                ta,pa,a=obs[left];tb,pb,b=obs[right]
                if not at<=ta<tb<cut or pa>pb:continue
                label=right
                for s in scopes:
                    coverage[s]["common/"+label]+=1
                    for name,prob in (("program",p),("early",a),("later",b)):
                        c=scores[s][label+"/"+name]
                        accum(c,prob,win,yen)
                        x,y=losses(prob,win)
                        c["first_loss"]+=x;c["second_conditional_loss"]+=y
                    for name,old,new in (("program_to_early",p,a),("early_to_later",a,b)):
                        c=change[s+"/"+label+"/"+name]
                        c["n"]+=1
                        c["winner_probability_increase"]+=int(new[win]>old[win])
                        c["winner_probability_change_sum"]+=new[win]-old[win]
                        c["mean_total_variation_sum"]+=.5*sum(abs(new[k]-old[k]) for k in PAIRS)
    result={}
    for s,q in scores.items():
        result[s]={}
        for m,c in q.items():
            z=summarize(c);n=c["n"]
            z.update(first_logloss=round(c["first_loss"]/n,6),second_conditional_logloss=round(c["second_conditional_loss"]/n,6),
                     all_normal_hit_pct=round(100*c["expected_hits"]/coverage[s]["normal_exacta"],4))
            result[s][m]=z
    return dict(policy="exacta-information-gain-v9",production_eligible=False,coverage={k:dict(v) for k,v in coverage.items()},metrics=result,
                movement={k:dict(n=v["n"],winner_probability_increase_pct=round(100*v["winner_probability_increase"]/v["n"],3),
                    mean_winner_probability_change_pp=round(100*v["winner_probability_change_sum"]/v["n"],4),
                    mean_total_variation=round(v["mean_total_variation_sum"]/v["n"],5)) for k,v in change.items()},
                limitations=["Same race and ordered real capture times for each program/early/later cohort.",
                    "First-place log loss plus second-place conditional log loss equals exacta log loss; lower is better.",
                    "Program capture before earliest stored odds does not prove pre-sale publication.",
                    "Early source is converted trifecta market; target and evaluation are exacta only. Direct later markets separately identified.",
                    "Fixed baseline, no fitted parameters. Missing observations and invalid settlement counted in coverage; no imputation.",
                    "Retrospective comparison; no production use. Five-point virtual metrics use fractional ties."])
if __name__=="__main__":
    q={k:1/30 for k in PAIRS};x,y=losses(q,"1-2")
    assert abs(x-math.log(6))<1e-10 and abs(y-math.log(5))<1e-10
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True);p.add_argument("--days",nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--source-sha",required=True)
    a=p.parse_args()
    r=run(a.root,a.days);r["source_commit"]=a.source_sha
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"coverage":r["coverage"].get("all",{}),"metrics":r["metrics"].get("all",{})},ensure_ascii=False))
