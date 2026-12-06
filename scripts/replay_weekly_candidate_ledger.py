"""Historical-only adapter to the original weekly selector; no live writes."""
import argparse,gzip,hashlib,json,sys
from collections import Counter,defaultdict
from datetime import date,timedelta
from pathlib import Path

def load(path,coverage,selector):
    meta=json.loads(coverage.read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["ledger_sha256"]
    rules={selector.rule_key(*x) for x in selector.RULES}
    rows=[];seen=set();counts=Counter();total=0
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            x=json.loads(line);k=(x["date"],x["venue"],x["race"])
            assert k not in seen
            seen.add(k);counts[x["status"]]+=1
            c=x["candidates"];total+=len(c)
            if x["status"]!="computed":
                assert not c
                continue
            assert set(c)==rules and x["provenance"]=="retrospective_archive_replay"
            assert x["date"]>="2026-08-08" and 540<=x["seconds_before_cutoff"]<=720
            if x["settlement"]!="settled":continue
            # A reference-only choice is never counted as a passed rule.
            choices={}
            for rule,y in c.items():
                assert y["passed"]!=y["reference_only"]
                assert y["virtual_stake"]==(100 if y["passed"] else 0)
                assert y["virtual_paid"]==(x["payout"] if y["passed"] and y["combination"]==x["winner"] else 0)
                choices[rule]={"combination":y["combination"]} if y["passed"] else None
            rows.append(dict(date=x["date"],venue=x["venue"],race=x["race"],winner=x["winner"],payout=x["payout"],candidates=choices))
    assert len(seen)==meta["rows"] and dict(counts)==meta["coverage"] and total==meta["candidate_count"]
    assert len(rows)==meta["settled_computed"]
    return sorted(rows,key=lambda r:(r["date"],r["venue"],r["race"])),meta

def metric(paid):
    n=len(paid);s=sum(paid)
    return dict(n=n,hits=sum(p>0 for p in paid),virtual_stake=100*n,virtual_paid=s,roi_percent=s/n if n else None,
                roi_without_largest_percent=(s-max(paid))/n if n else None)

def replay(rows,selector,first,last):
    weeks=[];monthly=defaultdict(list);venues=defaultdict(list);all_paid=[];fixed=[];paired=[];paired_fixed=[];records=[]
    start=selector.week_start(first)
    while start<=last:
        # Freeze the policy before the week; the selector receives no later rows.
        prior=[r for r in rows if date.fromisoformat(r["date"])<start]
        plan=selector.select(prior,start)
        assert plan==selector.select(rows,start)
        assert plan["prior_through"]<str(start)
        week_rows=[r for r in rows if max(first,start)<=date.fromisoformat(r["date"])<=min(last,start+timedelta(days=6))]
        paid=[];base_paid=[];both=[];both_fixed=[]
        for r in week_rows:
            rule=plan["venues"][str(r["venue"])]["rule"]
            a=r["candidates"].get(rule);b=r["candidates"].get("global:15:0.9")
            def value(c):return r["payout"] if c["combination"]==r["winner"] else 0
            if b is not None:base_paid.append(value(b))
            if a is not None:
                p=value(a);paid.append(p);monthly[r["date"][:7]].append(p);venues[str(r["venue"])].append(p)
                records.append(dict(date=r["date"],venue=r["venue"],race=r["race"],week_start=str(start),rule=rule,
                                    combination=a["combination"],winner=r["winner"],virtual_paid=p))
                if b is not None:both.append(p);both_fixed.append(value(b))
        weeks.append(dict(week_start=str(start),week_end=str(min(last,start+timedelta(days=6))),prior_through=plan["prior_through"],
                          settled_prior_races=plan["settled_races"],evaluation_races=len(week_rows),
                          selected_venues=sum(bool(x["rule"]) for x in plan["venues"].values()),
                          weekly=metric(paid),fixed_reference=metric(base_paid),
                          same_race_weekly=metric(both),same_race_fixed=metric(both_fixed),venue_plan=plan["venues"]))
        all_paid.extend(paid);fixed.extend(base_paid);paired.extend(both);paired_fixed.extend(both_fixed)
        start+=timedelta(days=7)
    return dict(weeks=weeks,weekly=metric(all_paid),fixed_reference=metric(fixed),same_race_weekly=metric(paired),same_race_fixed=metric(paired_fixed),
                monthly={k:metric(v) for k,v in sorted(monthly.items())},venue={k:metric(v) for k,v in sorted(venues.items())},selected_records=records)

def main():
    p=argparse.ArgumentParser()
    for name in ("ledger","coverage","selector-dir","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--selector-commit",required=True);a=p.parse_args()
    sys.path.insert(0,str(a.selector_dir.resolve()))
    import weekly as selector
    rows,meta=load(a.ledger,a.coverage,selector)
    first=date(2026,8,18);last=date.fromisoformat(meta["last"])
    j=replay(rows,selector,first,last)
    j.update(research_only=True,prospective=False,model="quant-v3.0-weekly-venue",selector_commit=a.selector_commit,
             ledger_sha256=meta["ledger_sha256"],settled_input_races=len(rows),first=str(first),last=str(last),
             limitations=["Historical replay only; previously examined evaluation period is not unseen.",
                          "Original weekly selection uses 28 prior days, minimum 25 samples, shrinkage and maximum payout exclusion.",
                          "Missing paired odds stay missing; nonpassing reference candidates excluded.",
                          "Fixed and weekly totals may have different race coverage; use same_race metrics for paired comparison.",
                          "No live plan updates or production promotion."])
    a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:j[k] for k in ("settled_input_races","weekly","fixed_reference","same_race_weekly","same_race_fixed","monthly")},ensure_ascii=False))
if __name__=="__main__":main()
