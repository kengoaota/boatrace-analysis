"""Annual historical input coverage, no forecasts or substitution of final quotes."""
import argparse,collections,csv,gzip,json
from pathlib import Path
from axis_odds_expanded import public_quotes,sample_quotes,biyori_quotes,snapshot,key
def readgz(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def main(a):
    with (a.annual/"races.csv").open(newline="") as f:
        keys={(r["day"],int(r["venue"]),int(r["race"])) for r in csv.DictReader(f)}
    assert len(keys)==53796 and min(keys)[0]=="2026-01-01" and max(keys)[0]=="2026-12-12"
    fixed={key(r) for r in readgz(a.fixed)}
    assert len(fixed)==13500
    old=readgz(a.prior)
    oldkeys={key(r) for r in old["full_shrunk_24_to_8"]}
    assert len(oldkeys)==2569
    sources={"public_timestamp":public_quotes(a.public,a.index),"sample_label":sample_quotes(a.sample),"biyori_label":biyori_quotes(a.biyori)}
    months=collections.defaultdict(collections.Counter);totals=collections.Counter();days=collections.defaultdict(collections.Counter)
    for k in sorted(keys):
        flags=collections.Counter(annual=1)
        # Existing saved fixed ticket retrospective rows; not a prospective prediction archive.
        if k in fixed:flags["fixed_historical_rows"]=1
        else:flags["fixed_historical_rows_missing"]=1
        if k in oldkeys:flags["previously_evaluated"]=1
        snap,reason=snapshot(a.live,k)
        if snap:source="live_timestamp"
        else:source=next((n for n,s in sources.items() if k in s),None)
        if source:
            flags["odds_any"]=1;flags[source]=1
            if source.endswith("_timestamp"):flags["odds_timestamp"]=1
            else:flags["odds_label_only"]=1
            if k in fixed:flags["fixed_rows_and_odds"]=1
        else:flags["odds_missing"]=1;flags["missing_"+reason]=1
        if k not in fixed and source:flags["odds_without_fixed_rows"]=1
        months[k[0][:7]].update(flags);days[k[0]].update(flags);totals.update(flags)
    assert totals["annual"]==totals["odds_any"]+totals["odds_missing"]
    assert totals["annual"]==totals["fixed_historical_rows"]+totals["fixed_historical_rows_missing"]
    report={"research_only":True,"range":["2026-01-01","2026-12-12"],"annual_source_run":48981517125,"prior_fixed_run":48792917634,"prior_odds_run":48810941964,"live_sha":a.live_sha,"totals":dict(totals),"monthly":dict(months),"daily":dict(days),"prior_fixed_outside_annual":len(fixed-keys),"prior_evaluated_outside_annual":len(oldkeys-keys),"limitations":["Annual denominator includes all distinct stored race keys, not proof every race has normal verified payout.","Fixed historical rows cover September to December 5 only and are retrospective, not frozen live forecasts. September-fitted probabilities cannot be used for January-August.","Timestamped and source-relative label observations separated. No final quotes substituted. No new forecasts or return estimates; annual profitability cannot be inferred from partial overlap.","This is an annual input and gap audit, not a completed full-year backtest. Existing results and production remain unchanged."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"totals":report["totals"],"monthly":report["monthly"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("annual","fixed","prior","live","public","index","sample","biyori","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--live-sha",required=True)
    main(p.parse_args())
