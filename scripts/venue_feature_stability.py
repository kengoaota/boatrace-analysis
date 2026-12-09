"""Chronological venue-specific feature stability audit on immutable saved predictions.
No new model fit, no external data, no production changes. All comparisons use same races.
"""
import argparse, bisect, collections, datetime as dt, gzip, json
from pathlib import Path
import numpy as np

BASE="baseline_A"
START=dt.date(2026,4,1)
HOLDOUT=dt.date(2026,10,1)
# Prior venue observations shrink towards the nationwide historical mean.
PRIOR=120
MIN_LOCAL=24
POLICIES=[(w,c) for w,c in [(30,"daily"),(60,"daily"),(90,"daily"),(60,"weekly"),(60,"monthly")]]
OBJECTIVES={"3f_roi":1,"3t_roi":2,"3f_hit":3,"3t_hit":4}

def datestr(d):return d.isoformat()
def cutoff(day,c):
    if c=="daily":return day
    if c=="weekly":return day-dt.timedelta(days=day.weekday())
    return day.replace(day=1)

def output(a):
    n,settled,paidf,paidt,hf,ht,third,two=a.tolist()
    def metric(p,h):
        return {"hits":int(h),"hit_pct":100*h/settled if settled else None,
                "stake":int(100*settled),"paid":int(p),"profit":int(p-100*settled),
                "roi":p/settled if settled else None}
    return {"predicted_n":int(n),"settled_n":int(settled),"unsettled_n":int(n-settled),
            "3f":metric(paidf,hf),"3t":metric(paidt,ht),
            "third_accuracy_pct":100*third/n if n else None,
            "two_plus_pct":100*two/n if n else None}

def rowvec(r):
    a=r["actual"];s=bool(r["settlement_verified"])
    return np.array([1,int(s),r["trio_paid"] if s else 0,r["trifecta_paid"] if s else 0,
          int(s and r["trio_hit"]),int(s and r["trifecta_hit"]),int(r["trifecta"][2]==a[2]),
          int(len(set(r["trio"])&set(a))>=2)],dtype=np.int64)

def main():
    p=argparse.ArgumentParser();p.add_argument("rows",type=Path);p.add_argument("report",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    source=json.loads(a.report.read_text());models=sorted(source["models"]);mi={m:i for i,m in enumerate(models)};b=mi[BASE];groups=collections.defaultdict(dict)
    with gzip.open(a.rows,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line);k=tuple(r["key"]);m=r["model"]
            assert m in mi and m not in groups[k]
            groups[k][m]=r
    assert len(groups)==source["common_feature_predicted_n"]
    days=sorted({dt.date.fromisoformat(k[0]) for k in groups});di={d:i for i,d in enumerate(days)}
    # All stored forecasts, including unverified settlements, stay in the comparison denominator.
    daily=np.zeros((len(days),25,len(models),8),dtype=np.int64)
    for k,rs in sorted(groups.items()):
        assert set(rs)==set(models)
        assert len({tuple(r["actual"]) for r in rs.values()})==1
        assert len({r["settlement_verified"] for r in rs.values()})==1
        i=di[dt.date.fromisoformat(k[0])];v=int(k[1]);assert 1<=v<=24
        for m,r in rs.items():daily[i,v,mi[m]]+=rowvec(r)
    daily[:,0]=daily[:,1:].sum(1)
    assert int(daily[:,0,b,1].sum())==source["models"][BASE]["all"]["settled_n"]
    # Index 0 is nationwide, 1..24 venue. Prefix excludes selection day and all later dates.
    prefix=np.concatenate([np.zeros_like(daily[:1]),daily.cumsum(0)])
    totals={};months={};venues={};picks={};last={};changes=collections.Counter()
    def add(name,i,v,m):
        d=days[i];z=daily[i,v,m]
        if not z[0]:return
        for scope in ("all",*(("oct_dec",) if d>=HOLDOUT else ())):
            totals.setdefault(name,{}).setdefault(scope,np.zeros(8,dtype=np.int64))[:] +=z
        months.setdefault(name,{}).setdefault(datestr(d)[:7],np.zeros(8,dtype=np.int64))[:] +=z
        venues.setdefault(name,{}).setdefault(str(v),np.zeros(8,dtype=np.int64))[:] +=z
        picks.setdefault(name,collections.Counter())[models[m]]+=int(z[0])
        old=last.get((name,v));changes[name]+=int(old is not None and old!=m);last[name,v]=m
    for i,d in enumerate(days):
        if d<START:continue
        for v in range(1,25):
            if not daily[i,v,b,0]:continue
            for m in range(len(models)):add("fixed:"+models[m],i,v,m)
            for w,c in POLICIES:
                cut=cutoff(d,c);hi=bisect.bisect_left(days,cut);lo=bisect.bisect_left(days,cut-dt.timedelta(days=w))
                assert hi<=i
                hist=prefix[hi]-prefix[lo]
                for objective,col in OBJECTIVES.items():
                    # Map objectives to row-vector payout or hit columns.
                    j=col+1
                    for scope in ("venue","national"):
                        nat=hist[0,:,1];local=hist[v,:,1]
                        assert np.all(nat==nat[0]) and np.all(local==local[0])
                        if nat[0]<100:m=b
                        else:
                            prior=hist[0,:,j]/nat
                            if scope=="national" or local[0]<MIN_LOCAL:score=prior
                            else:score=(hist[v,:,j]+PRIOR*prior)/(local+PRIOR)
                            # Deterministic baseline-priority tie break.
                            m=max(range(len(models)),key=lambda x:(float(score[x]),x==b,-x))
                        add(f"{scope}:{objective}:{w}d:{c}",i,v,m)
    baseline=totals["fixed:"+BASE]
    for name,t in totals.items():
        assert set(t)==set(baseline)
        for k,z in t.items():assert np.array_equal(z[:2],baseline[k][:2]),(name,k)
    report={"research_only":True,"source_generation":"48361996507-1","source_target_n":source["target_n"],
        "source_predicted_n":len(groups),"source_uncovered_n":source["uncovered_target_n"],
        "comparison_period":[datestr(START),datestr(days[-1])],"holdout_period":[datestr(HOLDOUT),datestr(days[-1])],
        "policy_grid":{"windows_cadences":POLICIES,"objectives":list(OBJECTIVES),"prior_venue_races":PRIOR,"min_local":MIN_LOCAL},
        "comparisons":{n:{k:output(z) for k,z in t.items()} for n,t in totals.items()},
        "monthly":{n:{k:output(z) for k,z in t.items()} for n,t in months.items()},
        "venues":{n:{k:output(z) for k,z in t.items()} for n,t in venues.items()},
        "selected_races_by_model":{n:dict(c) for n,c in picks.items()},"venue_model_switches":dict(changes),
        "limitations":["Fixed candidate models are historical monthly refits, not frozen live predictions.",
        "Daily/weekly/monthly refer to model selection cadence, not model retraining.",
        "No odds as model inputs; ROI policies use only verified settlements before the selection date.",
        "March warmup excluded from every candidate comparison; source missing and unverified races counted separately.",
        "October onward is a reporting segment, not a pristine unseen dataset; multiple policy comparisons require further prospective validation.",
        "No production activation."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"baseline":report["comparisons"]["fixed:"+BASE],"comparisons":report["comparisons"],"limitations":report["limitations"]},ensure_ascii=False))
if __name__=="__main__":main()
