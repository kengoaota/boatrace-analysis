"""Research-only: actual timestamped pre-cutoff market observations, common cohorts."""
import argparse, collections, itertools, json, math, re, statistics, unicodedata
from datetime import datetime
from pathlib import Path

PAIRS = tuple("-".join(v) for v in itertools.permutations("123456",2))
TRIPLES = tuple("-".join(v) for v in itertools.permutations("123456",3))
SLOTS = (20,15,10,8)

def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def stamp(v):
    t = datetime.fromisoformat(v)
    if t.tzinfo is None:
        raise ValueError("timezone missing")
    return t

def quote(row, cutoff, size):
    try:
        if row.get("status") != "saved" or row.get("closing") is True:
            return None
        a,p,c = (stamp(row[k]) for k in ("fetched_at","publisher_at","deadline"))
        if c != cutoff or not p <= a < cutoff or p.date() != cutoff.date():
            return None
        odds = row["odds"]
        expected = PAIRS if size == 2 else TRIPLES
        if set(odds) != set(expected) or not all(type(v) in (int,float) and math.isfinite(v) and v >= 1 for v in odds.values()):
            return None
        total = sum(1/v for v in odds.values())
        probs = {k:0.0 for k in PAIRS}
        for k,v in odds.items():
            probs[k[:3]] += 1/v/total
        return (a,p,probs)
    except (KeyError, TypeError, ValueError):
        return None

def norm(s):
    return unicodedata.normalize("NFKC",str(s)).strip()

def outcome(raw,key,cutoff):
    try:
        if raw.get("status") != "confirmed" or int(raw["venue"]) != int(key[:2]) or int(raw["race"]) != int(key[3:]):
            return None
        if not cutoff <= stamp(raw["fetched_at"]):
            return None
        wins=set()
        for tab in raw.get("tables",[]):
            if not tab: continue
            if tab[0] and norm(tab[0][0]) == "返還":
                if any(re.search("[1-6]",norm(c)) for r in tab[1:] for c in r):
                    return None
            market=""
            for r in tab:
                cells=[norm(c) for c in r]
                if not cells:continue
                if re.fullmatch(r"[23]連[単複]|拡連複|単勝|複勝",cells[0]):
                    market=cells.pop(0)
                elif not cells[0]:
                    cells.pop(0)
                if market != "2連単" or len(cells)<2:continue
                nums=re.findall("[1-6]",cells[0])
                yen=re.sub(r"\D","",cells[1])
                if len(nums)==len(set(nums))==2 and yen and int(yen)>0:
                    wins.add(("-".join(nums),int(yen)))
        return next(iter(wins)) if len(wins)==1 else None
    except (KeyError,TypeError,ValueError):return None

def rank(p):
    return sorted(PAIRS,key=lambda k:(-p[k],k))

def evaluate(p,win,yen):
    order=rank(p);hit=win in order[:5]
    return dict(hit=int(hit),paid=yen if hit else 0,rank=order.index(win)+1,
                logloss=-math.log(max(p[win],1e-15)),
                brier=sum((p[k]-int(k==win))**2 for k in PAIRS))

def summarize(rows):
    n=len(rows);h=sum(r["hit"] for r in rows);paid=sum(r["paid"] for r in rows)
    return dict(n=n,hits=h,hit_pct=round(100*h/n,2) if n else None,
                virtual_stake=500*n,virtual_paid=paid,
                roi_pct=round(100*paid/(500*n),2) if n else None,
                mean_winner_rank=round(statistics.mean(r["rank"] for r in rows),4) if n else None,
                mean_logloss=round(statistics.mean(r["logloss"] for r in rows),5) if n else None,
                mean_brier=round(statistics.mean(r["brier"] for r in rows),5) if n else None)

def observations(root,key,cut):
    obs={}
    early=[]
    for path in (root/"current_odds_history"/key/"odds3t").glob("*.json"):
        q=quote(load(path),cut,3)
        if q and (cut-q[0]).total_seconds()>=60*60:early.append(q)
    if early:
        obs["early_observed_60plus"]=min(early,key=lambda v:v[0])
    # Never label irregular historical captures as first-sale or exact 60/30-minute quotes.
    for slot in SLOTS:
        p=root/"timed"/key/f"{cut:%H%M}-{slot:02}.json"
        d=load(p)
        if d.get("slot")!=slot or d.get("deadline")!=cut.isoformat():continue
        for label,row,size in (("converted",d.get("pages",{}).get("odds3t",{}),3),
                               ("direct",d.get("pages",{}).get("odds2tf",{}).get("exacta",{}),2)):
            q=quote(row,cut,size)
            if q and abs((cut-q[0]).total_seconds()/60-slot)<=1.0:
                obs[f"{label}_{slot}"]=q
    return obs

def entry_audit(root,days):
    result={}
    for day in days:
        j=load(root/day/"latest.json")
        if not j:
            result[day]={"status":"no_saved_daily_index"}
            continue
        rows=j.get("races",[])
        saved=[x for x in rows if x.get("status")=="saved"]
        morning=[x for x in saved if x.get("phase")=="morning_observed"]
        result[day]={"status":"available","scheduled_in_index":len(rows),
                     "history_verified":j.get("history_verified"),
                     "history_through":j.get("history_through"),
                     "saved":len(saved),"morning_observed":len(morning),
                     "unavailable_reasons":dict(collections.Counter(x.get("reason","unknown") for x in rows if x.get("status")!="saved"))}
    return result

def lead_bucket(minutes):
    if minutes >= 240:return "240plus"
    if minutes >= 120:return "120to240"
    return "60to120"

def study(root,days):
    labels=["early_observed_60plus"]+[f"{m}_{s}" for m in ("converted","direct") for s in SLOTS]
    comparisons=[("early_observed_60plus",f"converted_{s}") for s in SLOTS]
    comparisons += [(f"converted_{a}",f"converted_{b}") for a,b in ((20,15),(15,10),(10,8))]
    comparisons += [(f"direct_{s}",f"converted_{s}") for s in SLOTS]
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    coverage=collections.defaultdict(collections.Counter)
    moves=collections.defaultdict(list)
    early_diagnostics=collections.defaultdict(list)
    for day in days:
        base=root/day
        schedule=load(base/"schedule.json")
        if schedule.get("date")!=day:continue
        for key,meta in schedule.get("races",{}).items():
            try:
                if not re.fullmatch(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])",key):continue
                cut=stamp(f"{day}T{meta['deadline_jst']}:00+09:00")
            except (ValueError,TypeError,KeyError):continue
            period="earlier_untouched" if day < "2026-12-14" else "pilot"
            scopes=("all",f"day/{day}",f"venue/{key[:2]}",f"period/{period}")
            for scope in scopes:coverage[scope]["scheduled"]+=1
            result=outcome(load(base/"results"/(key+".json")),key,cut)
            if result is None:continue
            win,yen=result
            for scope in scopes:coverage[scope]["valid_settlement"]+=1
            obs=observations(base,key,cut)
            if "early_observed_60plus" in obs:
                at,pub,pr=obs["early_observed_60plus"]
                minutes=(cut-at).total_seconds()/60
                bucket=lead_bucket(minutes)
                scopes += (f"early_lead/{bucket}",)
                coverage[scopes[-1]]["scheduled"]+=1
                coverage[scopes[-1]]["valid_settlement"]+=1
                for label in ("all",bucket):
                    early_diagnostics[label].append({"lead":minutes,"lag":(at-pub).total_seconds()/60})
            for label in labels:
                if label not in obs:continue
                for scope in scopes:
                    coverage[scope][label]+=1
                    groups[scope]["single/"+label].append(evaluate(obs[label][2],win,yen))
            for a,b in comparisons:
                if a not in obs or b not in obs:continue
                if a.split("_")[0]==b.split("_")[0] or a.startswith("early"):
                    if obs[a][0]>=obs[b][0] or obs[a][1]>obs[b][1]:continue
                pa,pb=obs[a][2],obs[b][2]
                keypair=a+"__"+b
                # Fixed, predeclared diagnostic blend; no parameter selection.
                blend={k:(pa[k]+pb[k])/2 for k in PAIRS}
                for scope in scopes:
                    for label,p in (("a",pa),("b",pb),("equal_blend",blend)):
                        groups[scope][f"common/{keypair}/{label}"].append(evaluate(p,win,yen))
                ra,rb=rank(pa),rank(pb)
                moves[keypair].append(dict(winner_rank_gain=ra.index(win)-rb.index(win),
                                           winner_probability_change=pb[win]-pa[win],
                                           overlap=len(set(ra[:5])&set(rb[:5]))))
    metrics={}
    for scope,q in groups.items():
        total=coverage[scope]["valid_settlement"]
        scheduled=coverage[scope]["scheduled"]
        metrics[scope]={}
        for m,rows in q.items():
            z=summarize(rows)
            z.update(all_scheduled_n=scheduled,valid_settlement_n=total,
                     all_valid_hit_pct=round(100*z["hits"]/total,2) if total else None,
                     evaluation_pct=round(100*z["n"]/total,2) if total else None,
                     largest_payout=max((r["paid"] for r in rows),default=0),
                     roi_without_largest=round(100*(z["virtual_paid"]-max((r["paid"] for r in rows),default=0))/z["virtual_stake"],2) if z["virtual_stake"] else None)
            metrics[scope][m]=z
    return dict(policy="odds-trajectory-research-v3",virtual_only=True,production_eligible=False,
                days=days,coverage={k:dict(v) for k,v in coverage.items()},
                metrics=metrics,
                early_timing={k:dict(n=len(v),median_lead_min=round(statistics.median(x["lead"] for x in v),2),median_publisher_lag_min=round(statistics.median(x["lag"] for x in v),2)) for k,v in early_diagnostics.items()},
                movement={k:dict(n=len(v),mean_winner_rank_gain=round(statistics.mean(x["winner_rank_gain"] for x in v),4),
                                 mean_winner_probability_change_pct=round(100*statistics.mean(x["winner_probability_change"] for x in v),4),
                                 top5_overlap_pct=round(20*statistics.mean(x["overlap"] for x in v),2))
                          for k,v in moves.items()},
                limitations=["Stored irregular early capture is not proven first-sale odds.",
                    "No verified pre-sale program-only probability or exact 30/60/5-minute cohort in this initial study.",
                    "No closing odds used as predictive input. Missing, ambiguous, and refund results excluded and coverage retained.",
                    "Common-cohort results are retrospective diagnostic comparisons, not production forecasts. No tuning or adoption.",
                    "Dec 1-13 is an earlier retrospective period not used in the Dec 14-15 pilot; not a prospective holdout. Fixed 50:50 blend, no weight search.",
                    "All-valid hit rate counts only verified settlements in the denominator; missing observations are not counted as hits. ROI remains evaluated-cohort only."])

def selftest():
    cut=stamp("2026-12-15T12:00:00+09:00")
    row=dict(status="saved",fetched_at="2026-12-15T11:50:00+09:00",
             publisher_at="2026-12-15T11:49:00+09:00",deadline=cut.isoformat(),
             odds={k:10.0 for k in TRIPLES})
    q=quote(row,cut,3)
    assert q and abs(sum(q[2].values())-1)<1e-10 and abs(q[2]["1-2"]-1/30)<1e-10
    assert quote(dict(row,fetched_at=cut.isoformat()),cut,3) is None
    assert quote(dict(row,closing=True),cut,3) is None
    assert quote(dict(row,odds={"1-2-3":10}),cut,3) is None
    r=dict(status="confirmed",venue=15,race=10,fetched_at=cut.isoformat(),
           tables=[[["勝式"],["2連単","1 - 2","1500"]]])
    assert outcome(r,"15-10",cut)==("1-2",1500)
    assert outcome(r,"15-11",cut) is None
    assert summarize([evaluate(q[2],"1-2",1500)])["roi_pct"]==300
    assert [lead_bucket(x) for x in (60,119.9,120,239.9,240)]==["60to120","60to120","120to240","120to240","240plus"]
    print("odds trajectory selftest PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--days",nargs="+")
    p.add_argument("--source-sha")
    p.add_argument("--entry-root",type=Path)
    p.add_argument("--entry-sha")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    selftest()
    if not a.self_test:
        report=study(a.root,a.days)
        report["source_commit"]=a.source_sha
        if a.entry_root:
            report["entry_only_source_commit"]=a.entry_sha
            report["entry_only_coverage_audit"]=entry_audit(a.entry_root,a.days)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
        print(json.dumps(dict(coverage=report["coverage"].get("all",{}),
                              movement=report["movement"]),ensure_ascii=False))
