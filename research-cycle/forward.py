"""Research-only incremental audit of immutable pre-cutoff picks."""
import collections as co
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import unicodedata as ud

JST = dt.timezone(dt.timedelta(hours=9))
START = dt.date(2026, 1, 1)
METHODS = ("exhibition14", "previous", "current", "new", "quant_fixed", "quant_weekly")
MARKETS = {"3連単": (3, False), "3連複": (3, True), "2連単": (2, False), "2連複": (2, True)}
FILES = ("schedule.json", "exhibition14_dual_latest.json", "trifecta_latest.json", "results")
HYPOTHESIS = "H-FWD-01"
STATE = "autonomous-state.json"
SUMMARY = "autonomous-summary.json"

def git(*args):
    return subprocess.check_output(["git", *args], text=True)

def objects(ref, prefix):
    out = {}
    for row in git("ls-tree", ref, prefix).splitlines():
        meta, name = row.split("\t", 1)
        out[name.rsplit("/", 1)[-1]] = meta.split()[2]
    return out

def read(ref, path):
    return json.loads(git("show", f"{ref}:{path}"))

def norm(x):
    return ud.normalize("NFKC", str(x)).strip()

def when(value):
    try:
        d = dt.datetime.fromisoformat(value)
        if d.tzinfo is not None:
            return d.astimezone(JST)
    except (ValueError, TypeError):
        pass
    return None

def order(s, n):
    raw = re.findall(r"[1-6]", norm(s))
    return tuple(map(int, raw)) if len(raw) == n and len(set(raw)) == n else ()

def probability(x):
    return x if type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 else None

def picks(ex, ref, cut, day):
    ans = {}
    t = when(ex.get("calculated_at")); e = when(ex.get("exhibition_fetched_at"))
    training, history = ex.get("training_end") or "", ex.get("history_through") or ""
    if (ex.get("status") == "saved" and e and t and e <= t < cut and when(ex.get("cutoff")) == cut
            and ex.get("state_sha") and re.fullmatch(r"\d{4}-\d{2}-\d{2}", training)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", history) and training <= history < day):
        o = order(ex.get("trifecta"), 3); u = order(ex.get("trio"), 3)
        if o:
            ans["exhibition14"] = (o, u, probability(ex.get("trifecta_probability")),
                                     probability(ex.get("trio_probability")))
    t = when(ref.get("calculated_at")); q = when(ref.get("odds_at"))
    if t and q and q <= t < cut and when(ref.get("cutoff")) == cut:
        for m, x in ref.get("methods", {}).items():
            if m not in METHODS or m == "exhibition14":
                continue
            src = when(x.get("source_at")); recorded = when(x.get("recorded_at"))
            h = x.get("history_through") or ""
            if not (src and recorded and src <= t and t <= recorded < cut) or (h and h >= day):
                continue
            if x.get("history_status") in ("stale_reference", "unverified") or x.get("weekly_reference_only"):
                continue
            o = order(x.get("combination"), 3); u = order(x.get("trio_combination"), 3)
            if o:
                ans[m] = (o, u, probability(x.get("probability")), probability(x.get("trio_probability")))
    return ans

def result(d, cut):
    fetched = when(d.get("fetched_at"))
    if not fetched or fetched < cut:
        return "unverified_or_pending", {}, set()
    if d.get("status") != "confirmed":
        return norm(d.get("status") or "unverified_or_pending"), {}, set()
    tabs = d.get("tables", [])
    pay = {m: {} for m in MARKETS}
    refunds = set()
    refund_known = False
    for tab in tabs:
        if not tab or not tab[0]:
            continue
        header = [norm(v) for v in tab[0]]
        if header[0] == "返還":
            refund_known = True
            for row in tab[1:]:
                for cell in row:
                    for x in re.findall(r"[1-6]", norm(cell)):
                        refunds.add(int(x))
        if header[:3] != ["勝式", "組番", "払戻金"]:
            continue
        active = None
        for row in tab[1:]:
            if len(row) < 3:
                continue
            label, seq, yen = map(norm, row[:3])
            if label:
                active = label
            if active not in MARKETS or not seq:
                continue
            n, sort = MARKETS[active]
            o = order(seq, n)
            money = re.sub(r"[¥,\s円]", "", yen)
            if o and money.isdecimal():
                pay[active][tuple(sorted(o)) if sort else o] = int(money)
    if not refund_known:
        return "refund_table_missing", {}, set()
    return "confirmed", pay, refunds

def tables(proposals, pay, refunds):
    rows = {}
    for m, (o, u, p, q) in proposals.items():
        combos = {"3連単": (o, p), "3連複": (tuple(sorted(u)), q),
                  "2連単": (o[:2], None), "2連複": (tuple(sorted(o[:2])), None)}
        for market, (selection, prob) in combos.items():
            if not selection or not pay.get(market):
                continue
            payout = pay[market].get(selection, 0)
            refund = not payout and bool(set(selection) & refunds)
            rows[f"{m}/{market}"] = [100 if refund else payout, int(payout > 0), int(refund), prob,
                                    int(o[0] == 1), "".join(str(int(x == y)) for x, y in zip(o, next(iter(pay["3連単"]), ()))) if len(pay["3連単"]) == 1 else None]
    return rows

def daily(ref, day, files):
    pre = f"live/{day}/"
    sch = read(ref, pre+"schedule.json")
    if sch.get("date") != day:
        raise ValueError("schedule day mismatch")
    def mapping(f):
        if f not in files:
            return {}
        d = read(ref, pre+f)
        if d.get("date") != day:
            raise ValueError("prediction day mismatch")
        return {x["key"]: x for x in d["races"]}
    ex = mapping("exhibition14_dual_latest.json")
    tf = mapping("trifecta_latest.json")
    rs = objects(ref, pre+"results/") if "results" in files else {}
    rows=[]; issues=co.Counter()
    for key, race in sorted(sch.get("races", {}).items()):
        if not re.fullmatch(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])", key):
            issues["invalid_race_key"] += 1
            continue
        cut = when(f"{day}T{race.get('deadline_jst')}:00+09:00")
        row = {"key": key, "cutoff": cut.isoformat() if cut else None, "pred": [], "status":"cutoff_unknown", "rows": {}}
        rows.append(row)
        if not cut:
            continue
        pr = picks(ex.get(key, {}), tf.get(key, {}), cut, day)
        row["pred"] = sorted(pr)
        f = key+".json"
        if f not in rs:
            row["status"] = race.get("status") if race.get("status") in ("cancelled", "canceled") else "result_missing"
            continue
        d = read(ref, pre+"results/"+f)
        if (d.get("venue"), d.get("race")) != tuple(map(int,key.split("-"))):
            row["status"]="result_identity_mismatch"
            continue
        stat, pay, refunds = result(d, cut)
        row["status"] = stat
        row["rows"] = tables(pr,pay,refunds)
    return {"races": rows, "issues": dict(issues)}

def stats(rows):
    stake=total=hits=refunds=peak=draw=streak=longest=biggest=lane=0
    brier=[]; calibration=co.defaultdict(list); positions=co.Counter(); positional=0
    for y,h,r,p,l,pos in rows:
        stake += 100; total += y; hits += h; refunds += r; lane += l
        if r: pass
        elif h: streak=0; biggest=max(biggest,y)
        else: streak+=1; longest=max(longest,streak)
        pnl=total-stake; peak=max(peak,pnl); draw=max(draw,peak-pnl)
        if p is not None and not r:
            brier.append((p-h)**2)
            calibration[min(int(p*10),9)].append((p,h))
        if pos is not None:
            positional+=1; positions[pos]+=1
    return {"n":len(rows),"stake":stake,"paid":total,"profit":total-stake,"roi":round(total/stake*100,3) if stake else None,
            "hits":hits,"hit_pct":round(hits/(len(rows)-refunds)*100,3) if len(rows)>refunds else None,"refunds":refunds,
            "max_drawdown":draw,"max_consecutive_misses":longest,"largest_hit_payout_share":round(biggest/(total-refunds*100),6) if total>refunds*100 else None,
            "first_lane1":lane,"matched_order_positions_counts":dict(positions),"positional_n":positional,
            "selected_ticket_brier":round(sum(brier)/len(brier),6) if brier else None,
            "calibration_bins":{k:{"n":len(v),"mean_p":round(sum(p for p,_ in v)/len(v),6),"hit_rate":round(sum(h for _,h in v)/len(v),6)} for k,v in sorted(calibration.items())}}

def summarize(state, dates, attempted, failed):
    allrows=[]; predictions=co.Counter(); status=co.Counter(); own=co.defaultdict(list)
    groups={"venue":co.defaultdict(lambda:co.defaultdict(list)),
            "month":co.defaultdict(lambda:co.defaultdict(list)), "day":co.defaultdict(lambda:co.defaultdict(list))}
    for day, content in sorted(dates.items()):
        for row in content["races"]:
            allrows.append((day,row)); predictions.update(row["pred"]); status[row["status"]]+=1
    allrows.sort(key=lambda x:(x[0], x[1]["cutoff"] or "", x[1]["key"]))
    common=co.defaultdict(lambda:[[],[]]); matched_by=co.defaultdict(lambda:co.defaultdict(lambda:[[],[]]))
    same_race_four=co.defaultdict(lambda:co.defaultdict(list))
    for day,row in allrows:
        rr=row["rows"]
        for k,v in rr.items():
            own[k].append(v)
            for group,g in groups.items():
                key={"venue":row["key"][:2],"month":day[:7],"day":day}[group]
                g[key][k].append(v)
        for m in METHODS:
            a=[rr.get(f"{m}/{market}") for market in MARKETS]
            if all(x is not None for x in a):
                for market,x in zip(MARKETS,a):
                    same_race_four[m][market].append(x)
            if m=="exhibition14": continue
            for market in MARKETS:
                a,b=rr.get(f"exhibition14/{market}"),rr.get(f"{m}/{market}")
                if a is not None and b is not None:
                    k=f"{m}/{market}"
                    common[k][0].append(a); common[k][1].append(b)
                    matched_by[k][day[:7]][0].append(a); matched_by[k][day[:7]][1].append(b)
    def pair(v):return {"exhibition14":stats(v[0]),"comparator":stats(v[1])}
    return {"research_only":True,"hypothesis":HYPOTHESIS,"input":state["inputs"],"run_id":state["run_id"],
            "required_scope_from":str(START),"latest_jst_closed_date":state["inputs"]["through"],
            "days_recomputed":attempted,"failed_days":failed,"days_with_schedule":len(dates),
            "schedule_days_missing":state["coverage"]["days_missing"],
            "scheduled_races":len(allrows),"prediction_counts":dict(predictions),
            "prediction_coverage_pct":{m:round(predictions[m]/len(allrows)*100,3) if allrows else None for m in METHODS},
            "race_status":dict(status),"per_method_own_coverage":{k:stats(v) for k,v in own.items()},
            "same_race_pairwise":{k:pair(v) for k,v in common.items()},
            "same_race_pairwise_month":{k:{d:pair(v) for d,v in dd.items()} for k,dd in matched_by.items()},
            "same_race_four_markets":{m:{k:stats(v) for k,v in d.items()} for m,d in same_race_four.items()},
            "breakdowns":{g:{key:{k:stats(v) for k,v in vals.items()} for key,vals in vv.items()} for g,vv in groups.items()},
            "limitations":["Only timestamp-verified saved forward predictions; missing date/race coverage is not a losing or winning ticket.",
                           "Comparators retain their own publication windows; no odds-derived model mislabeled as odds-free.",
                           "2連単/2連複 derive from top two of saved 3連単, not separately trained; 3連複 uses saved trio; calibration limited to selected tickets.",
                           "Special or unverified results without validated payout/refund tables remain unscored; chronological race cutoff, race key breaks ties.",
                           "Annual historic replays remain separate; this is not full-year coverage or a promotion test."]}

def save(path,obj):
    dst=Path(path)
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(dst)

def run():
    req=json.loads(Path("research-cycle/request.json").read_text())
    sha=req["live_sha"]
    through=dt.date.fromisoformat(req["through"])
    if (not re.fullmatch(r"[0-9a-f]{40}",sha) or through<START or
            through>=dt.datetime.now(JST).date()):
        raise ValueError("invalid explicit closed-day input")
    out=Path(os.environ["RESEARCH_OUT"]); cache=out/"autonomous-days"
    cache.mkdir(parents=True,exist_ok=True)
    old=json.loads((out/STATE).read_text()) if (out/STATE).is_file() else {}
    program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    inp={"live_sha":sha,"through":str(through),"program_sha256":program}
    versions={"exhibition14":"exhibition14-dual-v1","five_way":"five-way-trifecta-market-order-v1"}
    if old.get("inputs")==inp:
        print("Identical pinned snapshot and definition; no replay.")
        return
    dates={}; signatures={}; missing=[]; failed={}; attempted=[]
    by_day=objects(sha,"live/")
    for i in range((through-START).days+1):
        day=str(START+dt.timedelta(days=i))
        fs=objects(sha,"live/"+day+"/") if day in by_day else {}
        if "schedule.json" not in fs:
            missing.append(day); continue
        sig={f:fs[f] for f in FILES if f in fs}
        signatures[day]=sig
        p=cache/(day+".json")
        if old.get("inputs",{}).get("program_sha256")==program and old.get("day_inputs",{}).get(day)==sig:
            if day in old.get("failed_days",{}):
                failed[day]=old["failed_days"][day]; continue
            if p.is_file():
                dates[day]=json.loads(p.read_text()); continue
        attempted.append(day)
        try:
            dates[day]=daily(sha,day,fs)
            save(p,dates[day])
        except (ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
            failed[day]=type(e).__name__+": "+str(e)[:350]
    if not dates and signatures:
        raise RuntimeError("no readable days; failure evidence: "+json.dumps(failed)[:2000])
    status={"updated_at":dt.datetime.now(JST).isoformat(),"run_id":os.environ["GITHUB_RUN_ID"],"inputs":inp,
            "model_versions":versions,"day_inputs":signatures,"failed_days":failed,
            "completed_hypotheses":{"H-HVB-20261208":"separate frozen hit/value/balance audit; no full common cohort broke even",
                                    "H-WK36-20261208":"weekly retrospective replay; 259 pair-qualified rows, not prospective",
                                    HYPOTHESIS:"timestamp-verified forward comparison, incrementally refreshed"},
            "failed_hypotheses":["Raw p*odds reduced lane-1 concentration but worsened full-cohort 3連単 return; don't repeat unchanged."],
            "coverage":{"days_missing":missing,"observed":len(dates)},
            "unresolved":["A–I and Q/T/U/V verified live identity and common races; I not presumed connected",
                          "Weekly fixed provenance, eligibility and history gaps; no invented picks",
                          "Archive/preview/athlete coverage reconciliation by venue",
                          "Order-position error and leakage-safe calibration"],
            "next":"Validate the forward ledger and audit actual I and Q/T/U/V model provenance before adding comparable rows.",
            "prior_run_id":old.get("run_id"),"production_approved":False}
    summary=summarize(status,dates,attempted,failed)
    status["last_result"]={k:summary[k] for k in ("schedule_days_missing","scheduled_races","prediction_counts","race_status")}
    status["improvement"]="No production decision. Separate coverage, matched outcomes and retrospective studies."
    save(out/SUMMARY,summary); save(out/STATE,status)
    print(json.dumps({k:summary[k] for k in ("scheduled_races","prediction_counts","race_status","days_recomputed","failed_days")},ensure_ascii=False))
    
def test():
    cut=when("2026-12-08T10:00:00+09:00")
    ex={"trifecta":"1-2-3","trio":"1-2-3","trifecta_probability":0.25,
        "state_sha":"fixture","training_end":"2026-06-30","history_through":"2026-12-07",
        "status":"saved","cutoff":cut.isoformat(),"exhibition_fetched_at":"2026-12-08T09:49:00+09:00",
        "calculated_at":"2026-12-08T09:50:00+09:00"}
    pr=picks(ex,{},cut,"2026-12-08")
    assert len(pr)==1 and not picks(dict(ex,history_through="2026-12-08"),{},cut,"2026-12-08")
    assert not picks(dict(ex,calculated_at=cut.isoformat()),{},cut,"2026-12-08")
    d={"fetched_at":"2026-12-08T10:01:00+09:00","status":"confirmed","tables":[
       [["勝式","組番","払戻金","人気"],["3連単","2 - 1 - 3","¥1,800","4"],
        ["3連複","1 = 2 = 3","¥320","1"],["2連単","2 - 1","¥640","1"],["2連複","1 = 2","¥210","1"]],
       [["返還"],["6"]]]}
    s,y,r=result(d,cut)
    assert s=="confirmed" and r=={6} and result(dict(d,fetched_at=ex["calculated_at"]),cut)[0]!="confirmed"
    got=tables(pr,y,r)
    assert [got["exhibition14/"+x][0] for x in MARKETS]==[0,320,0,210]
    assert stats([got["exhibition14/3連単"],got["exhibition14/3連複"]])["max_drawdown"]==100
    assert tables({"exhibition14":((6,1,2),(1,2,6),None,None)},y,r)["exhibition14/3連複"][:3]==[100,0,1]
    print("forward audit assertions passed")

if __name__=="__main__":
    import sys
    test() if "--self-test" in sys.argv else run()
