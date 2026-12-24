"""Production recorder for the five-pick exclusion review, virtual forecasts only.

Keep the December 16 algorithm unchanged and isolate prospective records from
the provisional ledger. Inputs are the collector's validated snapshots.
"""
from datetime import datetime, timedelta
import itertools
import json
import math
import os
import re
import tempfile
import unicodedata
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

from race_json import read_json, revision_entry

POLICY = "exacta-exclusion-review-live-v1"
METHOD = "exacta_exclusion_review"
JST = ZoneInfo("Asia/Tokyo")
PAIRS = [f"{a}-{b}" for a,b in itertools.permutations(range(1,7),2)]
KEY = re.compile(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])")

def normalize(p):
    total = sum(p.values())
    return {k:v/total for k,v in p.items()}

def top(p):
    return sorted(p, key=lambda k:(-p[k],k))[:5]

def stamp(s):
    d = datetime.fromisoformat(s)
    if d.tzinfo is None: raise ValueError("timezone required")
    return d

def predict(r, now):
    sched=r["schedule"]
    cut=stamp(r["date"]+"T"+sched["deadline_jst"]+":00+09:00")
    if sched["status"]!="scheduled" or sched.get("result_posted") or not now<cut: raise ValueError("not a future scheduled race")
    q=r["odds"]
    if q["status"]!="saved" or q["closing"] is not False or q["deadline"]!=cut.isoformat(): raise ValueError("unverified exacta snapshot")
    if not stamp(q["publisher_at"])<=stamp(q["fetched_at"])<=now or not stamp(r["entry_at"])<=now or not stamp(r["exhibition_at"])<=now:raise ValueError("future source")
    if (now-stamp(q["fetched_at"])).total_seconds()>1200:raise ValueError("odds snapshot older than 20 min")
    odds=q["odds"]
    if set(odds)!=set(PAIRS) or any(type(v) not in (int,float) or not math.isfinite(v) or v<1 for v in odds.values()):raise ValueError("need 30 valid odds")
    boats={b["boat"]:b for b in r["boats"]}; ex={b["boat"]:b for b in r["exhibition"]}
    if len(r["boats"])!=6 or len(r["exhibition"])!=6 or set(boats)!=set(range(1,7)) or set(ex)!=set(boats):raise ValueError("need six boats")
    if any(not (0<b["win"]<=10 and 0<b["top2"]<=100) for b in boats.values()):raise ValueError("missing ability")
    if {b["exhibition_course"] for b in ex.values()}!=set(boats):raise ValueError("missing course")
    if any(not math.isfinite(b["exhibition_time"]) or not 5<b["exhibition_time"]<9 for b in ex.values()):raise ValueError("missing exhibition time")
    def st(s):
        if not re.fullmatch(r"F?\.?\d{1,2}",s):raise ValueError("bad ST")
        return float(s.removeprefix("F"))+(.06 if s.startswith("F") else 0)
    sts={i:st(b["exhibition_st_raw"]) for i,b in ex.items()}
    mean_win=sum(b["win"] for b in boats.values())/6
    mean_top2=sum(b["top2"] for b in boats.values())/6
    mean_time=sum(b["exhibition_time"] for b in ex.values())/6
    mean_st=sum(sts.values())/6
    market=normalize({k:1/v for k,v in odds.items()})
    # Fixed, deliberately conservative heuristic weights; not fitted to historical payouts.
    base=normalize({k:market[k]*(boats[int(k[0])]["win"]/mean_win)**.35*(boats[int(k[2])]["top2"]/mean_top2)**.25 for k in PAIRS})
    scenarios=[]
    for kind in range(4):
        def factor(i,first):
            t=math.exp(max(-.6,min(.6,(mean_time-ex[i]["exhibition_time"])*2)))
            a=math.exp(max(-.6,min(.6,(mean_st-sts[i])*1.5)))
            c=math.exp(.12*(i-ex[i]["exhibition_course"]))
            if kind==0:return t
            if kind==1:return a
            if kind==2:return c
            return (t*a*c)**(1/2)
        p=normalize({k:base[k]*factor(int(k[0]),True)*factor(int(k[2]),False)**.7 for k in PAIRS})
        # Half-weight exhibition scenarios.
        if kind in (0,1,3):p={k:.5*p[k]+.5*base[k] for k in PAIRS}
        scenarios.append(p)
    initial=top(base); excluded=set(PAIRS)-set(initial)
    avg={k:sum(p[k] for p in scenarios)/4 for k in PAIRS}
    votes={k:sum(k in top(p) for p in scenarios) for k in PAIRS}
    weakest=min(initial,key=lambda k:(avg[k],k))
    candidate=max(excluded,key=lambda k:(votes[k],avg[k],k))
    swap=None
    final=list(initial)
    if votes[candidate]>=3 and avg[candidate]>=1.05*avg[weakest] and base[candidate]>=.8*base[weakest]:
        final[final.index(weakest)]=candidate;swap={"out":weakest,"in":candidate}
    # The feature model is allowed to override the market only when it has
    # a clear multi-scenario signal. Otherwise return the complete market
    # ranking; weak exhibition noise must not reduce both hit rate and ROI.
    market_top=top(market)
    if swap is None:
        final=market_top
        selection_mode="market_fallback_weak_signal"
    else:
        final.sort(key=lambda k:(-avg[k],k))
        selection_mode="feature_override_strong_signal"
    return {"key":r["key"],"policy":POLICY,"calculated_at":now.isoformat(),"cutoff":cut.isoformat(),"odds_at":q["fetched_at"],"exhibition_at":r["exhibition_at"],"quote_count":30,"reviewed_excluded_count":len(excluded),"initial":initial,"market_top":market_top,"swap":swap,"selection_mode":selection_mode,"ranked":[{"combination":k,"odds":odds[k],"score":round(avg[k],8)} for k in final],"virtual_only":True,"historical_equivalence":False}


def verified(page, kind, key, cut, now):
    try:
        if page.get("status") != "saved" or stamp(page["deadline"]) != cut:
            return False
        when = stamp(page["fetched_at"])
        if not cut.replace(hour=0, minute=0) <= when <= now or when >= cut or page.get("closing"):
            return False
        if page.get("page", kind) != kind:
            return False
        if "source" in page:
            url = urlsplit(page["source"])
            params = parse_qs(url.query)
            if (url.scheme != "https" or url.hostname != "www.boatrace.jp" or
                    url.path.rsplit("/",1)[-1] != kind or params.get("hd") != [cut.strftime("%Y%m%d")] or
                    params.get("jcd") != [key[:2]] or params.get("rno") != [str(int(key[3:]))]):
                return False
        return True
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def complete_book(q, key, cut, now):
    """A single actual ordered market; never fill missing quotes from other captures."""
    if not verified(q, "odds2tf", key, cut, now):
        return False
    try:
        fetched, published = stamp(q["fetched_at"]), stamp(q["publisher_at"])
        return (q.get("closing") is False and q.get("valid_quotes") == 30
                and q.get("matrix_complete", True) is True
                and cut.replace(hour=0,minute=0) <= published <= fetched
                and now-fetched <= timedelta(minutes=20)
                and set(q["odds"]) == set(PAIRS)
                and all(type(v) in (int,float) and math.isfinite(v) and v>=1 for v in q["odds"].values()))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def prepare(root, key, race, cut, now):
    """Use complete observations only, with the original acquisition timestamps."""
    rev = cut.strftime("%H%M")
    books = []
    entries = [read_json(root / folder / (key+".json"), {})
               for folder in ("morning_entries", "recovery_entries")]
    entries.append(read_json(revision_entry(root,key,cut),{}))
    previews = [read_json(root/"exhibition_live"/key/(rev+".json"), {}).get("pages", {}).get("beforeinfo", {})]
    for slot in (8, 9, 10, 15, 20):
        planned = cut - timedelta(minutes=slot)
        if planned > now:
            continue
        rec = read_json(root/"timed"/key/f"{rev}-{slot:02}.json", {})
        if rec.get("deadline") != cut.isoformat() or rec.get("slot") != slot:
            continue
        pages = rec.get("pages", {})
        entries.append(pages.get("racelist", {}))
        previews.append(pages.get("beforeinfo", {}))
        q = pages.get("odds2tf", {}).get("exacta") or {}
        if complete_book(q, key, cut, now):
            fetched = stamp(q["fetched_at"])
            if planned <= fetched <= planned+timedelta(seconds=55):
                books.append((fetched, slot, q, "timed"))
    # This method needs a complete actual pre-cutoff order book, not a fixed
    # 10/15-minute reference. Reuse the collector's already acquired recovery
    # observation; never relabel it as an on-time slot or request it again.
    delayed = read_json(root/"delayed_odds"/key/rev/"odds2tf.json", {})
    q = delayed.get("exacta") or {}
    try:
        slot = delayed["missed_slot"]
        planned = cut-timedelta(minutes=slot)
        if (slot in (8,9,10,15,20) and delayed.get("page") == "odds2tf"
                and delayed.get("quality") == "delayed_reference_only"
                and delayed.get("purpose") == "missed_timed_slot_not_a_formal_capture"
                and delayed.get("status") in ("saved","partial")
                and stamp(delayed["original_planned_at"]) == planned
                and all(delayed.get(k)==q.get(k) for k in ("deadline","fetched_at","publisher_at"))
                and complete_book(q,key,cut,now)
                and planned+timedelta(seconds=55)<stamp(q["fetched_at"])):
            books.append((stamp(q["fetched_at"]),slot,q,"delayed"))
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):
        pass
    if not books:
        raise ValueError("no_complete_exacta")
    _, slot, q, source_kind = max(books, key=lambda z:z[0])
    for entry in entries:
        if not verified(entry,"racelist",key,cut,now):
            continue
        boats = []
        try:
            for row in entry["tables"][0]:
                if len(row)>7 and re.fullmatch("[１-６1-6]",row[0]) and re.match(r"\d{4}\s*/",row[2]):
                    win, top2, *_ = map(float, row[4].split())
                    boats.append(dict(boat=int(unicodedata.normalize("NFKC", row[0])),win=win,top2=top2))
            if len(boats)==6 and {b["boat"] for b in boats}==set(range(1,7)):
                break
        except (IndexError, KeyError, ValueError, TypeError):
            continue
    else:
        raise ValueError("no_six_entries")
    for ex in previews:
        if not verified(ex,"beforeinfo",key,cut,now):
            continue
        exhibition = (ex.get("preview") or {}).get("boats") or []
        if len(exhibition)==6 and all("exhibition_course" in b and "exhibition_st_raw" in b for b in exhibition):
            break
    else:
        raise ValueError("no_full_exhibition")
    return dict(key=key, date=root.name, schedule=race, entry_at=entry["fetched_at"],
                exhibition_at=ex["fetched_at"], boats=boats, exhibition=exhibition, odds=q), slot, source_kind


def valid(p, key, cut, now):
    """Same admission checks for a saved pick, display and settlement."""
    try:
        at = stamp(p["calculated_at"])
        odds_at = stamp(p["odds_at"])
        start = cut.replace(hour=0, minute=0)
        slot = p["source_slot"]
        planned = cut - timedelta(minutes=slot)
        source_kind = p.get("source_kind", "timed")
        source_ok = (source_kind == "timed" and planned<=odds_at<=planned+timedelta(seconds=55)
                     or source_kind == "delayed" and planned+timedelta(seconds=55)<odds_at<cut)
        picks = [r["combination"] for r in p["ranked"]]
        return (p["policy"] == POLICY and p["status"] == "saved" and p["key"] == key
                and p["date"] == str(cut.date()) and stamp(p["cutoff"]) == cut
                and p["virtual_only"] is True and p["retrospective"] is False and p["display_enabled"] is True
                and p["quote_count"]==30 and p["reviewed_excluded_count"]==25
                and slot in (8,9,10,15,20) and source_ok
                and start<=stamp(p["publisher_at"])<=odds_at<=at<=now and at<cut
                and at-odds_at<=timedelta(minutes=20)
                and start<=stamp(p["exhibition_at"])<=at and start<=stamp(p["entry_at"])<=at
                and len(picks)==len(set(picks))==5 and set(picks)<=set(PAIRS)
                and all(type(r["odds"]) in (int,float) and math.isfinite(r["odds"]) and r["odds"]>=1 for r in p["ranked"]))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False


def record(root, key, race, cut, clock):
    if not KEY.fullmatch(key):
        return None
    path = root/"exacta_exclusion5"/key/f"{cut:%H%M}.json"
    existing = read_json(path)
    now = clock()
    if existing is not None:
        return existing if valid(existing,key,cut,now) else None
    if (race.get("status")!="scheduled" or race.get("result_posted") or now.date()!=cut.date()
            or not cut-timedelta(minutes=20)<=now<cut):
        return None
    data, slot, source_kind = prepare(root,key,race,cut,now)
    prediction = predict(data,clock())
    prediction.update(date=root.name, entry_at=data["entry_at"], publisher_at=data["odds"]["publisher_at"],
                      source_slot=slot, source_kind=source_kind, status="saved", display_enabled=True, retrospective=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    # An exclusive link publishes the entire immutable record in one step.
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,suffix=".tmp",encoding="utf-8") as out:
        json.dump(prediction,out,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        out.flush()
        schedule = read_json(root/"schedule.json",{})
        latest = schedule.get("races",{}).get(key,{})
        at = clock()
        if (at>=cut or not valid(prediction,key,cut,at) or schedule.get("date")!=root.name
                or latest.get("deadline_jst")!=cut.strftime("%H:%M") or latest.get("status")!="scheduled"
                or latest.get("result_posted")):
            return None
        try:
            os.link(out.name,path)
        except FileExistsError:
            saved = read_json(path)
            return saved if valid(saved,key,cut,at) else None
    return prediction
