"""Small read models of existing pre-cutoff forecasts. No scoring or network I/O."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import tempfile

from . import exacta_exclusion as review
from race_json import read_json

SCHEMA = "next-races-v1"
LIVE = {"flexible":"flexible_market_trifecta_latest", "exacta":"exacta_latest",
        "exacta_score":"exacta_backtest_day"}
RESEARCH = {"independent":"latest", "x20":"x20_latest"}
X20_FIELDS = ("production_fixed_axis","production_variable2","production_third2",
              "production_tail","research_high_forward","research_exacta_x20",
              "adaptive_one","optimized_i","research_mixed_forward")
TRIPLE = re.compile(r"[1-6]-[1-6]-[1-6]")


def upcoming(schedule, now):
    if schedule.get("date") != str(now.date()):
        return []
    rows = []
    for key, race in schedule.get("races",{}).items():
        if (not review.KEY.fullmatch(key) or not isinstance(race,dict)
                or race.get("status")!="scheduled" or race.get("result_posted")):
            continue
        try:
            cut = review.stamp(f"{schedule['date']}T{race['deadline_jst']}:00+09:00")
        except (KeyError, ValueError, TypeError):
            continue
        if now < cut:
            rows.append((cut,key))
    return sorted(rows)[:3]


def eligible(value, key, cut, now, parent=None):
    try:
        if (not value or value.get("status","saved")!="saved" or value.get("retrospective")
                or value.get("display_enabled") is False):
            return False
        if value.get("key",key)!=key or value.get("date",str(cut.date()))!=str(cut.date()):
            return False
        if review.stamp(value.get("cutoff",cut.isoformat()))!=cut:
            return False
        saved = value.get("recorded_at") or value.get("calculated_at") or (parent or {}).get("calculated_at")
        return cut.replace(hour=0,minute=0)<=review.stamp(saved)<=now<cut
    except (KeyError,TypeError,ValueError,AttributeError):
        return False


def slim(values, fields):
    return {field:values[field] for field in fields if values.get(field) is not None}


def selection(value, parent):
    pick = value.get("combination") or value.get("trifecta")
    if isinstance(pick,dict):
        pick = pick.get("combination")
    if not isinstance(pick,str) or not TRIPLE.fullmatch(pick) or len(set(pick.split("-")))!=3:
        return None
    return dict(combination=pick, calculated_at=value.get("recorded_at") or value.get("calculated_at") or parent["calculated_at"],
                **slim(value, ("observed_odds","source_slot","history_status","trio_combination","trio","reference_only")))


def methods(row, key, cut, now, exacta=False):
    if (not row or row.get("key")!=key or row.get("cutoff")!=cut.isoformat() or row.get("retrospective")
            or not isinstance(row.get("methods"),dict) or row.get("display_enabled") is False):
        return {}
    output = {}
    for name, value in row.get("methods",{}).items():
        if not eligible(value,key,cut,now,row):
            continue
        if exacta:
            ranks = value.get("ranked",[])
            if (isinstance(ranks,list) and len(ranks)==5
                    and all(isinstance(x,dict) and x.get("combination") in review.PAIRS for x in ranks)
                    and len({x["combination"] for x in ranks})==5):
                output[name] = dict(ranked=[slim(x,("combination","odds")) for x in ranks],
                                    calculated_at=value.get("calculated_at") or row.get("calculated_at"),
                                    **slim(value,("source_slot","exacta_odds_at","high_odds_candidate")))
        else:
            candidate = selection(value,row)
            if candidate:
                output[name] = candidate
    return output


def odds_for(root,key,cut,now,values):
    """Only the selected combinations from the newest verified pre-cutoff book."""
    needed = {p["combination"] for p in values if p and p.get("combination")}
    prices = {}
    if not needed:
        return prices
    for slot in (8,9,10,15,20):
        planned = cut-timedelta(minutes=slot)
        if not needed or planned>now:
            continue
        try:
            rec = read_json(root/"timed"/key/f"{cut:%H%M}-{slot:02}.json",{})
            q = rec.get("pages",{}).get("odds3t",{})
            if rec.get("slot")!=slot or rec.get("deadline")!=cut.isoformat() or not review.verified(q,"odds3t",key,cut,now):
                continue
            at = review.stamp(q["fetched_at"])
            if q.get("closing") or not (planned<=at<=planned+timedelta(seconds=55)
                    and cut.replace(hour=0,minute=0)<=review.stamp(q["publisher_at"])<=at):
                continue
            for k in list(needed):
                v = q.get("odds",{}).get(k)
                if type(v) in (int,float) and 1<=v<float("inf"):
                    prices[k] = {"odds":v,"fetched_at":q["fetched_at"],"source_slot":slot}
                    needed.remove(k)
        except (ValueError,KeyError,TypeError,AttributeError,OSError):
            continue
    return prices


def source(path, day):
    try:
        data = read_json(path, {})
        return data if data.get("date")==day else {}
    except (ValueError, AttributeError, OSError):
        return {}


def assemble(folder, day, upcoming_rows, now, research=False, live_root=None):
    mapping = RESEARCH if research else LIVE
    docs = {k:source(folder/(name+".json"),day) for k,name in mapping.items()}
    wanted = {key for _,key in upcoming_rows}
    indices = {k:{r["key"]:r for r in (data.get("races") or []) if isinstance(r,dict) and r.get("key") in wanted}
               for k,data in docs.items()}
    packet = dict(schema=SCHEMA,date=day,virtual_only=True,scope="independent" if research else "live",
                  missing_sources=[k for k,d in docs.items() if not d],races=[])
    if not research:
        state = read_json(folder/"http_transport_state.json",{}) or {}
        until = state.get("pause_until_epoch",0)
        if (isinstance(until,(int,float)) and 0<until<253402214400
                and (until>now.timestamp() or state.get("reason") in
                     ("HTTP 401","HTTP 403","HTTP 429","browser access restricted"))):
            packet["collection"] = dict(
                status="paused" if until>now.timestamp() else "awaiting_index",
                reason=state.get("reason",""),
                retry_after_jst=datetime.fromtimestamp(until,review.JST).isoformat())
        saved = docs["exacta"].get("production_exclusion5") or {}
        if saved.get("policy")!=review.POLICY or saved.get("date")!=day:
            saved = {}
        lookup = {p["key"]:p for p in saved.get("races",[]) if isinstance(p,dict) and p.get("key") in wanted}
        scores = docs["exacta_score"]
        venues = {key[:2] for _,key in upcoming_rows}
        packet["exacta_metrics"] = dict(
            national={k:v for k,v in scores.get("metrics",{}).items() if k.endswith("_top5")},
            by_venue={v:{k:m for k,m in scores.get("by_venue",{}).get(v,{}).items() if k.endswith("_top5")}
                      for v in sorted(venues)})
    for cut,key in upcoming_rows:
        row = dict(key=key,cutoff=cut.isoformat(),deadline_jst=cut.strftime("%H:%M"),status="scheduled")
        packet["races"].append(row)
        if research:
            row["independent"] = methods(indices["independent"].get(key),key,cut,now)
            independent_race = indices["independent"].get(key,{})
            third_method = (independent_race.get("methods",{}) or {}).get("G_independent_positions",{})
            linked = third_method.get("third_linked_recovery") if isinstance(third_method,dict) else None
            if isinstance(linked,dict) and linked.get("status") == "ready":
                row["third_linked_recovery"] = linked
            x = indices["x20"].get(key,{})
            # x20_latest can lag while the independently written per-race file is
            # already complete.  Use the same-day per-race file as a strict
            # fallback, never a different day or a different cutoff.
            if not x or x.get("key") != key or x.get("cutoff") != cut.isoformat():
                fallback = folder/"x20_predictions"/key/f"{cut:%H%M}"/"X20_60d_venue_frozen.json"
                candidate = read_json(fallback,{}) or {}
                if candidate.get("key") == key and candidate.get("cutoff") == cut.isoformat():
                    x = candidate
            # Axis-first fallback: merge independently saved G-derived axes even when
            # the X20 body is still pending.  X20 status must not hide saved axes.
            axis_overlay={}
            axis_file = folder/"axis_predictions"/key/f"{cut:%H%M}"/"axis.json"
            axis_candidate = source(axis_file,day)
            if axis_candidate.get("key") == key and axis_candidate.get("cutoff") == cut.isoformat():
                axis_overlay = axis_candidate
                if not x or x.get("key") != key or x.get("cutoff") != cut.isoformat():
                    x = dict(axis_candidate)
            if x.get("cutoff")==cut.isoformat() and not x.get("retrospective") and x.get("display_enabled") is not False:
                data = slim(x,("calculated_at","trifecta","trio","exclusion24","exclusion","policy")) if eligible(x,key,cut,now) else {}
                for name in X20_FIELDS:
                    value = x.get(name)
                    if eligible(value,key,cut,now,x):
                        data[name] = value
                axis = x.get("production_axis8")
                if "production_fixed_axis" not in data and eligible(axis,key,cut,now,x):
                    data["production_axis8"] = slim(axis,("calculated_at","lanes","individual_top3","probability"))
                if axis_overlay:
                    for name in ("production_fixed_axis","production_axis8","exclusion","exclusion24"):
                        value = axis_overlay.get(name)
                        if value is not None:
                            data[name] = value
                    data["axis_saved_independently"] = True
                if data:
                    row["x20"] = data
            # A derived exacta saved before cutoff has independent provenance.
            exacta_x20 = x.get("research_exacta_x20")
            if (x.get("key")==key and x.get("cutoff")==cut.isoformat()
                    and eligible(exacta_x20,key,cut,now,x)):
                row.setdefault("x20",{})["research_exacta_x20"] = exacta_x20
            wanted_odds = list(row["independent"].values())
            top = row.get("x20",{}).get("trifecta")
            if isinstance(top,str) and TRIPLE.fullmatch(top):
                wanted_odds.append({"combination":top})
            if live_root is not None:
                row["trifecta_prices"] = odds_for(live_root,key,cut,now,wanted_odds)
        else:
            for name in ("flexible","exacta"):
                row[name] = methods(indices[name].get(key),key,cut,now,name=="exacta")
            selections = list(row["flexible"].values())
            row["trifecta_prices"] = odds_for(folder,key,cut,now,selections)
            p = lookup.get(key)
            if p and review.valid(p,key,cut,now):
                row["production_exclusion5"] = p
            else:
                row["exclusion5_pending"] = saved.get("waiting",{}).get(key,"not_saved")
    return packet


def publish(root, now, independent=None):
    """Rebuild the current three on actual input changes or a cutoff transition."""
    day = root.name
    if str(now.date()) != day:
        return False
    schedule = read_json(root/"schedule.json",{})
    if schedule.get("date")!=day or not isinstance(schedule.get("races"),dict):
        return False
    rows = upcoming(schedule,now)
    folder = independent/day if independent is not None else root
    target = folder/("next_research.json" if independent is not None else "next_races.json")
    previous = source(target,day)
    # While a previous collector is finishing its session, give readers the
    # same live view from the existing checkout. Never write to its branch.
    fallback = independent is not None and not (root/"next_races.json").is_file()
    # The independent job starts a new Python process per pass. Avoid reparsing
    # the full-day files when only the live heartbeat advanced.
    if (independent is not None and previous.get("schema")==SCHEMA
            and not previous.get("missing_sources") and fallback==("live_fallback" in previous)):
        try:
            sources = [folder/(f+".json") for f in RESEARCH.values()]
            sources.extend(folder/"axis_predictions"/key/f"{cut:%H%M}"/"axis.json" for cut,key in rows)
            sources.extend(folder/"x20_predictions"/key/f"{cut:%H%M}"/"X20_60d_venue_frozen.json" for cut,key in rows)
            sources.extend(p for _,key in rows for p in (root/"timed"/key).glob("*.json"))
            if fallback:
                sources.extend(root/(f+".json") for f in LIVE.values())
            if ([(r["cutoff"],r["key"]) for r in previous["races"]]==[(c.isoformat(),k) for c,k in rows]
                    and max(p.stat().st_mtime_ns for p in sources if p.is_file()) < target.stat().st_mtime_ns):
                return False
        except (KeyError,TypeError,OSError):
            pass
    packet = assemble(folder,day,rows,now,research=independent is not None,live_root=root)
    if fallback:
        mirror = assemble(root,day,rows,now)
        old = previous.get("live_fallback",{})
        mirror["updated_at"] = (old["updated_at"] if old.get("updated_at") and
                                {k:v for k,v in old.items() if k!="updated_at"}==mirror else now.isoformat())
        packet["live_fallback"] = mirror
    if packet == {k:v for k,v in previous.items() if k!="updated_at"}:
        return False
    packet["updated_at"] = now.isoformat()
    folder.mkdir(exist_ok=True,parents=True)
    fd, name = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as out:
            json.dump(packet,out,ensure_ascii=False,separators=(",",":"),allow_nan=False)
            out.write("\n")
        os.replace(name,target)
    finally:
        Path(name).unlink(missing_ok=True)
    return True


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("live",type=Path)
    parser.add_argument("independent",type=Path)
    args = parser.parse_args()
    at = datetime.now(review.JST)
    if publish(args.live/str(at.date()),at,args.independent):
        print("updated")

