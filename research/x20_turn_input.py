"""Turn study. Independent of X20 availability. Pre-start data and settlement are separate."""
from collections import defaultdict, Counter
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
import gzip
import json
import re

from x20_scene_source import (FIRST, LAST, LIVE, pins, snapshot, read, valid, entries, exhibition,
                              ts, norm, outcome, encode, digest)
from x20_rank_features import ordered, TRIPLES


def trial_start(raw):
    s = norm(raw).replace(" ", "").upper()
    m = re.fullmatch(r"(F)?(0?\.\d{2}|1\.\d{2})",s)
    if m:
        x = float(m[2])
        return -x if m[1] else x
    return None


def quotes(p, cut, at):
    if not valid(p, cut, at):
        return {}
    try:
        f, pub = ts(p["fetched_at"]), ts(p["publisher_at"])
        book = {s.replace("-",""):float(v) for s,v in p["odds"].items()}
        if (840 <= (cut-f).total_seconds() <= 960 and 840 <= (cut-pub).total_seconds() <= 1020
                and pub <= f and ordered(book,TRIPLES)):
            return book
    except (KeyError, AttributeError, ValueError, TypeError):
        pass
    return {}


def capture(d,k,cut,schedule,stamps):
    base = LIVE/"live"/d
    rev = cut.strftime("%H%M")
    pages = defaultdict(list)

    def add(path,source):
        saved = stamps.get(str(path.relative_to(LIVE)))
        if not saved or saved>cut.timestamp()-300:
            return
        obj = read(path)
        if source=="entry":
            pages["entry"].append((saved,obj))
        elif ts(obj.get("deadline")) == cut:
            for key,target in (("beforeinfo","ex"),("racelist","entry"),("odds3t","book")):
                p = obj.get("pages",{}).get(key)
                if p and (key!="odds3t" or source=="market"):
                    pages[target].append((saved,p))

    for folder in ("morning_entries","recovery_entries"):
        add(base/folder/(k+".json"), "entry")
    for path in sorted((base/"exhibition_live"/k).glob("*.json")):
        add(path,"ex")
    add(base/"timed"/k/(rev+"-15.json"),"market")

    def window(m):
        at = cut-timedelta(minutes=m)
        a = dict(entry=None,ex=None,st={},book={},weather=None,provenance={},
                 cut=cut.timestamp(),m=m,at=at.timestamp())
        for name,items in pages.items():
            eligible = [(saved,p) for saved,p in items if saved<=at.timestamp() and valid(p,cut,at)]
            for saved,p in sorted(eligible,key=lambda item:ts(item[1]["fetched_at"]),reverse=True):
                if name=="entry":
                    a["entry"] = entries(p)
                elif name=="ex":
                    ex = exhibition(p,d,k,schedule)
                    if ex:
                        a["ex"],a["weather"],a["weather_source"] = ex
                        a["st"] = {str(b["boat"]):trial_start(b.get("exhibition_st_raw"))
                                   for b in p["preview"]["boats"] if "boat" in b}
                else:
                    a["book"] = quotes(p,cut,at)
                if a[name]:
                    a["provenance"][name] = [saved,ts(p["fetched_at"]).timestamp()]
                    break
        return a

    early = window(8)
    if early["entry"] and early["ex"]:
        return early
    late = window(5)
    if any(late[f] and not early[f] for f in ("entry","ex")):
        return late
    if not any(early[f] for f in ("entry","ex","book")):
        return {"missing":"no_verified_input"}
    return early


def inputs():
    cache = Path("turn-archive")
    cache.mkdir(exist_ok=True)
    queues, files = defaultdict(list), {}
    signature = digest([Path(__file__).read_text(),Path("research/x20_scene_source.py").read_text()])
    for d,(ref,_) in pins().items():
        file = cache/(d+"-"+ref+"-"+signature+".gz")
        files[d] = file
        if not file.exists():
            queues[ref].append(d)
    for ref,days in queues.items():
        stamps = snapshot(LIVE,ref,days)
        for d in days:
            schedule = read(LIVE/"live"/d/"schedule.json").get("races")
            assert schedule, d
            data = {}
            for k,r in sorted(schedule.items()):
                assert k=="%02d-%02d" % (int(r["venue"]),int(r["race"]))
                if not r.get("deadline_jst"):
                    data[k]=[dict(missing="deadline"),dict(missing="deadline")]
                    continue
                cut = datetime.fromisoformat(d+"T"+r["deadline_jst"]+":00+09:00")
                a = capture(d,k,cut,schedule,stamps) if d>=FIRST else {}
                data[k] = [a,outcome(d,k,cut,stamps)]
            files[d].write_bytes(gzip.compress(encode(data),compresslevel=4,mtime=0))
    data = {d:json.loads(gzip.decompress(p.read_bytes())) for d,p in files.items()}
    prior = read(Path("research/results/x20_scene_20261231.json"))
    for d,(_,_,truth) in prior["date_hashes"].items():
        assert digest({k:y for k,(_,y) in data[d].items()}) == truth, d
    return data


def coverage(data):
    counts = Counter()
    for d,rows in data.items():
        if not FIRST <= d <= LAST:
            continue
        for a,y in rows.values():
            counts["scheduled"] += 1
            if "missing" in a:
                counts[a["missing"]] += 1
                continue
            assert a["m"] in (8,5) and a["at"]==a["cut"]-60*a["m"]
            assert all(0<max(v)<=a["at"] for v in a["provenance"].values())
            counts["T"+str(a["m"])] += 1
            counts["matched"] += "w" in y
            counts["style"] += bool(y.get("style"))
            counts["complete_st"] += sum(t is not None and isfinite(t) for t in a["st"].values())==6
            for field in ("entry","ex","weather","book"):
                counts[field] += bool(a[field])
    return counts


if __name__=="__main__":
    data = inputs()
    c = coverage(data)
    assert c["scheduled"]==3648 and c["matched"] and c["ex"] and c["book"]
    print("TURN supply",encode(c).decode())
    print("TURN source",digest(data))
    print("REP complete true")
