"""Fixed 800 yen experiments. No changes to production decisions or the forward runner."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import x20_scene_source as src
from x20_turn_input import quotes
from x20_prior_test import slate
from x20_replay_cash import row, settle, summary

LIVE_REF = "248aeb6c1b3c4d8e7beedfc028dce738a6d546d1"
DAY = "2027-01-01"
JST = timezone(timedelta(hours=9))


def portfolios(base, book):
    """Each slot is a 100 yen unit. Doubling transfers one, with no additional spend."""
    result = dict.fromkeys(("original", "swap", "samehead", "transfer", "last"), base)
    if len(book) != 120 or not all(t in book for t in base):
        return result
    short = min(base, key=lambda t:(book[t],t))
    if book[short] >= 8:
        return result
    def replace(method, old, new):
        result[method] = [new if t == old else t for t in base]
    pool = sorted((t for t in book if t not in base and book[t] >= 8),key=lambda t:(book[t],t))
    if pool:
        replace("swap", short, pool[0])
    same = [t for t in pool if t[0] == short[0]]
    if same and book[short] < 6:
        replace("samehead", short, same[0])
    if book[short] > 4:  # two units would exceed 800 yen at T-15
        replace("transfer", max(base,key=lambda t:(book[t],t)), short)
        replace("last", next(t for t in reversed(base) if t != short), short)
    return result


def tickets(e, bets):
    assert len(bets) == 8 and 7 <= len(set(bets)) <= 8
    return row(e, bets, e["pay"] * bets.count(e["w"]))


def production():
    src.LIVE = Path("closing")
    stamps = src.snapshot(src.LIVE,LIVE_REF,[DAY])
    live = src.read(Path("decisions")/DAY/"wall8.json")
    checks = Counter()
    for k,z in sorted(live["races"].items()):
        if k in live["cancelled"] or not z.get("result"):
            continue
        cut = datetime.fromtimestamp(z["cut"],JST)
        at = cut - timedelta(minutes=z["m"])
        key = f"live/{DAY}/timed/{k}/{cut:%H%M}-15.json"
        book = {}
        if z["book"] and not z.get("route") and 0 < stamps.get(key,0) <= at.timestamp():
            raw = src.read(src.LIVE/key)
            if src.ts(raw.get("deadline")) == cut:
                book = quotes(raw.get("pages",{}).get("odds3t",{}),cut,at)
            if book:
                assert all(book[t] == z["odds"][t] for t in z["p"])
        checks["eligible" if book else "unchanged"] += 1
        y = src.outcome(DAY,k,cut,stamps)
        assert y.get("w") == z["win"],(k,y.get("missing"))
        r = settle(dict(y,day=DAY,v=k[:2]),z["p"])
        assert [int(r[4]>0),r[2],r[3]] == z["result"] and r[5] == z.get("refund",0),k
        yield DAY,k,z["p"],book,z["odds"],y
    print("LIVE",dict(checks),"unsaved",live["unsaved"],"cancelled",len(live["cancelled"]))


def archive():
    for d,k,base,q,_,y in slate():
        if d < DAY:
            book = q["x"].get("book") or {}
            yield d,k,base,book,book,y
    yield from production()


def stats(rs):
    return summary(rs) + [sum(r[3]>r[2] for r in rs),
                          sum(0<r[4] and r[3]<r[2] for r in rs),
                          sum(r[4]>0 and r[3]==r[2] for r in rs)]


def run():
    groups = defaultdict(lambda:defaultdict(list))
    switches = Counter()
    band = defaultdict(Counter)
    coverage = Counter()
    for d,k,base,book,shown,y in archive():
        period = "jan" if d==DAY else "dec"
        assert len(set(base)) == len(base) == 8
        coverage[period,"rows"] += 1
        candidates = portfolios(base,book)
        if not y.get("w"):
            continue
        e = dict(y,day=d,v=k[:2])
        pre = settle(e,base)
        keys = [period,"v"+k[:2]] if period=="dec" else ["jan"]
        if period=="dec":
            keys.append("early" if d<"2026-12-19" else "mid" if d<"2026-12-25" else "late")
        for name,bets in candidates.items():
            r = tickets(e,bets)
            if name=="original":
                assert pre==r
            for group in keys:
                groups[group][name].append(r)
                switches[group,name] += bets!=base
        quote = shown.get(e["w"]) if pre[4] else None
        if pre[4]:
            label = "missing" if not quote else "lt8" if quote<8 else "lt10" if quote<10 else "10plus"
            band[period,label].update(n=1,loss=pre[3]<800,flat=pre[3]==800,win=pre[3]>800)
        coverage[period,"marked"] += any(0<shown.get(t,0)<8 for t in base)
    print("COVER",dict(coverage))
    for (group,label),c in sorted(band.items()):
        print("BAND",group,label,c["n"],c["loss"],c["flat"],c["win"])
    for g in ("dec","early","mid","late","jan"):
        for name,rs in groups[g].items():
            print("NET",g,name,switches[g,name],*stats(rs))
    assert summary(groups["dec"]["original"])[:2]==[3755,1781]
    assert summary(groups["jan"]["original"])[:6]==[143,58,40.56,114400,75740,-38660]
    for name,rs in groups["dec"].items():
        daily = Counter()
        venue = Counter()
        for a,b in zip(rs,groups["dec"]["original"]):
            daily[a[0]] += a[3]-b[3]
            venue[a[1]] += a[3]-b[3]
        for key,c in (("days",daily),("venues",venue)):
            print("PAIR",name,key,len(c),sum(x>0 for x in c.values()),sum(x<0 for x in c.values()),min(c.values()),max(c.values()))
    for g in sorted(k for k in groups if k.startswith("v")):
        print("VENUE",g,*stats(groups[g]["original"]),*[summary(rs)[5] for rs in groups[g].values()])


if __name__ == "__main__":
    run()
