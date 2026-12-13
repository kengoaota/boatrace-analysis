"""Research-only two-order replay; official payouts, prior-day training, no live writes."""
import argparse
import collections as C
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata
from model import archives

PAIRS = list(itertools.permutations(range(1,7),2))
TRIPLES = list(itertools.permutations(range(1,7),3))
START, END = dt.date(2026,1,1), dt.date(2026,12,13)

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)

def read(ref, path):
    return git("show", ref+":"+path)

def obj(ref, path):
    return json.loads(read(ref,path))

def norm(x):
    return unicodedata.normalize("NFKC",str(x)).strip()

def pair(x):
    z = tuple(map(int,re.findall("[1-6]",str(x))))
    return z[:2] if len(z) in (2,3) and len(set(z))==len(z) else None

def metric():
    return dict(n=0,points=0,hits=0,paid=0,max_paid=0)

def record(m, tickets, winner, yen):
    tickets = set(tickets) & set(PAIRS)
    if not tickets:
        return
    m["n"]+=1
    m["points"]+=len(tickets)
    if winner in tickets:
        m["hits"]+=1
        m["paid"]+=yen
        m["max_paid"]=max(m["max_paid"],yen)

def finish(m):
    n, p, y = m["n"],m["points"],m["paid"]
    return dict(m,stake=100*p,profit=y-100*p,roi=round(y/p,5) if p else None,
        hit_pct=round(100*m["hits"]/n,5) if n else None,
        mean_hit_odds=round(y/(100*m["hits"]),5) if m["hits"] else None,
        largest_hit_share=round(m["max_paid"]/y,5) if y else None)

def score(store,name,day,venue,tickets,winner,yen):
    for bucket in ("overall",day[:7],f"venue_{venue:02d}"):
        record(store[name][bucket],tickets,winner,yen)

def strict_k(lanes,pay):
    if len(lanes)!=6 or sorted(str(x[1]) for x in lanes.values())!=list("123456"):
        return None
    wins=pay.get("２連単",{})
    if len(wins)!=1:
        return None
    t,y=next(iter(wins.items()))
    order=tuple(l for pos in (1,2) for l,x in lanes.items() if x[1]==pos)
    return (t,y) if t==order and t in PAIRS and y>=70 else None

def strict_live(raw):
    if raw.get("status")!="confirmed":
        return None
    tables=raw.get("tables",[])
    payout=[]; order=[]
    for table in tables:
        if not table or not table[0]: continue
        title=norm(table[0][0])
        if title=="返還" and any(norm(v) for row in table[1:] for v in row):
            return None
        if title=="着":
            order=[(norm(r[0]),norm(r[1])) for r in table[1:] if len(r)>=2 and norm(r[0])]
        if title=="勝式":
            active=False
            for r in table[1:]:
                if len(r)<3: continue
                if norm(r[0]): active=norm(r[0])=="2連単"
                if active:
                    t=pair(norm(r[1]))
                    y=re.sub("[^0-9]","",norm(r[2]))
                    if t and y: payout.append((t,int(y)))
    if len(order)!=6 or sorted(x[0] for x in order)!=list("123456") or len(set(x[1] for x in order))!=6:
        return None
    if len(set(payout))!=1: return None
    t,y=payout[0]
    actual=tuple(int(x[1]) for x in sorted(order)[:2] if x[1] in "123456" and x[1])
    return (t,y) if t==actual and y>=70 else None

def collect(refs, live, start, end):
    indexes={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs}
    lp=set(git("ls-tree","-r","--name-only",live,"live").decode().splitlines())
    days={}; allrows={}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"result.lzh"
        for k in range((end-start).days+1):
            d=start+dt.timedelta(days=k); day=str(d)
            name=f"raw/{day}/K{d:%y%m%d}.lzh"
            info=dict(listed=0,scored=0,excluded=0,source=None)
            rows={}
            for ref in refs:
                if name not in indexes[ref]: continue
                data=read(ref,name)
                manifest=f"raw/{day}/manifest.json"
                if manifest in indexes[ref]:
                    expected=obj(ref,manifest).get("files",{}).get("K",{}).get("sha256")
                    if expected and hashlib.sha256(data).hexdigest()!=expected:
                        raise ValueError("SHA mismatch "+day)
                p.write_bytes(data)
                result=archives.results(archives.text(p))
                info.update(source=ref,listed=len(result))
                for key,(lanes,pay,method) in result.items():
                    hit=strict_k(lanes,pay)
                    if hit: rows[key]=hit
                break
            if info["source"] is None:
                prefix=f"live/{day}/results/"
                paths=sorted(x for x in lp if x.startswith(prefix) and re.fullmatch(r"\d\d-\d\d\.json",x[len(prefix):]))
                if paths:
                    info.update(source=live,listed=len(paths))
                for path in paths:
                    raw=obj(live,path)
                    key=tuple(map(int,Path(path).stem.split("-")))
                    if key!=(int(raw["venue"]),int(raw["race"])): continue
                    hit=strict_live(raw)
                    if hit: rows[key]=hit
            info.update(scored=len(rows),excluded=info["listed"]-len(rows))
            days[day]=info
            allrows[day]=rows
    return days,allrows

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out",default="nirentan_annual.json")
    a.add_argument("--archive",nargs="+",default=["origin/boatrace-data","origin/research-archive"])
    a.add_argument("--live",default="origin/boatrace-live")
    a.add_argument("--research",default="origin/research-independent-live")
    a.add_argument("--start",type=dt.date.fromisoformat,default=START)
    a.add_argument("--end",type=dt.date.fromisoformat,default=END)
    args=a.parse_args()
    refs=[git("rev-parse",r).decode().strip() for r in args.archive]
    live=git("rev-parse",args.live).decode().strip()
    research=git("rev-parse",args.research).decode().strip()
    days,rows=collect(refs,live,args.start,args.end)
    metrics=C.defaultdict(lambda:C.defaultdict(metric))
    national=C.Counter(); venues=C.defaultdict(C.Counter)
    payouts=[]; distribution=C.Counter()
    for day,races in rows.items():
        for (v,r),(winner,y) in races.items():
            payouts.append(y)
            distribution[str(winner)]+=1
            def s(name,t):score(metrics,name,day,v,t,winner,y)
            for t in PAIRS:s("fixed_"+"".join(map(str,t)),[t])
            s("fixed_12_13",[(1,2),(1,3)])
            s("fixed_12_reverse",[(1,2),(2,1)])
            s("fixed_first1",[t for t in PAIRS if t[0]==1])
            s("all30",PAIRS)
            # Only results strictly before this race day; no payout-based tuning.
            if sum(national.values())>=1000:
                ranks=sorted(PAIRS,key=lambda t:(-national[t],t))
                denom=sum(national.values())
                vrank=sorted(PAIRS,key=lambda t:(-(venues[v][t]+100*national[t]/denom),t))
                for n in (1,2,3,4,5,6,8,10,12,20,30):
                    s(f"prior_national_top{n}",ranks[:n])
                    s(f"prior_venue_top{n}",vrank[:n])
        for (v,r),(winner,y) in races.items():
            national[winner]+=1;venues[v][winner]+=1
    # Existing stored predictions are scored separately from the year-long benchmark.
    rp=set(git("ls-tree","-r","--name-only",research).decode().splitlines())
    lp=set(git("ls-tree","-r","--name-only",live,"live").decode().splitlines())
    models=("trifecta","odds_free_trifecta","flexible_market_trifecta","exhibition14_dual")
    skipped=C.Counter()
    for day,races in rows.items():
        def join(name,key,tickets):
            if not key or key not in races:
                skipped[name]+=1;return
            winner,y=races[key];score(metrics,name,day,key[0],tickets,winner,y)
        def k(x):
            try:return tuple(map(int,x.split("-")))
            except (AttributeError,ValueError):return None
        for model in models:
            path=f"live/{day}/{model}_backtest_day.json"
            if path not in lp:continue
            a=obj(live,path)
            seen=set()
            for row in a.get("races",[])+a.get("provisional_races",[]):
                p=pair(row.get("combination",row.get("trifecta","")))
                key=k(row.get("key")); mode=row.get("mode","")
                name=f"stored_reference/{model}/{mode}"
                if (name,key) in seen:continue
                seen.add((name,key))
                if p:join(name,key,[p])
        path=f"{day}/score.json"
        if path in rp:
            seen=set()
            for row in obj(research,path).get("races",[]):
                key=k(row.get("key"));p=pair(row.get("trifecta",""))
                name="research_reference/"+str(row.get("model"))+"/"+str(row.get("history_status"))
                if (name,key) in seen:continue
                seen.add((name,key))
                if p:join(name,key,[p])
        path=f"{day}/x20_latest.json"
        if path not in rp:continue
        seen=set()
        for row in obj(research,path).get("races",[]):
            key=k(row.get("key"))
            if row.get("status")!="saved" or key in seen:continue
            seen.add(key)
            p=pair(row.get("trifecta",""))
            if p:join("x20_reference/top1",key,[p])
            ex=row.get("exclusion24",{})
            removed=[x.get("lane") for x in ex.get("excluded",[])]
            for n in (1,2):
                if len(removed)>=n:join(f"x20_reference/exclude{n}",key,[t for t in PAIRS if not set(t)&set(removed[:n])])
            for i,fp in enumerate(ex.get("fixed_pairs",[])[:3],1):
                lanes=fp.get("lanes",[])
                if len(set(lanes))==2:join(f"x20_reference/fixed{i}",key,list(itertools.permutations(lanes,2)))
            ax=row.get("production_axis8") or {}
            for field in ("tickets","tickets12","tickets24"):
                if ax.get(field):join("axis_reference/"+field,key,[pair(t) for t in ax[field]])
            high=row.get("research_high_forward") or {}
            for band,b in high.get("bands",{}).items():
                ts=[pair(t.get("combination")) for t in b.get("tickets",[])]
                if ts:join("high_3t_band_reference/"+band,key,ts)
    payouts.sort()
    n=len(payouts)
    result=dict(research_only=True,production_eligible=False,range=[str(args.start),str(args.end)],
        input_sha=dict(archives=refs,live=live,research=research),days=days,
        total_listed=sum(d["listed"] for d in days.values()),total_scored=n,
        missing_days=[day for day,d in days.items() if d["source"] is None],
        average_winning_odds=sum(payouts)/(100*n) if n else None,
        median_winning_odds=(payouts[(n-1)//2]+payouts[n//2])/200 if n else None,
        models={name:{k:finish(v) for k,v in buckets.items()} for name,buckets in metrics.items()},
        unmatched=dict(skipped),limitations=["normal six-finisher races only; refund and missing cases excluded and counted",
        "stored forecast conversions are reference cohorts, not verified 10-minute predictions",
        "prior-frequency baselines are new chronological benchmarks, not replicas of original models",
        "no current two-order odds or original model full-year replay; absent methods must remain unreported"])
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("range","total_listed","total_scored","missing_days","average_winning_odds","median_winning_odds")},ensure_ascii=False))

if __name__=="__main__":
    main()
