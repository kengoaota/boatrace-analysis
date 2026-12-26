#!/usr/bin/env python3
"""Independent five exacta models, fixed rules, retrospective shadow only."""
import argparse, json, math, re, unicodedata, itertools, random
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
PAIRS=list(itertools.permutations(range(1,7),2))
MODELS=("market15","exhibition","racer_ability","motor","venue_history")
# Structural lane offset, not another model's predictions or market inputs.
LANE=(0,1.25,.35,.15,-.1,-.35,-.6)
def read(p):
    try: return json.loads(p.read_text(encoding="utf8"))
    except (OSError,ValueError): return {}
def ts(x):
    try: return datetime.fromisoformat(x)
    except (ValueError,TypeError): return None
def valid(page,cut,at):
    try:
        return page.get("status")=="saved" and ts(page["deadline"])==cut and cut.replace(hour=0,minute=0)<=ts(page["fetched_at"])<=at and not page.get("closing",False)
    except (KeyError,TypeError): return False
def settled(p):
    raw=read(p)
    if raw.get("status")!="confirmed":return None
    wins={}
    for tab in raw.get("tables",[]):
        mode=""
        for row in tab:
            c=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not c:continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",c[0]):mode=c.pop(0)
            elif not c[0]:c.pop(0)
            if mode=="2連単" and len(c)>=2:
                k=tuple(map(int,re.findall("[1-6]",c[0])));v=re.sub("[^0-9]","",c[1])
                if k in PAIRS and v:wins[k]=int(v)
    return wins or None
def select_top(scores):
    return sorted(scores,key=lambda p:(-scores[p],p))[:5]
def pl(scores):
    w={i:math.exp(max(-20,min(20,scores[i]))) for i in range(1,7)}
    s=sum(w.values())
    return { (i,j):w[i]/s*w[j]/(s-w[i]) for i,j in PAIRS}
def entry_features(p):
    ans={}
    for row in (p.get("tables") or [[]])[0]:
        try:
            i=int(unicodedata.normalize("NFKC",row[0]))
            if not 1<=i<=6 or not re.match(r"\d{4}\s*/",row[2]):continue
            win,top2,top3=map(float,row[4].split())
            mw,m2,m3=map(float,row[6].split())
            grade=re.search(r"/\s*(A1|A2|B1|B2)",row[2]).group(1)
            if not 0<win<=10 or not 0<=top2<=100 or not 0<m2<=100 or not 0<m3<=100:continue
            ans[i]=(win,top2,grade,m2,m3)
        except (ValueError,TypeError,IndexError,AttributeError):continue
    return ans if set(ans)==set(range(1,7)) else None
def ex_features(p):
    ans={}
    for b in (p.get("preview") or {}).get("boats",[]):
        try:
            i=int(b["boat"]);t=float(b["exhibition_time"]);c=int(b["exhibition_course"])
            if not 5<t<9 or not 1<=c<=6:continue
            ans[i]=(t,c)
        except (KeyError,TypeError,ValueError):continue
    return ans if set(ans)==set(range(1,7)) and len({x[1] for x in ans.values()})==6 else None
def forecast(root,key,cut,global_counts,venue_counts):
    at=cut-timedelta(minutes=7);rev=cut.strftime("%H%M")
    recs=[read(p) for p in sorted((root/"timed"/key).glob(rev+"-*.json"))]
    pages=[r.get("pages",{}) for r in recs if ts(r.get("deadline"))==cut]
    entry=[read(root/f/(key+".json")) for f in ("morning_entries","recovery_entries")]+[p.get("racelist",{}) for p in pages]
    exhibit=[read(p).get("pages",{}).get("beforeinfo",{}) for p in (root/"exhibition_live"/key).glob("*.json")]+[p.get("beforeinfo",{}) for p in pages]
    def latest(ps,parser):
        for x in sorted((x for x in ps if valid(x,cut,at)),key=lambda x:ts(x["fetched_at"]),reverse=True):
            d=parser(x)
            if d:return d
        return None
    e=latest(entry,entry_features);x=latest(exhibit,ex_features)
    out={}
    rec=read(root/"timed"/key/(rev+"-15.json"))
    q=rec.get("pages",{}).get("odds2tf",{}).get("exacta",{})
    if valid(q,cut,at):
        try:
            f=ts(q["fetched_at"]);pub=ts(q["publisher_at"])
            book={tuple(map(int,k.split("-"))):float(v) for k,v in q["odds"].items()}
            if set(book)==set(PAIRS) and all(math.isfinite(v) and v>=1 for v in book.values()) and 840<=(cut-f).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and pub<=f:
                out["market15"]=select_top({k:1/v for k,v in book.items()})
        except (ValueError,TypeError,KeyError): pass
    if x:
        mean=sum(t for t,c in x.values())/6
        out["exhibition"]=select_top(pl({i:LANE[c]+7*(mean-t) for i,(t,c) in x.items()}))
    if e:
        grade_bonus={"A1":.32,"A2":.16,"B1":0,"B2":-.16}
        out["racer_ability"]=select_top(pl({i:LANE[i]+.35*(v[0]-5)+.018*(v[1]-35)+grade_bonus[v[2]] for i,v in e.items()}))
        out["motor"]=select_top(pl({i:LANE[i]+.035*(v[3]-35)+.012*(v[4]-50) for i,v in e.items()}))
    if sum(global_counts.values())>=100:
        prior={k:(global_counts[k]+1)/(sum(global_counts.values())+30) for k in PAIRS}
        out["venue_history"]=select_top({k:venue_counts[k]+60*prior[k] for k in PAIRS})
    return out
def summarize(rows):
    if not rows:return {"races":0}
    n=len(rows);wins=sum(r[1]>0 for r in rows);ret=sum(r[1] for r in rows);stake=500*n
    high=sum(sorted((r[1] for r in rows),reverse=True)[:3])
    return {"races":n,"hits":wins,"hit_pct":round(wins/n*100,2),"roi_pct":round(ret/stake*100,2),"profit":ret-stake,"roi_without_top3_pct":round((ret-high)/stake*100,2)}
def block_mc(rows):
    g=defaultdict(list)
    for day,ret in rows:g[day].append(ret)
    blocks=[(sum(v),500*len(v)) for v in g.values()]
    if not blocks:return None
    rng=random.Random(20261226); sims=[]
    for _ in range(10000):
        sample=rng.choices(blocks,k=len(blocks))
        sims.append(100*sum(x[0] for x in sample)/sum(x[1] for x in sample))
    sims.sort()
    return {"p05":round(sims[500],2),"median":round(sims[5000],2),"p95":round(sims[9500],2),"share_ge100_pct":round(sum(x>=100 for x in sims)/100,2)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);a=ap.parse_args()
    gc=Counter();vc=defaultdict(Counter);rows=defaultdict(list);common=defaultdict(list);coverage=Counter();overlap=defaultdict(list);base=defaultdict(list);common_dates=set();eval_dates=set();missing=Counter()
    for root in sorted(a.root.iterdir()):
        day=root.name
        if not root.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",day) or day>"2026-12-25":continue
        schedule=read(root/"schedule.json").get("races",{})
        if not isinstance(schedule,dict):schedule={}
        results={p.stem:settled(p) for p in (root/"results").glob("*.json")}
        results={k:v for k,v in results.items() if v}
        market=read(root/"exacta_latest.json")
        old={r.get("key"):r.get("methods",{}) for r in market.get("races",[]) if isinstance(r,dict)}
        for key,w in sorted(results.items()):
            if day<"2026-12-01":continue
            coverage["all_settled"]+=1;eval_dates.add(day)
            try:cut=datetime.fromisoformat(day+"T"+schedule[key]["deadline_jst"]+":00+09:00")
            except (KeyError,TypeError,ValueError):missing["schedule"]+=1;continue
            models=forecast(root,key,cut,gc,vc[key[:2]])
            for m,picks in models.items():
                rows[m].append((day,sum(w.get(p,0) for p in picks)));coverage[m]+=1
            if set(models)!=set(MODELS):continue
            common_dates.add(day)
            for m,picks in models.items():common[m].append((day,sum(w.get(p,0) for p in picks)))
            for m,n in itertools.combinations(MODELS,2):
                l,r=set(models[m]),set(models[n]);overlap[m+" / "+n].append(len(l&r)/len(l|r))
            for m,item in old.get(key,{}).items():
                if not isinstance(item,dict):continue
                try:
                    when=ts(item.get("calculated_at"))
                    picks=[tuple(map(int,p["combination"].split("-"))) for p in item["ranked"]]
                    if when and when<cut and len(set(picks))==5 and all(p in PAIRS for p in picks):base[m].append((day,sum(w.get(p,0) for p in picks)))
                except (ValueError,TypeError,KeyError):continue
        # Only completed previous calendar days feed history.
        for key,w in results.items():
            for p in w:gc[p]+=1;vc[key[:2]][p]+=1
    report={"period":["2026-12-01","2026-12-25"],"coverage":dict(coverage),"missing":dict(missing),"days":len(eval_dates),"common_days":len(common_dates),"all_available":{m:summarize(rows[m]) for m in MODELS},"same_races":{m:{**summarize(common[m]),"early":summarize([r for r in common[m] if r[0]<="2026-12-18"]),"late":summarize([r for r in common[m] if r[0]>"2026-12-18"]),"day_block_mc":block_mc(common[m])} for m in MODELS},"mean_jaccard":{k:round(sum(v)/len(v),3) for k,v in overlap.items()},"existing_on_common_when_available":{m:summarize(v) for m,v in base.items()},"production_change":False}
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    assert len(select_top(pl({i:0 for i in range(1,7)})))==5
    assert summarize([("d",1000),("d",0)])["roi_pct"]==100
    main()
