"""Read-only retrospective replay of the two frozen market references.
Third-party reported timestamps and verified live timestamps stay separate."""
import collections as C,datetime as dt,gzip,hashlib,itertools,json,math,re,tempfile
from pathlib import Path
from model import archives as ar
from nirentan_annual import git,read,obj,collect
from exacta_history_saved_audit import clock,schedule
PAIRS=set(itertools.permutations(range(1,7),2))
TRIPLES=set(itertools.permutations(range(1,7),3))
def odds(raw,expected):
    out={}
    for k,v in (raw or {}).items():
        s=str(k).strip()
        if not re.fullmatch(r"[1-6](?:[-=→_－−]?[1-6]){1,2}",s):continue
        t=tuple(map(int,re.findall("[1-6]",s)))
        if t not in expected:continue
        try:
            if isinstance(v,bool):continue
            n=float(v)
        except (TypeError,ValueError):continue
        if not math.isfinite(n) or n<1:continue
        if t in out:return {}
        out[t]=n
    return out if set(out)==expected else {}
def ranking(q,triples=False):
    w={k:1/v for k,v in q.items()}
    if triples:
        a=C.defaultdict(float)
        for k,v in w.items():a[k[:2]]+=v
        w=a
    return sorted(w,key=lambda k:(-w[k],k))
def metric(rows,n):
    paid=[y if t in r[:n] else 0 for r,t,y in rows]
    count=len(rows);stake=100*n*count;revenue=sum(paid);hits=sum(x>0 for x in paid)
    top=sorted(paid,reverse=True)[:3];removed=sum(x>0 for x in top)
    return dict(races=count,hits=hits,stake=stake,paid=revenue,profit=revenue-stake if count else None,
        hit_pct=100*hits/count if count else None,roi=100*revenue/stake if stake else None,
        roi_without_top3_payouts=100*(revenue-sum(top))/(stake-100*n*removed) if count>removed else None)
def main():
    hist=git("rev-parse","origin/odds-history-import").decode().strip()
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive")]
    live=git("rev-parse","origin/boatrace-live").decode().strip()
    ix={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs}
    lp=set(git("ls-tree","-r","--name-only",live,"live").decode().splitlines())
    paths=sorted(p for p in git("ls-tree","-r","--name-only",hist,"historical-odds").decode().splitlines() if re.fullmatch(r"historical-odds/2026-\d\d-\d\d\.json\.gz",p))
    days,results=collect(refs,live,dt.date(2026,9,1),dt.date(2026,12,14))
    groups=C.defaultdict(list);counts=C.Counter();monthly=C.defaultdict(list);venue=C.defaultdict(list)
    def add(cohort,day,key,q,t):
        outcome=results.get(day,{}).get(key)
        if not outcome:counts[cohort+"_no_strict_result"]+=1;return
        winner,y=outcome;r=ranking(q)
        groups[cohort+"_exacta_all"].append((r,winner,y))
        monthly[(cohort,day[:7])].append((r,winner,y))
        venue[(cohort,key[0])].append((r,winner,y))
        if t:
            groups[cohort+"_paired_exacta"].append((r,winner,y))
            groups[cohort+"_paired_trifecta_marginal"].append((ranking(t,True),winner,y))
        else:counts[cohort+"_no_full_trifecta_same_time"]+=1
    with tempfile.TemporaryDirectory() as tmp:
        bp=Path(tmp)/"b.lzh"
        for path in paths:
            day=Path(path).name[:10];d=dt.date.fromisoformat(day)
            man=obj(hist,path.replace(".json.gz",".manifest.json"))
            blob=read(hist,path)
            if hashlib.sha256(blob).hexdigest()!=man["sha256"]:raise ValueError("archive SHA mismatch "+day)
            cutoffs={};sp=f"live/{day}/schedule.json"
            if sp in lp:
                for k,r in obj(live,sp).get("races",{}).items():
                    if r.get("deadline_status")=="official_index" and clock(r.get("deadline_jst")) is not None:cutoffs[k]=r["deadline_jst"]
            name=f"raw/{day}/B{d:%y%m%d}.lzh"
            for ref in refs:
                if name not in ix[ref]:continue
                b=read(ref,name);mf=f"raw/{day}/manifest.json"
                if mf in ix[ref]:
                    h=obj(ref,mf).get("files",{}).get("B",{}).get("sha256")
                    if h and hashlib.sha256(b).hexdigest()!=h:raise ValueError("B SHA mismatch")
                bp.write_bytes(b)
                for k,v in schedule(ar.text(bp)).items():cutoffs.setdefault(k,v)
                break
            seen=set()
            for r in json.loads(gzip.decompress(blob)).get("races",[]):
                if r["date"]!=day:raise ValueError("race day mismatch")
                key=(int(r["venue"]),int(r["race"]))
                if key in seen:raise ValueError("duplicate race")
                seen.add(key);counts["history_races"]+=1
                cut=clock(cutoffs.get(f"{key[0]:02}-{key[1]:02}"))
                if cut is None:continue
                series=r.get("series",{})
                a=series.get("umatan",{}).get("observations",[])
                b=series.get("tierce",{}).get("observations",[])
                eligible=[]
                for x in a:
                    label=x.get("time");at=clock(label)
                    if x.get("final") or at is None or not 540<=cut-at<=660:continue
                    q=odds(x.get("odds"),PAIRS)
                    if q:eligible.append((abs(cut-at-600),at,label,q))
                if not eligible:continue
                _,at,label,q=min(eligible,key=lambda x:(x[0],x[1]))
                matches=[odds(x.get("odds"),TRIPLES) for x in b if not x.get("final") and clock(x.get("time"))==at]
                complete=[x for x in matches if x]
                t=complete[0] if complete and all(x==complete[0] for x in complete) else {}
                counts["history_complete_exacta_10_window"]+=1
                if t:counts["history_paired_books"]+=1
                add("history_reported",day,key,q,t)
    def timestamp(x):return dt.datetime.fromisoformat(x)
    def book(x,keys,cut,explicit=False):
        try:
            a=timestamp(x["fetched_at"]);p=timestamp(x["publisher_at"])
            if x.get("status")!="saved" or x.get("closing",False) or (explicit and x.get("closing") is not False) or timestamp(x["deadline"])!=cut or not (540<=(cut-a).total_seconds()<=660 and 540<=(cut-p).total_seconds()<=660 and p<=a<cut):return {}
            return odds(x["odds"],keys)
        except (TypeError,KeyError,ValueError):return {}
    for path in sorted(lp):
        m=re.fullmatch(r"live/(2026-\d\d-\d\d)/timed/(\d\d)-(\d\d)/(\d{4})-10\.json",path)
        if not m or m[1]<"2026-12-14":continue
        day=m[1];key=(int(m[2]),int(m[3]));r=obj(live,path)
        try:
            cut=timestamp(r["deadline"]);s=obj(live,f"live/{day}/schedule.json")["races"][f"{key[0]:02}-{key[1]:02}"]
            if r["slot"]!=10 or s["deadline_jst"].replace(":","")!=m[4] or cut.date().isoformat()!=day or cut.strftime("%H%M")!=m[4]:continue
        except (KeyError,TypeError,ValueError):continue
        q=book(r.get("pages",{}).get("odds2tf",{}).get("exacta",{}),PAIRS,cut,True)
        if not q:continue
        counts["live_complete_exacta_10_window"]+=1
        t=book(r.get("pages",{}).get("odds3t",{}),TRIPLES,cut)
        if t:counts["live_paired_books"]+=1
        add("live_verified_snapshot_replay",day,key,q,t)
    names=[f"{c}_{m}" for c in ("history_reported","live_verified_snapshot_replay") for m in ("exacta_all","paired_exacta","paired_trifecta_marginal")]
    out=dict(range=[paths[0].split("/")[-1][:10],paths[-1].split("/")[-1][:10]],source_refs=dict(history=hist,official=refs,live=live),coverage=dict(counts),
        metrics={k:{str(n):metric(groups[k],n) for n in (1,3,5)} for k in names},
        monthly={f"{c}/{d}":{str(n):metric(rows,n) for n in (1,3,5)} for (c,d),rows in monthly.items()},
        by_venue={f"{c}/{v:02}":{str(n):metric(rows,n) for n in (1,3,5)} for (c,v),rows in venue.items()},
        limitations=["Retrospective replay, not previously saved predictions. Historical third-party clock labels compared with official scheduled cutoff, not independent capture proof.","Only complete matrices and official normal six-finisher results. No closing substitution. Compare marginal only on same-time paired complete 120 and 30 quotes.","No model selection or live promotion; top 1/3/5 fixed before replay. Missing data and current-day unconfirmed results excluded."])
    Path("exacta_reference_replay.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("EXACTA_REPLAY",json.dumps({k:out[k] for k in ("range","coverage","metrics","monthly","limitations")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
