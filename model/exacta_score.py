"""Shared saved-exacta settlement: no forecasting, no network, same national/local cohort."""
import argparse,datetime,itertools,json,re,subprocess,unicodedata
from functools import lru_cache
from pathlib import Path
from . import exacta_exclusion as exclusion
from zoneinfo import ZoneInfo
POLICY="exacta-market-marginal-shadow-v1"
METHODS=("exacta_market","trifecta_market_marginal","exacta_market_15m","trifecta_market_marginal_15m")
PAIRS={"-".join(x) for x in itertools.permutations("123456",2)}
JST=ZoneInfo("Asia/Tokyo")
def stamp(x):return datetime.datetime.fromisoformat(x)
def settle(combo,raw):
    if raw.get("status")=="cancelled":return (100,0,1)
    if raw.get("status")!="confirmed":return None
    refunds=set();winners={}
    for table in raw.get("tables",[]):
        if not table:continue
        if [unicodedata.normalize("NFKC",str(x)).strip() for x in table[0]]==["返還"]:
            refunds.update(re.findall("[1-6]"," ".join(str(c) for row in table[1:] for c in row)));continue
        market=""
        for row in table:
            cells=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not cells:continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",cells[0]):market=cells.pop(0)
            elif not cells[0]:cells.pop(0)
            if market!="2連単" or len(cells)<2:continue
            nums=re.findall("[1-6]",cells[0]);amount=re.sub("[^0-9]","",cells[1])
            if len(nums)==len(set(nums))==2 and amount and int(amount)>0:winners["-".join(nums)]=int(amount)
    if set(combo.split("-"))&refunds:return (100,0,1)
    if not winners:return None
    return (winners[combo],1,0) if combo in winners else (0,0,0)

def empty():
    return {f"{m}_top{n}":dict(settled=0,stake=0,revenue=0,hits=0,refunds=0,hit_races=[]) for m in METHODS for n in (1,3,5)}

def accumulate(a,key,n,outcomes):
    hit=int(any(x[1] for x in outcomes))
    a["settled"]+=1
    a["stake"]+=100*n
    a["revenue"]+=sum(x[0] for x in outcomes)
    a["hits"]+=hit
    a["refunds"]+=sum(x[2] for x in outcomes)
    if hit:a["hit_races"].append(key)

def finish(metrics):
    for a in metrics.values():
        a["hit_races"].sort()
        a.update(hit_rate=100*a["hits"]/a["settled"] if a["settled"] else None,
                 roi=100*a["revenue"]/a["stake"] if a["stake"] else None,
                 profit=a["revenue"]-a["stake"] if a["stake"] else None)
    return metrics

def score_data(day,schedule,predictions,load_result,now=None,production=None):
    load_result=lru_cache(maxsize=None)(load_result)
    now=now or datetime.datetime.now(JST)
    totals=empty()
    by_venue={k[:2]:empty() for k in sorted(schedule) if re.fullmatch(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])",k)}
    seen=set()
    for p in predictions:
        try:
            key=p["key"]
            if key[:2] not in by_venue:continue
            cut=stamp(f"{day}T{schedule[key]['deadline_jst']}:00+09:00")
            raw=load_result(key)
            # Cancellation is not an evaluated race. Partial verified refunds remain in payouts.
            if raw.get("status")!="confirmed":continue
            if p["policy"]!=POLICY or p.get("date")!=day or stamp(p["cutoff"])!=cut or p["retrospective"] is not False or p["virtual_only"] is not True:continue
            if not 0<(cut-stamp(p["calculated_at"])).total_seconds()<=660 or not cut<=stamp(raw["fetched_at"])<=now:continue
            if raw.get("venue") is not None and int(raw["venue"])!=int(key[:2]):continue
            if raw.get("race") is not None and int(raw["race"])!=int(key[3:]):continue
        except (KeyError,TypeError,ValueError,AttributeError):continue
        for m,data in p.get("methods",{}).items():
            if m not in METHODS:continue
            try:
                at=stamp(data.get("calculated_at",p["calculated_at"]))
                slot=data.get("source_slot",15 if m.endswith("_15m") else 10)
                if slot==8:
                    if m.endswith("_15m") or not 0<(cut-at).total_seconds()<=480:continue
                elif slot in (10,15):
                    if not 540<=(cut-at).total_seconds()<=660:continue
                else:continue
                ranked=data["ranked"]
            except (KeyError,TypeError,ValueError):continue
            for n in (1,3,5):
                ident=(key,m,n)
                if ident in seen:continue
                try:picks=[q["combination"] for q in ranked[:n]]
                except (KeyError,TypeError):continue
                if len(picks)!=n or len(set(picks))!=n or not set(picks)<=PAIRS:continue
                outcomes=[settle(k,raw) for k in picks]
                if any(x is None for x in outcomes):continue
                seen.add(ident)
                metric=f"{m}_top{n}"
                accumulate(totals[metric],key,n,outcomes)
                accumulate(by_venue[key[:2]][metric],key,n,outcomes)
    if production and production.get("date")==day and production.get("policy")==exclusion.POLICY:
        score_production(day,schedule,production["races"],load_result,now,totals,by_venue)
    return dict(date=day,policy=POLICY,virtual_only=True,stake_per_point=100,
                metrics=finish(totals),by_venue={v:finish(m) for v,m in by_venue.items()},
                scope="same_day_saved_forecast_confirmed_results",cancelled_excluded=True)

def score_production(day,schedule,rows,load_result,now,totals,by_venue):
    name=exclusion.METHOD+"_top5"
    for bucket in [totals,*by_venue.values()]:
        bucket[name]=dict(policy=exclusion.POLICY,settled=0,hits=0,stake=0,revenue=0,refunds=0,
                          hit_races=[],confirmed=0,saved=0,cancelled=0)
    index={}
    for p in rows:
        key=p.get("key")
        if key in schedule:
            index.setdefault(key,[]).append(p)
    for key,r in schedule.items():
        if not exclusion.KEY.fullmatch(key):continue
        try:
            cut=stamp(f"{day}T{r['deadline_jst']}:00+09:00")
            groups=(totals[name],by_venue[key[:2]][name])
            valid=[p for p in index.get(key,[]) if exclusion.valid(p,key,cut,now)]
            if valid:
                for a in groups:a["saved"]+=1
            if now<cut:continue
            raw=load_result(key) or {}
            if (not cut<=stamp(raw["fetched_at"])<=now or
                int(raw["venue"])!=int(key[:2]) or int(raw["race"])!=int(key[3:])):continue
            if raw.get("status")=="cancelled":
                for a in groups:a["cancelled"]+=1
                continue
            if raw.get("status")!="confirmed":continue
            for a in groups:a["confirmed"]+=1
            if not valid:continue
            first=min(valid,key=lambda p:stamp(p["calculated_at"]))
            outcomes=[settle(p["combination"],raw) for p in first["ranked"]]
            if all(x is not None for x in outcomes):
                for a in groups:accumulate(a,key,5,outcomes)
        except (KeyError,TypeError,ValueError,AttributeError):continue
    for bucket in [totals,*by_venue.values()]:
        a=bucket[name]
        a["unassessed"]=a["confirmed"]-a["settled"]
        a["all_confirmed_hit_pct"]=100*a["hits"]/a["confirmed"] if a["settled"] and a["confirmed"] else None


def git_read(ref,path,default):
    p=subprocess.run(["git","show",f"{ref}:{path}"],capture_output=True)
    if p.returncode:return default
    return json.loads(p.stdout)

def publish(ref,out):
    day=datetime.datetime.now(JST).date().isoformat()
    prefix=f"live/{day}"
    schedule=git_read(ref,f"{prefix}/schedule.json",None)
    predictions=git_read(ref,f"{prefix}/exacta_latest.json",None)
    if not schedule or not predictions:
        print("Exacta source not available; existing report retained")
        return
    data=score_data(day,schedule.get("races",{}),predictions.get("races",[]),
                   lambda key:git_read(ref,f"{prefix}/results/{key}.json",{}),
                   production=predictions.get("production_exclusion5"))
    path=out/day/"exacta_venue_daily_v1.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    if not path.is_file() or path.read_text()!=payload:
        tmp=path.with_suffix(".tmp")
        tmp.write_text(payload);tmp.replace(path)
    print("Exacta venue settlement:",day,len(data["by_venue"]),"venues")

def selftest():
    day="2026-12-14"
    cut=stamp(day+"T12:00:00+09:00")
    at=(cut-datetime.timedelta(minutes=10)).isoformat()
    keys=["01-01","02-01","03-01","04-01"]
    schedule={k:{"deadline_jst":"12:00"} for k in keys}
    ranked=[{"combination":x} for x in ("1-2","1-3","1-4","1-5","1-6")]
    methods={m:{"calculated_at":at,"ranked":ranked} for m in METHODS}
    predictions=[dict(key=k,date=day,cutoff=cut.isoformat(),calculated_at=at,policy=POLICY,retrospective=False,virtual_only=True,methods=methods) for k in keys]
    def result(key):
        if key=="03-01":return {}
        if key=="04-01":return dict(status="cancelled",fetched_at=cut.isoformat())
        win="1 - 2" if key=="01-01" else "2 - 1"
        return dict(status="confirmed",fetched_at=cut.isoformat(),tables=[[["勝式","組番","払戻金"],["2連単",win,"800"]]])
    report=score_data(day,schedule,predictions+[predictions[0]],result,cut)
    for m in METHODS:
        k=m+"_top5"
        all_=report["metrics"][k]
        a,b,c,d=(report["by_venue"][v][k] for v in ("01","02","03","04"))
        assert (all_["settled"],all_["hits"],all_["roi"])==(2,1,80)
        assert (a["settled"],a["hits"],a["roi"],a["hit_races"])==(1,1,160,["01-01"])
        assert (b["settled"],b["hits"],b["roi"])==(1,0,0)
        assert c["hit_rate"] is None and d["roi"] is None
        for field in ("settled","stake","revenue","hits","refunds"):
            assert all_[field]==sum(v[k][field] for v in report["by_venue"].values())
    print("Exacta venue score: PASS (four methods, distinct venues, no duplicates, empty and cancelled cohorts)")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--ref")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.self_test:selftest()
    else:publish(a.ref,a.out)
