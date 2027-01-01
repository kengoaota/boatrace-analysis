"""Publish independently timed 8-ticket forecasts. Never create closed race forecasts."""
import os,json,time,sys,subprocess
from pathlib import Path
from datetime import date,datetime,timedelta
from hashlib import sha256
from x20_wall8_engine import Engine,RULE,dawn
from x20_scene_source import LIVE,read,outcome,encode,ts
from x20_turn_input import capture
from x20_replay_cash import settle,refund_lanes
from x20_five_starters import five_market,ROUTE
from x20_wall_model import racers
from x20_attack_one import rank_attack, VERSION as ATTACK
from x20_attack_stream import observe
from x20_card_restore import restore
from x20_net_quotes import latest
from x20_cover_head import heads,VERSION as HEAD
from x20_cross_runner import runner,complete,VERSION as RUNNER
from x20_prior_scenario import scenario,judge,VERSION as SCENARIO

START="2026-12-31"
PUBLISH=Path("published")
STATE=PUBLISH/"wall8-state"
BASE=STATE/"seed.json.gz"
CURRENT=STATE/"current.json.gz"
SEED_HASH="be382ee2b65ad668fdd7640109febbb8516f488ef516fb190bfaf79e971790ff"
def stamp_table(lines):
    stamps={}
    for row in lines:
        if row.startswith("@"):
            stamp=int(row[1:])
        elif row.startswith("live/"):
            stamps.setdefault(row,stamp)
    return stamps

def cut_for(d,r):
    return datetime.fromisoformat(d+"T"+r["deadline_jst"]+":00+09:00")

def calendar(d):
    return read(LIVE/"live"/d/"schedule.json").get("races") or {}

def lock(d,k,cut,sched,stamps,now,model,signature):
    when=cut.timestamp()
    remaining=when-now
    if remaining>480 or remaining<=120:
        return
    rel=f"live/{d}/timed/{k}/{cut:%H%M}-15.json"
    saved=stamps.get(rel)
    if saved and saved<=now:
        five=five_market(read(LIVE/rel),k,cut,saved,now)
        if five:
            at=int(time.time())
            if when-five["m"]*60<=now and when-five["m"]*60<=at<when-120:
                return dict(five,rule=RULE,cut=when,at=at,live=True,model=signature)
            return
    x=capture(d,k,cut,sched,stamps)
    # Only the no-input state can fall back to a verified T-5 race card.
    # Preserve an existing capture, including its odds, observation time and ticket hash.
    fallback=x.get("missing")=="no_verified_input"
    if fallback:
        if remaining>300:return
        x=restore(x,d,k,cut,sched.get(k,{}),stamps,LIVE)
        if (x.get("missing") or not x.get("cardSource") or x.get("m")!=5
                or x.get("at")!=when-300 or x.get("book") or x.get("ex")
                or set(x.get("entry") or {})!=set("123456")):return
    if x.get("missing") or x.get("at",now+1)>now:return
    view=x if fallback else restore(x,d,k,cut,sched.get(k,{}),stamps,LIVE)
    if remaining>300 and (not view.get("entry") or not view.get("ex")):
        return
    decision,_,forecast,dist=observe(model,d,k,x)
    if fallback:
        decision["cardSource"]=dict(x["cardSource"],scope="card-only",version=1,
                                    recorded=x["provenance"]["entry"])
    elif view is not x:
        revised,_,forecast,dist=observe(model,d,k,view)
        assert revised["line"]==decision["line"] and revised["card"]
        for name in ("card","insideProb","best","sweep","focal","lead","adj","field","hot"):
            decision[name]=revised[name]
        decision["cardSource"]=dict(view["cardSource"],scope="reading",version=1,
                                    recorded=view["provenance"]["entry"])
        decision["readingHash"]=revised["hash"]
    attack,_=rank_attack(forecast,dist,model.past,k[:2])
    decision["attack"]=attack
    decision["headForecast"]=heads(forecast,"blend")
    decision["scenario"]=scenario(forecast,attack)
    decision["mainRunner"]=runner(decision["scenario"],attack,dist)
    # Display only. No extra requests, re-ranking, or changes to the frozen T-15 values.
    if not fallback:
        ref=latest(LIVE,read,stamps,d,k,cut,x["m"])
        if ref:
            decision["priceCheck"]=dict(ref,version="net-8-v1",
                                        odds={t:ref["odds"][t] for t in decision["p"]})
    assert decision["rule"]==RULE and decision["m"]==x["m"]
    assert len(decision["p"])==len(set(decision["p"]))==8
    at=int(time.time())
    if not x["at"]<=at<when-120:
        return
    return dict(decision,cut=when,at=at,live=True,model=signature)

def card_only(z):
    return (z.get("cardSource") or {}).get("scope")=="card-only"

def valid_card_only(z):
    r=z["cardSource"].get("recorded")
    return (z.get("card") is True and z.get("m")==5 and z.get("ex") is False
            and z.get("book") is False and not z.get("route") and not z.get("odds")
            and isinstance(r,list) and len(r)==2 and all(type(x) in (int,float) for x in r)
            and 0<r[1]<=r[0]<=z["cut"]-300)

def valid(z):
    return (z.get("live") is True and z.get("rule")==RULE and z.get("m") in (8,5)
            and z["cut"]-z["m"]*60<=z["at"]<z["cut"]-120
            and (not card_only(z) or valid_card_only(z))
            and len(z["p"])==len(set(z["p"]))==8
            and all(len(k)==3 and len(set(k))==3 and set(k)<=set("123456") for k in z["p"])
            and ("route" not in z or (z["route"]==ROUTE and z.get("excluded") in list("123456")
                 and 0<z.get("observed",0)<=z["cut"]-z["m"]*60
                 and all(z["excluded"] not in t for t in z["p"]))))

def grade(z,d,k,cut,stamps,now):
    if "result" in z or not valid(z) or z["cut"]!=cut.timestamp() or z["cut"]>=now:
        return
    y=outcome(d,k,cut,stamps)
    if not y.get("w") or not y.get("known") or y["known"]>now:
        return
    _,_,cost,gross,prize,refund=settle(dict(y,day=d,v=k[:2]),z["p"])
    assert cost==800 and gross==prize+refund
    z.update(win=y["w"],style=y["style"],result=[int(prize>0),cost,gross],
             refund=refund,settled=y["known"],gradedAt=now)
    a=z.get("attack")
    if a and a.get("version")==ATTACK and racers(y) and y.get("style"):
        z["attackMatch"]=a["boat"]==y["w"][0] and a["move"]==y["style"]
        h=z.get("headForecast")
        if h and h.get("version")==HEAD:
            z["headRank"]=1+h["order"].index(y["w"][0])
        plan=z.get("scenario")
        if plan and plan.get("version")==SCENARIO:
            z["scenarioMatch"],z["attackRank"]=judge(plan,y["w"],y["style"])
            assert (z["attackRank"]==1)==z["attackMatch"]
            second=z.get("mainRunner")
            if second and second.get("version")==RUNNER:
                z["runnerMatch"]=complete(plan,second,y["w"],y["style"])

def metrics(items,cancelled=(),unsaved=()):
    rows=[(k,z) for k,z in items if k not in cancelled and valid(z)]
    scored=[(k,z["result"]) for k,z in rows if "result" in z]
    hits=[k for k,r in scored if r[0]]
    attacks=[(k,z) for k,z in rows if "result" in z and z.get("attack",{}).get("version")==ATTACK
             and isinstance(z.get("attackMatch"),bool)]
    matches=[k for k,z in attacks if z["attackMatch"]]
    plans=[(k,z) for k,z in attacks if z.get("scenario",{}).get("version")==SCENARIO
           and isinstance(z.get("scenarioMatch"),bool) and type(z.get("attackRank")) is int
           and 0<=z["attackRank"]<=3 and (z["attackRank"]==1)==z["attackMatch"]
           and judge(z["scenario"],z["win"],z["style"])==(z["scenarioMatch"],z["attackRank"])]
    runners=[(k,z) for k,z in plans if z.get("mainRunner",{}).get("version")==RUNNER
             and z["mainRunner"].get("boat") in list("123456") and z["mainRunner"]["boat"]!=z["scenario"]["boat"]
             and isinstance(z.get("runnerMatch"),bool)
             and complete(z["scenario"],z["mainRunner"],z["win"],z["style"])==z["runnerMatch"]]
    full=[k for k,z in runners if z["runnerMatch"]]
    primary=[k for k,z in plans if z["scenarioMatch"]]
    ranked=[k for k,z in plans if z["attackRank"]]
    projected=[(k,z) for k,z in attacks if z.get("headForecast",{}).get("version")==HEAD
               and type(z.get("headRank")) is int and sorted(z["headForecast"]["order"])==list("123456")
               and z["headRank"]==1+z["headForecast"]["order"].index(z["win"][0])]
    singles=[k for k,z in projected if z["headRank"]==1]
    doubles=[k for k,z in projected if z["headRank"]<=2]
    outside=[k for k,z in projected if z["win"][0]==z["headForecast"]["outside"]]
    extra=[z for k,z in rows if card_only(z)]
    paid=[z["result"] for z in extra if z.get("result")]
    regular=[z for k,z in rows if not z.get("route")]
    return dict(saved=len(rows),graded=len(scored),pending=len(rows)-len(scored),hits=len(hits),
                regular=len(regular),cardMissing=sum(not z.get("card") for z in regular),
                cardRecovered=sum(bool(z.get("cardSource")) for z in regular),
                stEstimated=sum(bool(z.get("cardSource",{}).get("st")) for z in regular),
                fallbackSaved=len(extra),fallbackGraded=len(paid),fallbackHits=sum(x[0] for x in paid),
                fallbackPaid=sum(x[2] for x in paid),headGraded=len(projected),
                headHits=len(singles),headHitR=singles,headTop2Hits=len(doubles),
                outsideHits=len(outside),outsideHitR=outside,
                runnerGraded=len(runners),runnerHits=len(full),runnerHitR=full,
                scenarioGraded=len(plans),scenarioHits=len(primary),scenarioHitR=primary,
                rankedHits=len(ranked),rankedHitR=ranked,
                attackGraded=len(attacks),attackHits=len(matches),attackHitR=matches,
                cancelled=len(cancelled),unsaved=len(unsaved),
                hitR=hits,stake=800*len(scored),paid=sum(r[2] for k,r in scored))

def sync(d,schedule,stamps,model=None,signature=None):
    path=PUBLISH/d/"wall8.json"
    data=json.loads(path.read_bytes()) if path.exists() else dict(day=d,rule=RULE,races={},
            launched=int(time.time()),unit=100)
    assert data["day"]==d and data["rule"]==RULE
    races=data["races"]
    now=time.time()
    # Keep frozen tickets intact. A cancelled event is neither pending nor a miss.
    cancelled=set(data.get("cancelled",[]))
    returns={}
    collected={}
    for k,r in schedule.items():
        doc=read(LIVE/"live"/d/"results"/(k+".json"))
        status=doc.get("status")
        # Results are display metadata only. Never feed them to the forecast.
        if status=="confirmed" and r.get("deadline_jst"):
            fetched=ts(doc.get("fetched_at"))
            if fetched and fetched.tzinfo and cut_for(d,r)<fetched and fetched.timestamp()<=now:
                collected[k]=fetched.timestamp()
                try:
                    lanes=refund_lanes(doc)
                except ValueError:
                    lanes=""
                if lanes:
                    returns[k]=lanes
        if status=="confirmed" or "result" in races.get(k,{}):
            cancelled.discard(k)
        elif r.get("cancelled") or status=="cancelled":
            cancelled.add(k)
    if model is not None:
        assert model.day==d and signature
        assert data.get("model",signature)==signature
        data["model"]=signature
        for k,r in sorted(schedule.items()):
            if k in races or k in cancelled or r.get("result_posted") or not r.get("deadline_jst"):
                continue
            cut=cut_for(d,r)
            a=lock(d,k,cut,schedule,stamps,now,model,signature)
            if a:
                races[k]=a
                print("WALL8 saved",d,k,a["m"],a["at"],"remaining",int(a["cut"]-a["at"]),flush=True)
    for k,z in sorted(races.items()):
        if k not in cancelled and k in schedule and schedule[k].get("deadline_jst"):
            previously_settled="result" in z
            grade(z,d,k,cut_for(d,schedule[k]),stamps,now)
            if not previously_settled and "result" in z and k in collected:
                z["resultFetchedAt"]=collected[k]
    unsaved={k for k,r in schedule.items() if k not in races and k not in cancelled
             and r.get("deadline_jst") and data["launched"]<cut_for(d,r).timestamp()-120<=now}
    def summary(v):
        return metrics(((k,z) for k,z in races.items() if k.startswith(v)),
                       {k for k in cancelled if k.startswith(v)},
                       {k for k in unsaved if k.startswith(v)})
    venues=sorted({k[:2] for k in set(schedule)|set(races)|cancelled})
    data.update(cancelled=sorted(cancelled),unsaved=sorted(unsaved),refundLanes=returns,total=summary(""),
                venues={v:summary(v) for v in venues})
    raw=encode(data)
    if not path.exists() or raw!=path.read_bytes():
        path.parent.mkdir(exist_ok=True,parents=True)
        temporary=path.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
        print("WALL8 total",d,data["total"],flush=True)

def prepare(d):
    if not BASE.exists():
        blob=Path("wall-seed/2026-12-31.json.gz").read_bytes()
        assert sha256(blob).hexdigest()==SEED_HASH
        STATE.mkdir(exist_ok=True,parents=True)
        BASE.write_bytes(blob)
    assert sha256(BASE.read_bytes()).hexdigest()==SEED_HASH
    model=Engine.read(CURRENT if CURRENT.exists() else BASE)
    assert START<=model.day<=d
    if model.day<d:
        # Extend once per JST day; the first pre-race observation is as-of the same fixed windows.
        def git(*args):
            return subprocess.check_output(["git","-C",str(LIVE),*args],text=True)
        begin=date.fromisoformat(model.day)
        end=date.fromisoformat(d)
        days=[(begin+timedelta(days=i)).isoformat() for i in range((end-begin).days)]
        git("fetch","-q","--no-tags","--filter=blob:none",
            "--shallow-since="+(begin-timedelta(days=2)).isoformat()+"T00:00:00+09:00","origin","boatrace-live")
        git("reset","--hard","-q","FETCH_HEAD")
        for day in days:
            midnight=dawn((date.fromisoformat(day)+timedelta(days=1)).isoformat())
            git("sparse-checkout","add",*["/live/"+day+"/"+k for k in ("schedule.json","morning_entries/",
                 "recovery_entries/","exhibition_live/","timed/*/*-15.json","results/")])
            stamps=stamp_table(git("log","--first-parent","--format=@%ct","--name-only","--no-renames","--","live/"+day+"/").splitlines())
            schedule=calendar(day)
            assert schedule,day
            ready=[]
            for k,r in sorted(schedule.items()):
                if not r.get("deadline_jst"):
                    continue
                cut=cut_for(day,r)
                y=outcome(day,k,cut,stamps)
                if not racers(y) or not y.get("known") or y["known"]>=midnight:
                    continue
                x=capture(day,k,cut,schedule,stamps)
                frames=None if x.get("missing") else model.predict(day,k,x,train=True)
                ready.append((k,y,frames))
            model.day=(date.fromisoformat(day)+timedelta(days=1)).isoformat()
            for k,y,frames in ready:
                model.fit(day,k,y,frames)
            model.finish()
            print("WALL8 updated",day,len(ready),flush=True)
            if (PUBLISH/day/"wall8.json").exists():
                sync(day,schedule,stamps)
        model.save(CURRENT)
    print("WALL8 ready",model.day,len(model.rows),flush=True)

def publish(d):
    path=CURRENT if CURRENT.exists() else BASE
    model=Engine.read(path)
    assert model.day==d
    schedule=calendar(d)
    if not schedule:
        return
    stamps=stamp_table(Path("settlements.txt").read_text().splitlines())
    sync(d,schedule,stamps,model,sha256(path.read_bytes()).hexdigest())

if __name__=="__main__":
    command,d=sys.argv[1:]
    assert d==datetime.now().date().isoformat() and d>=START
    {"prepare":prepare,"publish":publish}[command](d)
