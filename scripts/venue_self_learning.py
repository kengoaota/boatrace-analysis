"""Research-only venue-specific walk-forward learner. Never writes live forecasts."""
import argparse
from collections import defaultdict, Counter
from datetime import date, datetime, timedelta, timezone
from itertools import combinations, permutations
from pathlib import Path
import json, math, re, unicodedata

FAMILIES=("previous","current","new","quant_fixed","quant_weekly")
KEYS=["-".join(x) for x in combinations("123456",3)]
ORDERS={k:["-".join(x) for x in permutations(k.split("-"))] for k in KEYS}
MARKETS=("3f","3t")
JST=timezone(timedelta(hours=9))
VARIANTS=("original","probability","balanced","market_blend","calibrated_gate","venue_order","venue_order_gate")
def read(p):
    if not p.exists(): return {}
    return json.loads(p.read_text(encoding="utf-8"))
def ts(s): return datetime.fromisoformat(s)
def finite(x): return type(x) in (int,float) and math.isfinite(x)
def normalize(xs):
    if len(xs)!=20 or not all(finite(x) and x>=0 for x in xs) or sum(xs)<=0: return None
    return [x/sum(xs) for x in xs]
def settle(raw,combo,market):
    if raw.get("status")=="cancelled":return (100,0,1)
    if raw.get("status")!="confirmed":return None
    winners={}; refunded=set()
    for table in raw.get("tables",[]):
        current=""
        for row in table:
            cells=[unicodedata.normalize("NFKC",str(x)).strip() for x in row]
            if not cells:continue
            if cells[0]=="返還":current="refund";continue
            if current=="refund":
                refunded.update(re.findall("[1-6]", " ".join(cells)));continue
            if re.fullmatch(r"[2-3]連[単複]|拡連複|単勝|複勝",cells[0]):
                current=cells[0];cells=cells[1:]
            elif not cells[0]:cells=cells[1:]
            if current!=("3連複" if market=="3f" else "3連単") or len(cells)<2:continue
            n=re.findall("[1-6]",cells[0]);p=re.sub("[^0-9]","",cells[1])
            if len(n)==len(set(n))==3 and p and int(p)>0:
                winners["-".join(sorted(n) if market=="3f" else n)]=int(p)
    if set(combo.split("-"))&refunded:return (100,0,1)
    if not winners:return None
    return (winners.get(combo,0),int(combo in winners),0)
def page(rec,name,expected,cut,at):
    p=rec.get("pages",{}).get(name,{})
    try:
        if rec.get("slot")!=8 or ts(rec["deadline"])!=cut: return None
        if not cut-timedelta(minutes=8)<=ts(p["fetched_at"])<=at<cut:return None
        if not ts(p["publisher_at"])<=ts(p["fetched_at"]):return None
        o=p["odds"]
        if p.get("status")!="saved" or set(o)!=set(expected) or not all(finite(v) and v>0 for v in o.values()):return None
        return o
    except (KeyError,ValueError,TypeError):return None
def prediction_record(d,key,v,f,m,src,combo,prob,result,cut,at,partial,selected):
    """Research replay ledger: record original saved output even if policy not selected."""
    return dict(date=str(d),key=key,venue=v,family=f,market=m,
        model=src.get("model") or src.get("model_id"),
        combination=combo,probability=prob,
        provenance="saved_five_family_reference",
        recorded_at=at.isoformat(),cutoff=cut.isoformat(),
        provisional=partial,selected_original=selected,
        settlement="unavailable" if result is None else "settled",
        stake=None if result is None else 100,
        paid=None if result is None else result[0],
        hit=None if result is None else result[1],
        refund=None if result is None else result[2])
def stats(rows):
    n=len(rows);pay=sum(r[2] for r in rows)
    return {"n":n,"hits":sum(r[3] for r in rows),"refunds":sum(r[4] for r in rows),"stake":100*n,
            "return":pay,"roi":pay/n if n else None}
def eligible(s,n):return s["n"]>=n and s["roi"] is not None and s["roi"]>=100
class Learner:
    def __init__(self):
        self.hist=defaultdict(list);self.active={};self.audit=[]
        self.cal=defaultdict(list);self.orders=defaultdict(list);self.live=[]
    def window(self,key,d,lo,hi=0):
        return [r for r in self.hist[key] if d-timedelta(days=lo)<=r[0]<d-timedelta(days=hi)]
    def calibration(self,v,f,m,d,p):
        # Prior-day empirical calibration with shrinkage to original probability.
        b=min(9,int(p*10)); a=[x for x in self.cal[v,f,m,b] if d-timedelta(days=90)<=x[0]<d]
        return (sum(x[1] for x in a)+30*p)/(len(a)+30)
    def order_prior(self,v,combo,d):
        a=[x[1] for x in self.orders[v] if d-timedelta(days=90)<=x[0]<d and "-".join(sorted(x[1].split("-")))==combo]
        return Counter(a),len(a)
    def choices(self,v,f,m,src,dist,o3f,o3t,d):
        trio=src["trio_combination"];p=src["trio_probability"];order=src["combination"]
        odds=o3f if m=="3f" else o3t
        original=trio if m=="3f" else order
        p0=p if m=="3f" else src["probability"]
        out={"original":(original,p0)}
        if odds is None:return out
        # Only families with a saved full probability vector may change the trio.
        trios={"original":(trio,p)}
        if dist is not None and o3f:
            q=normalize([1/o3f[k] for k in KEYS])
            ev=[x*o3f[k] for k,x in zip(KEYS,dist)]
            scores={"probability":dist,"balanced":[.75*x/max(dist)+.25*y/max(ev) for x,y in zip(dist,ev)],
                    "market_blend":[.75*x+.25*y for x,y in zip(dist,q)]}
            for name,a in scores.items():
                i=max(range(20),key=a.__getitem__);trios[name]=(KEYS[i],dist[i])
        def ordered(t,pp,learn):
            options=ORDERS[t];inv=[1/o3t[k] for k in options];market=[x/sum(inv) for x in inv]
            if learn:
                counts,n=self.order_prior(v,t,d)
                # Prior venue order distribution, shrunk strongly to live market.
                shares=[(counts[k]+30*q)/(n+30) for k,q in zip(options,market)]
            else:shares=market
            i=max(range(6),key=shares.__getitem__)
            return options[i],pp*shares[i]
        for name,(t,pp) in trios.items():
            if name=="original":continue
            out[name]=(t,pp) if m=="3f" else ordered(t,pp,False)
        if m=="3t":out["venue_order"]=ordered(trio,p,True)
        for label,base in [("calibrated_gate","original"),("venue_order_gate","venue_order")]:
            if base not in out:continue
            c,prob=out[base];cal=self.calibration(v,f,m,d,prob)
            if cal*odds[c]>=1.0:out[label]=(c,cal)
        return out
    def review(self,d):
        plans={}
        for v in range(1,25):
            for f in FAMILIES:
                for m in MARKETS:
                    key=(v,f,m);old=self.active.get(key)
                    # Disjoint inner fit and validation windows; outer replay is later.
                    train={n:stats(self.window((*key,n),d,56,14)) for n in VARIANTS}
                    val={n:stats(self.window((*key,n),d,14)) for n in VARIANTS}
                    # Pick one challenger on training only. Never search the validation set.
                    pool=[n for n in VARIANTS if eligible(train[n],30)]
                    challenger=max(pool,key=lambda n:(train[n]["roi"],train[n]["n"],n)) if pool else None
                    current=val.get(old,{})
                    deteriorated=bool(old and current.get("n",0)>=15 and current["roi"]<=95)
                    validated=challenger is not None and eligible(val[challenger],15)
                    if old and not deteriorated and current.get("n",0)>=15 and current["roi"]>95:pick=old;reason="retain_above_95"
                    elif validated:pick=challenger;reason="validated_switch" if old and old!=pick else "validated_adoption"
                    else:pick=None;reason="hold_insufficient_or_below_target"
                    if pick:self.active[key]=pick;plans[key]=pick
                    else:self.active.pop(key,None)
                    self.audit.append(dict(date=str(d),venue=v,family=f,market=m,old=old,selected=pick,
                        trigger_95=deteriorated,challenger=challenger,reason=reason,training=train,validation=val))
        return plans
def dist_for(f,c,src,cut,at):
    if f not in ("previous","current") or not c.get("exact8"):return None
    try:
        if ts(c["cutoff"])!=cut or not ts(c["calculated_at"])<=at<cut:return None
        x=c["methods"][f];q=c["expert_probabilities"]
        if x["combination"]!=src["trio_combination"] or x.get("fallback"):return None
        if f=="current":return normalize(q[x["expert"]])
        w=x["weights"]
        if len(w)!=4 or not all(finite(z) and z>=0 for z in w) or sum(w)<=0:return None
        return normalize([sum(w[j]*q[k][i] for j,k in enumerate("ABCD")) for i in range(20)])
    except (KeyError,IndexError,TypeError,ValueError):return None

def historical_reference(root,today):
    """Older exact-8 saved trio records and reconstructed orders.
    Keep original model IDs and replay provenance separate from five-family training.
    """
    ledger=[];counts=Counter();seen=set()
    for day in sorted(root.glob("????-??-??")):
        d=date.fromisoformat(day.name)
        if d>=today:continue
        sched=read(day/"schedule.json").get("races",{})
        for key,info in sorted(sched.items()):
            hm=info.get("deadline_jst")
            if not hm:continue
            rev=hm.replace(":","");cut=ts(f"{day.name}T{hm}:00+09:00")
            # No duplicate records with the newer saved five-family file.
            if (day/"trifecta_reference"/key/(rev+".json")).exists():continue
            c=read(day/"comparison_weather_free"/key/(rev+".json"))
            raw=read(day/"results"/(key+".json"))
            try:
                at=ts(c["calculated_at"])
                if not c.get("exact8") or ts(c["cutoff"])!=cut or not cut-timedelta(minutes=8)<=at<cut<=ts(raw["fetched_at"]):continue
            except (KeyError,ValueError,TypeError):continue
            rec=read(day/"timed"/key/(rev+"-08.json"))
            o3f=page(rec,"odds3f",KEYS,cut,at)
            o3t=page(rec,"odds3t",[k for a in ORDERS.values() for k in a],cut,at)
            for f,m in c.get("methods",{}).items():
                trio=m.get("combination");p=m.get("probability");model=m.get("model")
                if f not in FAMILIES or trio not in ORDERS or not model or m.get("fallback") or not finite(p) or not 0<p<=1:continue
                if o3f is None:continue
                for market,combo in [("3f",trio),("3t",min(ORDERS[trio],key=o3t.__getitem__) if o3t else None)]:
                    if not combo:continue
                    result=settle(raw,combo,market)
                    if result is None:continue
                    identity=(day.name,key,model,market)
                    if identity in seen:raise ValueError("duplicate historical replay")
                    seen.add(identity);counts[market]+=1
                    ledger.append(dict(date=day.name,key=key,venue=int(key.split("-")[0]),family=f,model=model,market=market,combo=combo,
                        provenance="saved_trio" if market=="3f" else "retrospective_market_order",stake=100,paid=result[0],hit=result[1],refund=result[2]))
    return {"coverage":dict(counts),"rows":ledger,"note":"Older model identities retained; not mixed into newer five-family training or prospective scores."}

def load(root):
    L=Learner();coverage=Counter();base=defaultdict(list);selected=defaultdict(list);provisional=defaultdict(list);today_coverage=Counter();days=[]
    today=datetime.now(JST).date()
    original_predictions=[]; prediction_ids=set()
    paths=sorted(root.glob("????-??-??"))
    for day in paths:
        d=date.fromisoformat(day.name)
        if d>today:continue
        partial=d==today
        plans=L.review(d);pending=[];cal=[];order=[];seen=set()
        sched=read(day/"schedule.json").get("races",{})
        for key,info in sorted(sched.items()):
            hm=info.get("deadline_jst")
            if not hm:continue
            rev=hm.replace(":","");v=int(key.split("-")[0])
            if key in seen:raise ValueError("duplicate race")
            seen.add(key)
            cut=ts(f"{day.name}T{hm}:00+09:00")
            raw=read(day/"results"/(key+".json"))
            try:
                if ts(raw["fetched_at"])<cut or ts(raw["fetched_at"]).astimezone(JST).date()>d:continue
            except (KeyError,ValueError,TypeError):continue
            # Learn order priors only after the entire day, from verified ordinary results.
            for table in raw.get("tables",[]):
                for row in table:
                    if row and row[0]=="3連単" and len(row)>=3:
                        n=re.findall("[1-6]",row[1])
                        if len(n)==len(set(n))==3 and raw.get("status")=="confirmed":order.append((v,"-".join(n)))
            saved=read(day/"trifecta_reference"/key/(rev+".json"))
            if saved.get("policy")!="five-way-trifecta-market-order-v1" or saved.get("slot")!=8:continue
            try:
                if ts(saved["cutoff"])!=cut or not cut-timedelta(minutes=8)<=ts(saved["calculated_at"])<cut:continue
            except (KeyError,ValueError,TypeError):continue
            rec=read(day/"timed"/key/(rev+"-08.json"))
            comp=read(day/"comparison_weather_free"/key/(rev+".json"))
            for f in FAMILIES:
                src=saved.get("methods",{}).get(f,{})
                try:
                    at=ts(src["recorded_at"])
                    trio=src["trio_combination"];pp=src["trio_probability"];p=src["probability"]
                    if not cut-timedelta(minutes=8)<=at<cut or trio not in ORDERS or src["combination"] not in ORDERS[trio] or not all(finite(z) and 0<z<=1 for z in (pp,p)):continue
                except (KeyError,ValueError,TypeError):continue
                o3f=page(rec,"odds3f",KEYS,cut,at)
                o3t=page(rec,"odds3t",[k for a in ORDERS.values() for k in a],cut,at)
                dist=dist_for(f,comp,src,cut,at)
                (today_coverage if partial else coverage)[f]+=1
                for m in MARKETS:
                    opts=L.choices(v,f,m,src,dist,o3f,o3t,d)
                    for n,(combo,prob) in opts.items():
                        result=settle(raw,combo,m)
                        if n=="original":
                            identity=(str(d),key,f,m)
                            if identity in prediction_ids:raise ValueError("duplicate original prediction")
                            prediction_ids.add(identity)
                            original_predictions.append(prediction_record(d,key,v,f,m,src,combo,prob,result,cut,at,partial,plans.get((v,f,m))==n))
                        if result is None:continue
                        row=(d,key,*result)
                        k=(v,f,m,n)
                        if partial:
                            provisional[k].append(row);continue
                        pending.append((k,row))
                        if n=="original":
                            base[v,f,m].append(row)
                            if not result[2]:cal.append((v,f,m,min(9,int(prob*10)),result[1]))
                        if plans.get((v,f,m))==n:
                            selected[v,f,m].append(row)
                            L.live.append(dict(date=str(d),key=key,family=f,market=m,variant=n,combination=combo,stake=100,paid=result[0],hit=result[1],refund=result[2]))
        if partial:continue
        for k,row in pending:L.hist[k].append(row)
        for v,f,m,b,y in cal:L.cal[v,f,m,b].append((d,y))
        for v,o in order:L.orders[v].append((d,o))
        days.append(str(d))
    next_day=today
    L.review(next_day)
    rows=[]
    for v in range(1,25):
        for f in FAMILIES:
            for m in MARKETS:
                k=(v,f,m);rows.append(dict(venue=v,family=f,market=m,original=stats(base[k]),walk_forward=stats(selected[k]),
                    next_policy=L.active.get(k),candidate_replay={n:stats(L.hist[(*k,n)]) for n in VARIANTS},today_provisional={n:stats(provisional[(*k,n)]) for n in VARIANTS}))
    return dict(policy="venue-self-learning-research-v1",research_only=True,days=days,next_policy_date=str(next_day),coverage=dict(coverage),provisional_date=str(today),provisional_coverage=dict(today_coverage),historical_reference=historical_reference(root,today),rows=rows,latest_review=L.audit[-240:],replay=L.live,
        original_predictions=original_predictions,
        original_prediction_count=len(original_predictions),
        original_prediction_coverage=dict(Counter(x["family"] for x in original_predictions)),
        original_prediction_note="Original saved reference choices, before learner selection; hypothetical flat 100 units only. Missing families not invented; older historical_reference kept separate.",
        limitations=["Only saved five-family reference records; absent weekly predictions not invented.","Full trio distributions available only for previous/current; new/quant use saved trio, calibration and venue order variants.","Historical result payout used only after prediction; selection uses earlier JST dates only. Current-day results are provisional and never enter training.","Insufficient data yields HOLD, not a fabricated 100% ROI.","No automatic wagers or production promotion."])
def selftest():
    d=date(2026,12,5);L=Learner();k=(1,"current","3f","original")
    for i in range(15,45):L.hist[k].append((d-timedelta(days=i),str(i),120,1,0))
    for i in range(1,15):L.hist[k].append((d-timedelta(days=i),str(i),120,1,0))
    assert not L.review(d) # validation needs 15
    L.hist[k].append((d-timedelta(days=1),"extra",120,1,0))
    assert L.review(d)[k[:3]]=="original"
    L.hist[k].append((d,"future",0,0,0))
    assert L.review(d)[k[:3]]=="original"
    for i in range(1,15):L.hist[k].append((d-timedelta(days=i),"loss"+str(i),0,0,0))
    assert k[:3] not in L.review(d)
    assert any(a["trigger_95"] for a in L.audit)
    assert not L.review(d).get((2,"current","3f"))
    assert stats([])["roi"] is None
    assert settle({"status":"cancelled"},"1-2-3","3t")== (100,0,1)
    cut=ts("2026-12-05T12:00:00+09:00");at=cut-timedelta(minutes=5)
    rec=prediction_record(d,"01-01",1,"current","3f",{"model":"test"},"1-2-3",.5,(250,1,0),cut,at,False,False)
    assert rec["combination"]=="1-2-3" and rec["paid"]==250 and not rec["selected_original"]
    missing=prediction_record(d,"01-01",1,"current","3t",{},"1-2-3",.1,None,cut,at,True,False)
    assert missing["settlement"]=="unavailable" and missing["paid"] is None and missing["provisional"]
    print("PASS: minimum samples, disjoint windows, no future leakage, 95% trigger, hold, refund, original ledger")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--live",type=Path);p.add_argument("--output",type=Path);p.add_argument("--selftest",action="store_true");a=p.parse_args()
    selftest()
    if a.live and a.output:
        a.output.write_text(json.dumps(load(a.live),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
