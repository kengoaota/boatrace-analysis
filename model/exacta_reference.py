"""Frozen exacta reference forecasts, solely for virtual comparative evaluation."""
import math,re,itertools,unicodedata
from datetime import datetime
from .runtime import read,write_json,JST
from . import exacta_exclusion as exclusion
from race_json import read_json
POLICY="exacta-market-marginal-shadow-v1"
PAIRS={"-".join(x) for x in itertools.permutations("123456",2)}
TRIPLES={"-".join(x) for x in itertools.permutations("123456",3)}
METHODS=("exacta_market","trifecta_market_marginal","exacta_market_15m","trifecta_market_marginal_15m")
# Fixed, pre-registered blends selected from the same nine-day saved cohort.
# These are independent market sources; no X20 field is read here.
CALIBRATION_POLICY="market-consensus-calibrated-v1"
CALIBRATION_CONFIG={
    "exacta_market":(0.72,0.28,0.035),
    "trifecta_market_marginal":(0.28,0.72,0.035),
    "exacta_market_15m":(0.35,0.65,0.045),
    "trifecta_market_marginal_15m":(0.15,0.85,0.045),
}
def usable_method(value):
    ranks=value.get("ranked",[]) if isinstance(value,dict) else []
    return (isinstance(ranks,list) and len(ranks)==5
            and all(isinstance(x,dict) and x.get("combination") in PAIRS for x in ranks)
            and len({x["combination"] for x in ranks})==5)

def stamp(x):return datetime.fromisoformat(x)
def valid_time(q,cut,now,slot=10):
    low,high={8:(420,540),9:(480,600),10:(540,660),15:(840,960)}[slot]
    publisher_high=600 if slot==8 else 660 if slot==9 else high if slot==10 else 1020
    try:
        a=stamp(q["fetched_at"]);p=stamp(q["publisher_at"])
        return (q.get("closing",False) is False and stamp(q["deadline"])==cut
                and low<=(cut-a).total_seconds()<=high and low<=(cut-p).total_seconds()<=publisher_high
                and p<=a<=now<cut)
    except (TypeError,KeyError,ValueError,AttributeError):return False
def valid_quote(v):
    return type(v) in (int,float) and math.isfinite(v) and v>=1
def valid_book(q,keys,cut,now,slot=10):
    return (valid_time(q,cut,now,slot) and q.get("status")=="saved"
            and isinstance(q.get("odds"),dict) and set(q["odds"])==keys
            and all(valid_quote(v) for v in q["odds"].values()))
def weights(odds):
    inv={k:1/v for k,v in odds.items()};total=sum(inv.values())
    return {k:v/total for k,v in inv.items()}

def calibrated_rank(base, companion, method, odds):
    """Return calibrated probability and a conservative selection score."""
    if not companion or set(companion)!=set(base):
        return base, base
    direct_weight, marginal_weight, value_weight=CALIBRATION_CONFIG.get(method,(1.0,0.0,0.0))
    # Geometric blending prevents a single noisy source from dominating.
    blended={k:math.exp(direct_weight*math.log(max(base[k],1e-12))
                         +marginal_weight*math.log(max(companion[k],1e-12)))
             for k in base}
    probability=weights({k:1/max(v,1e-12) for k,v in blended.items()})
    # A small, capped value tilt improves payout quality without turning the
    # method into a long-shot picker. It is applied only to a complete exacta
    # book and never changes the stored market probability.
    if odds and set(odds)==set(base):
        ordered=sorted(odds.values())
        median=ordered[len(ordered)//2]
        selection={}
        for k,v in blended.items():
            log_value=max(-0.9,min(0.9,math.log(max(odds[k],1.0)/median)))
            selection[k]=v*math.exp(value_weight*log_value)
        selection=normalize_probabilities(selection)
    else:
        selection=normalize_probabilities(blended)
    return probability,selection

def normalize_probabilities(values):
    total=sum(values.values())
    if not total or not math.isfinite(total):
        return {k:1/len(values) for k in values}
    return {k:v/total for k,v in values.items()}

def build(record,key,cut,now,slot=10):
    if slot not in (8,9,10,15):return None
    try:
        remaining=(cut-now).total_seconds()
        if record["slot"]!=slot or stamp(record["deadline"])!=cut or not (0<remaining<=480 if slot==8 else 0<remaining<=540 if slot==9 else 540<=remaining<=660):return None
        pages=record["pages"]
    except (TypeError,KeyError,ValueError):return None
    q=pages.get("odds2tf",{}).get("exacta",{})
    t=pages.get("odds3t",{})
    # Independently eligible references; never normalize an incomplete book.
    quotes=q.get("odds",{}) if valid_time(q,cut,now,slot) and q.get("closing") is False else {}
    if not isinstance(quotes,dict):quotes={}
    methods={}
    if q.get("closing") is False and valid_book(q,PAIRS,cut,now,slot):
        methods["exacta_market"]=(weights(q["odds"]),q)
    if valid_book(t,TRIPLES,cut,now,slot):
        marginal={k:0. for k in PAIRS}
        for k,v in weights(t["odds"]).items():marginal[k[:3]]+=v
        methods["trifecta_market_marginal"]=(marginal,t)
    if not methods:return None
    result={}
    direct=methods.get("exacta_market",(None,None))[0]
    marginal=methods.get("trifecta_market_marginal",(None,None))[0]
    for name,(probs,source) in methods.items():
        display_name=name if slot in (8,9,10) else name+"_15m"
        companion=marginal if name=="exacta_market" else direct if name=="trifecta_market_marginal" else None
        calibrated,selection=calibrated_rank(probs,companion,display_name,
                                             q.get("odds",{}) if valid_book(q,PAIRS,cut,now,slot) else {})
        rank=sorted(selection,key=lambda k:(-selection[k],-calibrated[k],k))
        rows=[{"combination":k,"market_probability":calibrated[k],
               "selection_score":selection[k],
               "odds":quotes[k] if valid_quote(quotes.get(k)) else None} for k in rank]
        result[display_name]={"source_slot":slot,
                      "ranked":rows[:5],
                      "research_ranked_all":rows,
                      "calculated_at":now.isoformat(),"source_odds_at":source["fetched_at"],
                      "source_publisher_at":source["publisher_at"],
                      "exacta_odds_at":q.get("fetched_at") if quotes else None,
                      "probability_kind":CALIBRATION_POLICY}
    return dict(policy=POLICY,key=key,date=cut.date().isoformat(),cutoff=cut.isoformat(),calculated_at=now.isoformat(),slot=slot,
                virtual_only=True,retrospective=False,odds_at=q.get("fetched_at") if quotes else None,
                publisher_at=q.get("publisher_at") if quotes else None,methods=result)
def model_pair_rank_all(probabilities, order):
    """Marginalize a validated 120-way model distribution to all 30 exacta pairs."""
    rows=list(order);probs=list(probabilities)
    if len(rows)!=120 or len(probs)!=120:raise ValueError("invalid X20 size")
    keys=["-".join(str(int(i)+1) for i in row) for row in rows]
    if set(keys)!=TRIPLES or any(not math.isfinite(float(v)) or float(v)<0 for v in probs) or abs(sum(probs)-1)>1e-6:
        raise ValueError("invalid X20 distribution")
    pairs={k:0. for k in PAIRS}
    for key,v in zip(keys,probs):pairs[key[:3]]+=float(v)
    return [{"combination":k,"model_probability":pairs[k],"odds":None}
            for k in sorted(pairs,key=lambda k:(-pairs[k],k))]

def model_pair_rank(probabilities, order):
    """Preserve the production/reference top five."""
    return model_pair_rank_all(probabilities,order)[:5]
def tick(root,clock=lambda:datetime.now(JST)):
    entries=[]
    production=[]
    waiting={}
    schedule=read_json(root/"schedule.json",{})
    if schedule.get("date",root.name)!=root.name:return
    for key,r in sorted(schedule.get("races",{}).items(),key=lambda item:(item[1].get("deadline_jst") or "99:99",item[0])):
        try:cut=stamp(f"{root.name}T{r['deadline_jst']}:00+09:00")
        except (KeyError,ValueError,TypeError):continue
        rev=cut.strftime("%H%M");path=root/"exacta_reference"/key/f"{rev}.json"
        p=read_json(path,{})
        now=clock()
        if schedule.get("date")==root.name and exclusion.KEY.fullmatch(key):
            try:
                saved=exclusion.record(root,key,r,cut,clock)
                if saved:production.append(saved)
            except (KeyError,TypeError,ValueError,IndexError,AttributeError,OverflowError) as exc:
                code=str(exc)
                waiting[key]=code if code in ("no_complete_exacta","no_six_entries","no_full_exhibition") else "invalid_inputs"
        if r.get("status")=="scheduled" and 540<=(cut-now).total_seconds()<=660 and (not p or not all(usable_method(p.get("methods",{}).get(m)) for m in METHODS)):
            fresh=build(read_json(root/"timed"/key/f"{rev}-10.json",{}),key,cut,clock())
            # Record 15-minute inputs independently even if 10-minute inputs exist.
            # Both are frozen in the official decision window; never backdate or overwrite.
            if 540<=(cut-clock()).total_seconds()<=660:
                fallback=build(read_json(root/"timed"/key/f"{rev}-15.json",{}),key,cut,clock(),slot=15)
                if fallback:
                    # 15-minute methods have distinct names and must be
                    # merged even when the 10-minute build already exists.
                    missing={m:v for m,v in fallback["methods"].items()
                             if not usable_method(p.get("methods",{}).get(m))}
                    if missing:
                        if fresh:fresh=dict(fresh,methods={**fresh["methods"],**missing})
                        else:fresh=dict(fallback,methods=missing)
            if fresh and 540<=(cut-clock()).total_seconds()<=660:
                if not p:
                    p=fresh
                    write_json(path,p)
                elif p.get("policy")==POLICY and p.get("cutoff")==cut.isoformat():
                    additions={m:v for m,v in fresh["methods"].items() if not usable_method(p.get("methods",{}).get(m))}
                    if additions:
                        p=dict(p,methods={**p["methods"],**additions},
                           odds_at=p.get("odds_at") or fresh.get("odds_at"),
                           publisher_at=p.get("publisher_at") or fresh.get("publisher_at"))
                        write_json(path,p)
        # Use the verified nine-minute slot for the deadline-safe first
        # display. The old eight-minute capture is a fallback if that slot
        # was incomplete; preserve 10/15-minute records and provenance.
        if r.get("status")=="scheduled" and 0<(cut-clock()).total_seconds()<=540:
            if any(not usable_method(p.get("methods",{}).get(m)) for m in METHODS[:2]):
                fresh=build(read_json(root/"timed"/key/f"{rev}-09.json",{}),key,cut,clock(),slot=9)
                if not fresh and 0<(cut-clock()).total_seconds()<=480:
                    fresh=build(read_json(root/"timed"/key/f"{rev}-08.json",{}),key,cut,clock(),slot=8)
                if fresh and clock()<cut:
                    if not p:
                        p=fresh
                        write_json(path,p)
                    elif p.get("policy")==POLICY and p.get("cutoff")==cut.isoformat():
                        additions={m:v for m,v in fresh["methods"].items() if m not in p.get("methods",{})}
                        if additions:
                            p=dict(p,methods={**p["methods"],**additions},
                           odds_at=p.get("odds_at") or fresh.get("odds_at"),
                           publisher_at=p.get("publisher_at") or fresh.get("publisher_at"))
                            write_json(path,p)
        if p and p.get("policy")==POLICY and p.get("cutoff")==cut.isoformat():entries.append(p)
    target=root/"exacta_latest.json"
    data=dict(date=root.name,policy=POLICY,virtual_only=True,races=sorted(entries,key=lambda p:(p["cutoff"],p["key"])))
    if schedule.get("date")==root.name:
        data["production_exclusion5"]=dict(policy=exclusion.POLICY,date=root.name,races=production,waiting=waiting)
    if read_json(target,{})!=data:write_json(target,data)
from .exacta_score import settle,score_data

def score(root):
    latest=read_json(root/"exacta_latest.json",{})
    data=score_data(root.name,read_json(root/"schedule.json",{}).get("races",{}),
                    latest.get("races",[]),lambda key:read_json(root/"results"/f"{key}.json",{}),
                    production=latest.get("production_exclusion5"))
    target=root/"exacta_backtest_day.json"
    if read(target,{})!=data:write_json(target,data)
