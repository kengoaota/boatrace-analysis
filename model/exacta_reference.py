"""Frozen exacta reference forecasts, solely for virtual comparative evaluation."""
import math,re,itertools,unicodedata
from datetime import datetime
from .runtime import read,write_json,JST
POLICY="exacta-market-marginal-shadow-v1"
PAIRS={"-".join(x) for x in itertools.permutations("123456",2)}
TRIPLES={"-".join(x) for x in itertools.permutations("123456",3)}
METHODS=("exacta_market","trifecta_market_marginal","exacta_market_15m","trifecta_market_marginal_15m")
def stamp(x):return datetime.fromisoformat(x)
def valid_time(q,cut,now,slot=10):
    low,high=(540,660) if slot==10 else (840,960)
    publisher_high=high if slot==10 else 1020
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
def build(record,key,cut,now,slot=10):
    if slot not in (10,15):return None
    try:
        if record["slot"]!=slot or stamp(record["deadline"])!=cut or not 540<=(cut-now).total_seconds()<=660:return None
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
    for name,(probs,source) in methods.items():
        rank=sorted(probs,key=lambda k:(-probs[k],k))
        result[name if slot==10 else name+"_15m"]={"source_slot":slot,"ranked":[{"combination":k,"market_probability":probs[k],
                                "odds":quotes[k] if valid_quote(quotes.get(k)) else None} for k in rank[:5]],
                      "calculated_at":now.isoformat(),"source_odds_at":source["fetched_at"],
                      "source_publisher_at":source["publisher_at"],
                      "exacta_odds_at":q.get("fetched_at") if quotes else None,
                      "probability_kind":"normalized_market_implied_not_calibrated"}
    return dict(policy=POLICY,key=key,date=cut.date().isoformat(),cutoff=cut.isoformat(),calculated_at=now.isoformat(),slot=10,
                virtual_only=True,retrospective=False,odds_at=q.get("fetched_at") if quotes else None,
                publisher_at=q.get("publisher_at") if quotes else None,methods=result)
def model_pair_rank(probabilities, order):
    """Marginalize a validated 120-way model distribution, independent of odds."""
    rows=list(order);probs=list(probabilities)
    if len(rows)!=120 or len(probs)!=120:raise ValueError("invalid X20 size")
    keys=["-".join(str(int(i)+1) for i in row) for row in rows]
    if set(keys)!=TRIPLES or any(not math.isfinite(float(v)) or float(v)<0 for v in probs) or abs(sum(probs)-1)>1e-6:
        raise ValueError("invalid X20 distribution")
    pairs={k:0. for k in PAIRS}
    for key,v in zip(keys,probs):pairs[key[:3]]+=float(v)
    return [{"combination":k,"model_probability":pairs[k],"odds":None} for k in sorted(pairs,key=lambda k:(-pairs[k],k))[:5]]
def tick(root,clock=lambda:datetime.now(JST)):
    entries=[]
    for key,r in read(root/"schedule.json",{}).get("races",{}).items():
        try:cut=stamp(f"{root.name}T{r['deadline_jst']}:00+09:00")
        except (KeyError,ValueError,TypeError):continue
        rev=cut.strftime("%H%M");path=root/"exacta_reference"/key/f"{rev}.json"
        p=read(path,{})
        now=clock()
        if r.get("status")=="scheduled" and 540<=(cut-now).total_seconds()<=660 and (not p or not all(m in p.get("methods",{}) for m in METHODS[:2])):
            fresh=build(read(root/"timed"/key/f"{rev}-10.json",{}),key,cut,clock())
            # Separately labelled earlier complete books, only when the corresponding
            # 10-minute method is absent. Never backdate or overwrite a forecast.
            if 540<=(cut-clock()).total_seconds()<=660:
                fallback=build(read(root/"timed"/key/f"{rev}-15.json",{}),key,cut,clock(),slot=15)
                if fallback:
                    existing=set(p.get("methods",{}))|set((fresh or {}).get("methods",{}))
                    missing={m:v for m,v in fallback["methods"].items() if m.removesuffix("_15m") not in existing and m not in existing}
                    if missing:
                        if fresh:fresh=dict(fresh,methods={**fresh["methods"],**missing})
                        else:fresh=dict(fallback,methods=missing)
            if fresh and 540<=(cut-clock()).total_seconds()<=660:
                if not p:
                    p=fresh
                    write_json(path,p)
                elif p.get("policy")==POLICY and p.get("cutoff")==cut.isoformat():
                    additions={m:v for m,v in fresh["methods"].items() if m not in p.get("methods",{})}
                    if additions:
                        p=dict(p,methods={**p["methods"],**additions})
                        write_json(path,p)
        if p and p.get("policy")==POLICY and p.get("cutoff")==cut.isoformat():entries.append(p)
    target=root/"exacta_latest.json"
    data=dict(date=root.name,policy=POLICY,virtual_only=True,races=sorted(entries,key=lambda p:(p["cutoff"],p["key"])))
    if read(target,{})!=data:write_json(target,data)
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
def score(root):
    totals={f"{m}_top{n}":dict(settled=0,stake=0,revenue=0,hits=0,refunds=0,hit_races=[]) for m in METHODS for n in (1,3,5)}
    schedule=read(root/"schedule.json",{}).get("races",{})
    for p in read(root/"exacta_latest.json",{}).get("races",[]):
        try:
            key=p["key"];cut=stamp(f"{root.name}T{schedule[key]['deadline_jst']}:00+09:00")
            raw=read(root/"results"/f"{key}.json",{})
            if p["policy"]!=POLICY or stamp(p["cutoff"])!=cut or p["retrospective"] or not p["virtual_only"] or not 540<=(cut-stamp(p["calculated_at"])).total_seconds()<=660 or stamp(raw["fetched_at"])<cut:continue
        except (KeyError,TypeError,ValueError):continue
        for m,data in p["methods"].items():
            if m not in METHODS:continue
            try:
                at=stamp(data.get("calculated_at",p["calculated_at"]))
                if not 540<=(cut-at).total_seconds()<=660:continue
            except (KeyError,TypeError,ValueError):continue
            ranked=data["ranked"]
            for n in (1,3,5):
                picks=[q["combination"] for q in ranked[:n]]
                if len(set(picks))!=n or not set(picks)<=PAIRS:continue
                outcomes=[settle(k,raw) for k in picks]
                if any(x is None for x in outcomes):continue
                a=totals[f"{m}_top{n}"];hit=int(any(x[1] for x in outcomes))
                a["settled"]+=1;a["stake"]+=100*n;a["revenue"]+=sum(x[0] for x in outcomes);a["hits"]+=hit;a["refunds"]+=sum(x[2] for x in outcomes)
                if hit:a["hit_races"].append(key)
    for a in totals.values():
        a.update(hit_rate=100*a["hits"]/a["settled"] if a["settled"] else None,roi=100*a["revenue"]/a["stake"] if a["stake"] else None,profit=a["revenue"]-a["stake"] if a["stake"] else None)
    target=root/"exacta_backtest_day.json";data=dict(date=root.name,policy=POLICY,virtual_only=True,stake_per_point=100,metrics=totals)
    if read(target,{})!=data:write_json(target,data)
