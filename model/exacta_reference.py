"""Frozen exacta reference forecasts, solely for virtual comparative evaluation."""
import math,re,itertools,unicodedata
from datetime import datetime
from .runtime import read,write_json,JST
POLICY="exacta-market-marginal-shadow-v1"
PAIRS={"-".join(x) for x in itertools.permutations("123456",2)}
TRIPLES={"-".join(x) for x in itertools.permutations("123456",3)}
METHODS=("exacta_market","trifecta_market_marginal")
def stamp(x):return datetime.fromisoformat(x)
def valid_book(q,keys,cut,now):
    try:
        a=stamp(q["fetched_at"]);p=stamp(q["publisher_at"])
        return (q["status"]=="saved" and q.get("closing",False) is False and stamp(q["deadline"])==cut
                and 540<=(cut-a).total_seconds()<=660 and 540<=(cut-p).total_seconds()<=660
                and p<=a<=now<cut and set(q["odds"])==keys
                and all(type(v) in (int,float) and math.isfinite(v) and v>=1 for v in q["odds"].values()))
    except (TypeError,KeyError,ValueError):return False
def weights(odds):
    inv={k:1/v for k,v in odds.items()};total=sum(inv.values())
    return {k:v/total for k,v in inv.items()}
def build(record,key,cut,now):
    try:
        if record["slot"]!=10 or stamp(record["deadline"])!=cut or not 540<=(cut-now).total_seconds()<=660:return None
        q=record["pages"]["odds2tf"]["exacta"]
        if q.get("closing") is not False or not valid_book(q,PAIRS,cut,now):return None
    except (TypeError,KeyError,ValueError):return None
    methods={"exacta_market":weights(q["odds"])}
    t=record["pages"].get("odds3t",{})
    if valid_book(t,TRIPLES,cut,now):
        marginal={k:0. for k in PAIRS}
        for k,v in weights(t["odds"]).items():marginal[k[:3]]+=v
        methods["trifecta_market_marginal"]=marginal
    result={}
    for name,probs in methods.items():
        rank=sorted(probs,key=lambda k:(-probs[k],k))
        result[name]={"ranked":[{"combination":k,"market_probability":probs[k],"odds":q["odds"][k]} for k in rank[:5]],
                      "probability_kind":"normalized_market_implied_not_calibrated"}
    return dict(policy=POLICY,key=key,date=cut.date().isoformat(),cutoff=cut.isoformat(),calculated_at=now.isoformat(),slot=10,
                virtual_only=True,retrospective=False,odds_at=q["fetched_at"],publisher_at=q["publisher_at"],methods=result)
def tick(root,clock=lambda:datetime.now(JST)):
    entries=[]
    for key,r in read(root/"schedule.json",{}).get("races",{}).items():
        try:cut=stamp(f"{root.name}T{r['deadline_jst']}:00+09:00")
        except (KeyError,ValueError,TypeError):continue
        rev=cut.strftime("%H%M");path=root/"exacta_reference"/key/f"{rev}.json"
        p=read(path,{})
        now=clock()
        if not p and r.get("status")=="scheduled" and 540<=(cut-now).total_seconds()<=660:
            p=build(read(root/"timed"/key/f"{rev}-10.json",{}),key,cut,clock())
            if p and clock()<cut:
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
