#!/usr/bin/env python3
"""Prospective replay: racer win technique and conditional runner-up. Research only."""
import json,re,sys,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from independent_five_exacta_20261226 import read,settled,forecast,summarize,valid,PAIRS
def result_info(path):
    o=read(path)
    if o.get("status")!="confirmed":return None
    finish={}
    for table in o.get("tables",[]):
        for row in table:
            try:
                rank=int(unicodedata.normalize("NFKC",row[0]));boat=int(row[1])
                racer=re.match(r"\s*(\d{4})",row[2])
                if 1<=rank<=3 and 1<=boat<=6 and racer:finish[rank]=(boat,racer.group(1))
            except (ValueError,IndexError,TypeError):pass
    tactic=None
    for table in o.get("tables",[]):
        if table and table[0] and table[0][0]=="決まり手" and len(table)>1 and table[1]:tactic=str(table[1][0]).strip()
    if set(finish)!={1,2,3}:return None
    return finish,tactic
def entry_ids(root,key,cut):
    at=cut-timedelta(minutes=7);rev=cut.strftime("%H%M")
    pages=[read(root/f/(key+".json")) for f in ("morning_entries","recovery_entries")]
    for p in (root/"timed"/key).glob(rev+"-*.json"):
        obj=read(p)
        if obj.get("deadline")==cut.isoformat():pages.append(obj.get("pages",{}).get("racelist",{}))
    pages=[p for p in pages if valid(p,cut,at)]
    pages.sort(key=lambda p:p["fetched_at"],reverse=True)
    for p in pages:
        ids={}
        for row in (p.get("tables") or [[]])[0]:
            try:
                b=int(unicodedata.normalize("NFKC",row[0]));m=re.match(r"\s*(\d{4})\s*/",row[2])
                if 1<=b<=6 and m:ids[b]=m.group(1)
            except (ValueError,TypeError,IndexError):pass
        if set(ids)==set(range(1,7)):return ids
    return None
def top(s):return sorted(s,key=lambda p:(-s[p],p))[:5]
def main(root):
    racer_runs=Counter();racer_wins=Counter();racer_tactics=defaultdict(Counter);pair=Counter();global_pair=Counter();venue=defaultdict(Counter);daily=defaultdict(list)
    all_rows=defaultdict(list);common=defaultdict(list);missing=Counter();stats=Counter();technique=Counter();venues=defaultdict(lambda:defaultdict(list))
    for d in sorted(root.iterdir()):
        day=d.name
        if not d.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",day) or day>"2026-12-25":continue
        schedule=read(d/"schedule.json").get("races",{})
        rs={p.stem:(settled(p),result_info(p)) for p in (d/"results").glob("*.json")}
        for key,(sett,info) in sorted(rs.items()):
            if day<"2026-12-01" or not sett:continue
            stats["confirmed"]+=1
            try:cut=datetime.fromisoformat(day+"T"+schedule[key]["deadline_jst"]+":00+09:00")
            except (KeyError,ValueError,TypeError):missing["schedule"]+=1;continue
            ids=entry_ids(d,key,cut)
            if not ids:missing["precutoff_entries"]+=1;continue
            if sum(global_pair.values())<100:missing["prior_results"]+=1;continue
            # Counts through previous day only. Racer histories derived from confirmed results,
            # not outcomes of current or later races. Bayesian smoothing towards lane baseline.
            histn=sum(racer_runs[v] for v in ids.values())
            known=sum(racer_runs[v]>0 for v in ids.values())
            stats["candidate_races"]+=1
            if known==6:stats["all_six_racer_history"]+=1
            if histn>=30:stats["at_least_30_racer_records"]+=1
            priors={p:(global_pair[p]+1)/(sum(global_pair.values())+30) for p in PAIRS}
            # pair-specific ability and race position: baseline is complete historical pair distribution
            def score(p,variant):
                i,j=p
                a=ids[i];b=ids[j]
                wa=(racer_wins[a]+2)/(racer_runs[a]+12)
                wb=(racer_wins[b]+2)/(racer_runs[b]+12)
                base=priors[p]
                if variant=="racer":return base*(wa**.6)
                if variant=="conditional":return base*(wa**.6)*((pair[(a,b)]+3)/(racer_wins[a]+15))**.35
                # racer actual historical attack wins; limited correction with strong shrinkage.
                tc=racer_tactics[a]
                attack=tc["まくり"]+tc["まくり差し"]+tc["差し"]
                propensity=(attack+2)/(racer_wins[a]+12)
                return base*(wa**.6)*((pair[(a,b)]+3)/(racer_wins[a]+15))**.35*(propensity**.25 if i!=1 else 1)
            models={k:top({p:score(p,k) for p in PAIRS}) for k in ("racer","conditional","technique")}
            base=forecast(d,key,cut,global_pair,venue[key[:2]])
            for k in ("market15","exhibition","racer_ability","venue_history"):
                if k in base:models[k]=base[k]
            for k,picks in models.items():
                x=(day,sum(sett.get(p,0) for p in picks));all_rows[k].append(x);venues[k][key[:2]].append(x)
            if all(k in models for k in ("racer","conditional","technique","market15","exhibition","racer_ability","venue_history")):
                for k,picks in models.items():common[k].append((day,sum(sett.get(p,0) for p in picks)))
        # Update only after whole calendar day.
        for key,(sett,info) in rs.items():
            if not sett:continue
            for p in sett:global_pair[p]+=1;venue[key[:2]][p]+=1
            if not info:continue
            finish,tactic=info
            if len(sett)!=1:continue
            winning=next(iter(sett))
            if winning!=(finish[1][0],finish[2][0]):continue
            a,b=finish[1][1],finish[2][1];racer_wins[a]+=1;pair[(a,b)]+=1
            if tactic:racer_tactics[a][tactic]+=1;technique[tactic]+=1
            # All six entrants if result table includes them, otherwise do not invent runs.
            obj=read(d/"results"/(key+".json"))
            entrants=set()
            for tab in obj.get("tables",[]):
                for row in tab:
                    try:
                        rk=int(unicodedata.normalize("NFKC",row[0]))
                        m=re.match(r"\s*(\d{4})",row[2])
                        if 1<=rk<=6 and m:entrants.add(m.group(1))
                    except (ValueError,TypeError,IndexError):pass
            if len(entrants)==6:
                for z in entrants:racer_runs[z]+=1
            else:
                # Exclude from per-racer win rates if participation denominator missing.
                racer_wins[a]-=1;pair[(a,b)]-=1
                if tactic:racer_tactics[a][tactic]-=1
    def summ(v):
        return {**summarize(v),"early":summarize([x for x in v if x[0]<="2026-12-18"]),"late":summarize([x for x in v if x[0]>"2026-12-18"])}
    report={"coverage":dict(stats),"missing":dict(missing),"technique_history":dict(technique),"all_available":{k:summ(v) for k,v in all_rows.items()},"common":{k:summ(v) for k,v in common.items()},"venue_common_missing":"all-available by venue only","venues":{k:{vv:summarize(v) for vv,v in by.items()} for k,by in venues.items()},"notes":["race-day independent training: only previous days","conditional model uses historical exact racer pair; strong smoothing","history from boatrace-live result files only","retrospective reconstruction, not saved original predictions","December is previously explored","3rd place not included"],"production_change":False}
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
