#!/usr/bin/env python3
"""Research: conditional exacta top-N strategies gated by verified 15m 2T odds."""
import sys,json,re,math
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from independent_five_exacta_20261226 import read,settled,PAIRS,valid
from racer_technique_conditional_20261226 import result_info,entry_ids
def metrics(rows):
    n=len(rows); stake=sum(x["stake"] for x in rows); pay=sum(x["pay"] for x in rows)
    if not n or not stake:return {"races":n}
    vals=sorted([x["pay"] for x in rows],reverse=True)
    return {"races":n,"hits":sum(x["pay"]>0 for x in rows),"hit_pct":round(100*sum(x["pay"]>0 for x in rows)/n,2),"stake":stake,"payout":pay,"profit":pay-stake,"roi_pct":round(100*pay/stake,2),"avg_points":round(stake/(100*n),2),"roi_without_top3":round(100*(pay-sum(vals[:3]))/stake,2)}
def main(root):
    runs=Counter();wins=Counter();pairs=Counter();global_pair=Counter()
    results=[];counts=Counter()
    for d in sorted(root.iterdir()):
        day=d.name
        if not d.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",day) or day>"2026-12-25":continue
        sched=read(d/"schedule.json").get("races",{})
        res={p.stem:(settled(p),result_info(p)) for p in (d/"results").glob("*.json")}
        for key,(sett,info) in sorted(res.items()):
            if day<"2026-12-01" or not sett:continue
            counts["confirmed"]+=1
            try:cut=datetime.fromisoformat(day+"T"+sched[key]["deadline_jst"]+":00+09:00")
            except (KeyError,ValueError,TypeError):counts["missing_schedule"]+=1;continue
            ids=entry_ids(d,key,cut)
            if not ids:counts["missing_precutoff_entry"]+=1;continue
            if sum(global_pair.values())<100:counts["insufficient_prior"]+=1;continue
            rec=read(d/"timed"/key/(cut.strftime("%H%M")+"-15.json"))
            q=rec.get("pages",{}).get("odds2tf",{}).get("exacta",{})
            try:
                f=datetime.fromisoformat(q["fetched_at"]); pub=datetime.fromisoformat(q["publisher_at"])
                book={tuple(map(int,k.split("-"))):float(v) for k,v in q["odds"].items()}
                good=valid(q,cut,cut-timedelta(minutes=7)) and set(book)==set(PAIRS) and all(math.isfinite(v) and v>=1 for v in book.values()) and 840<=(cut-f).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and pub<=f
            except (KeyError,TypeError,ValueError):good=False
            if not good:counts["missing_valid_15m_book"]+=1;continue
            prior={p:(global_pair[p]+1)/(sum(global_pair.values())+30) for p in PAIRS}
            def score(p):
                a,b=ids[p[0]],ids[p[1]]
                return prior[p]*((wins[a]+2)/(runs[a]+12))**.6*((pairs[(a,b)]+3)/(wins[a]+15))**.35
            scores={p:score(p) for p in PAIRS};rank=sorted(PAIRS,key=lambda p:(-scores[p],p))
            # One gate per race, determined before race from 15-minute market, not final dividend.
            favourite=min(book.values());model_odds=book[rank[0]]
            ns={"fixed1":1,"fixed3":3,"fixed5":5,
                "market_1_3_5":1 if favourite<3 else 3 if favourite<6 else 5,
                "market_1_2_3":1 if favourite<3 else 2 if favourite<6 else 3,
                "model_1_3_5":1 if model_odds<3 else 3 if model_odds<6 else 5,
                "model_1_2_3":1 if model_odds<3 else 2 if model_odds<6 else 3}
            # Predeclared threshold x allocation grid; same races and quotes for every rule.
            for low,high in ((2.5,4.0),(2.5,6.0),(3.0,4.0),(3.0,6.0),(3.0,8.0),(4.0,6.0),(4.0,8.0)):
                for nlow,nmid,nhigh in ((1,2,3),(1,3,5),(1,1,3),(1,2,5),(2,3,5),(3,3,5)):
                    name=f"grid_{low}_{high}_{nlow}{nmid}{nhigh}"
                    ns[name]=nlow if model_odds<low else nmid if model_odds<high else nhigh
            for name,n in ns.items():
                results.append({"day":day,"venue":key[:2],"key":key,"rule":name,"points":n,"model_odds":model_odds,"stake":100*n,"pay":sum(sett.get(p,0) for p in rank[:n])})
            counts["eligible"]+=1
        # Only data already available by previous day are used; future results excluded.
        for key,(sett,info) in res.items():
            if not sett:continue
            for p in sett:global_pair[p]+=1
            if not info or len(sett)!=1:continue
            finish,tactic=info
            if next(iter(sett))!=(finish[1][0],finish[2][0]):continue
            entrants=set()
            for tab in read(d/"results"/(key+".json")).get("tables",[]):
                for row in tab:
                    try:
                        rk=int(__import__("unicodedata").normalize("NFKC",row[0]));m=re.match(r"\s*(\d{4})",row[2])
                        if 1<=rk<=6 and m:entrants.add(m.group(1))
                    except (ValueError,TypeError,IndexError):pass
            if len(entrants)!=6:continue
            a,b=finish[1][1],finish[2][1];wins[a]+=1;pairs[(a,b)]+=1
            for z in entrants:runs[z]+=1
    report={"scope":"2026-12-01 to 2026-12-25","data_source":"exact 15m pre-cutoff 2連単 book; reconstructed conditional racer model","counts":dict(counts),"notes":["all rules on same available races; missing excluded, not zero returns","odds thresholds were predeclared 3 and 6","historical reconstruction not saved predictions","December previously explored","final odds used only for settlement","no odds or trained model from post-race data"],"rules":{},"by_venue":{}}
    for rule in sorted({x["rule"] for x in results}):
        rows=[x for x in results if x["rule"]==rule]
        report["rules"][rule]={"all":metrics(rows),"early":metrics([x for x in rows if x["day"]<="2026-12-18"]),"late":metrics([x for x in rows if x["day"]>"2026-12-18"]),"points_distribution":dict(Counter(x["points"] for x in rows)),
          "odds_bands":{label:metrics([x for x in rows if lo<=x["model_odds"]<hi]) for label,lo,hi in (("under3",0,3),("3to6",3,6),("6to10",6,10),("10plus",10,float("inf")) )}}
        report["by_venue"][rule]={v:metrics([x for x in rows if x["venue"]==v]) for v in sorted({x["venue"] for x in rows})}
    grid=[(v["early"].get("roi_pct",-1),k) for k,v in report["rules"].items() if k.startswith("grid_")]
    if grid:
        _,chosen=max(grid)
        report["train_selected_rule"]=chosen
        report["train_selection_warning"]="Selection over 42 variants; late period also previously researched; not independent final holdout."
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":main(Path(sys.argv[1]))
