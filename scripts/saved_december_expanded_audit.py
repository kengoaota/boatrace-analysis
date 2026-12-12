"""Audit saved settlements, not newly generated forecasts."""
import argparse,collections,json
from pathlib import Path
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def stat(rows):
    n=len(rows);s=sum(x[2] for x in rows);p=sum(x[3] for x in rows)
    return {"n":n,"stake":s,"paid":p,"profit":p-s,"roi":100*p/s if s else None,"hit_pct":100*sum(x[4] for x in rows)/n if n else None}
def main(a):
    data=collections.defaultdict(dict);duplicates=collections.Counter();availability=collections.defaultdict(dict)
    def add(name,day,k,stake,paid,hit):
        if stake<=0:return
        v=int(k.split("-")[0]);key=(day,k)
        value=(day,v,int(stake),int(paid),int(hit))
        if key in data[name] and data[name][key]!=value:
            duplicates[name]+=1;return
        data[name][key]=value
    for d in [f"2026-12-{day:02d}" for day in range(1,13)]:
        j=read(a.independent/d/"score.json")
        for x in j.get("races",[]):
            status=x.get("history_status","unspecified")
            for m in ("trifecta","trio"):
                add("independent/"+x["model"]+"/"+m+"/"+status,d,x["key"],100,x[m+"_paid"],x[m+"_hit"])
        for f in ("trifecta","odds_free_trifecta","flexible_market_trifecta"):
            j=read(a.live/"live"/d/(f+"_backtest_day.json"))
            for x in j.get("races",[]):
                if x.get("refund",0):continue
                status="provisional" if x.get("provisional",False) else "formal"
                add(f+"/"+x["mode"]+"/"+status,d,x["key"],x["stake"],x["revenue"],x["hit"])
        j=read(a.live/"live"/d/"exhibition14_dual_backtest_day.json")
        for x in j.get("races",[]):
            if x.get("refunds",0) or x.get("stake")!=200:continue
            for m in ("trifecta","trio"):
                add("exhibition14_dual/"+m,d,x["key"],100,x[m+"_paid"],x[m+"_hit"])
        j=read(a.x20/d/"x20_settlement.json")
        for x in j.get("races",[]):
            if x.get("status")!="settled":continue
            for m in ("trifecta","trio"):
                add("X20/"+m+"/"+x.get("history_status","unspecified"),d,x["key"],x.get("stake_each",100),x[m+"_paid"],x[m+"_hit"])
        j=read(a.entry/d/"score.json")
        availability["entry_only"][d]={"settled":j.get("metrics",{}).get("n",0)}
        for x in j.get("races",[]):
            for m in ("trifecta","trio"):
                if all(k in x for k in ("key",m+"_paid",m+"_hit")):add("entry_only/"+m,d,x["key"],100,x[m+"_paid"],x[m+"_hit"])
        for f in ("latest","weekly_latest"):
            j=read(a.quant/d/(f+".json"))
            availability["quant/"+f][d]={"statuses":dict(collections.Counter(x.get("status","unknown") for x in j.get("races",[]))),"reasons":dict(collections.Counter(x.get("reason","unspecified") for x in j.get("races",[]) if x.get("status")=="unavailable"))}
    report={"research_only":True,"range":["2026-12-01","2026-12-12"],"availability":availability,"conflicting_duplicate_counts":dict(duplicates),"methods":{}}
    for name,rows in sorted(data.items()):
        vals=list(rows.values())
        report["methods"][name]={"all":stat(vals),"venue":{str(v):stat([x for x in vals if x[1]==v]) for v in range(1,25)},"daily":{d:stat([x for x in vals if x[0]==d]) for d in sorted(set(x[0] for x in vals))}}
    groups=collections.defaultdict(list)
    for name in data:
        if name.startswith("independent/"):
            _,model,market,status=name.split("/")
            groups[(market,status)].append(name)
        elif name.startswith(("trifecta/","odds_free_trifecta/","flexible_market_trifecta/")):
            f,mode,status=name.split("/")
            groups[(f,status)].append(name)
    report["matched_groups"]={}
    for (g,status),names in groups.items():
        shared=set.intersection(*(set(data[n]) for n in names))
        report["matched_groups"][g+"/"+status]={"n":len(shared),"methods":{n:stat([data[n][k] for k in shared]) for n in sorted(names)}}
    report["limitations"]=["Saved settled rows only; different coverage is not a fair head-to-head comparison. Matched groups separate history statuses and provisional/formal. Refunds excluded where recorded. No reconstruction of unavailable forecasts or future recommendations.","Different source dates: live saved results start December 1, independent models start December 8. Short retrospective window; no new model fitting, no production change. Quant status only when no score exists. Source scores are used as recorded, not independently reconstructed."]
    assert report["methods"],"no settlements"
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"methods":{n:v["all"] for n,v in report["methods"].items()},"availability":availability},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("independent","live","x20","entry","quant","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
