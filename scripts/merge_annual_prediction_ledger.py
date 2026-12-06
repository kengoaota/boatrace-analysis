"""Append archival and exact saved reference outputs without equating model identities."""
import argparse,csv,gzip,io,json,re,hashlib
from collections import Counter
from datetime import date
from pathlib import Path
from model.archives import VENUES

FAMILIES=("previous","current","new","quant_fixed","quant_weekly")
MARKETS=("3f","3t")
def key(day,v,r):
    date.fromisoformat(day)
    if not 1<=v<=24 or not 1<=r<=12:raise ValueError("bad race identity")
    return day,v,r
def good(combo,market):
    return isinstance(combo,str) and re.fullmatch(r"[1-6]-[1-6]-[1-6]",combo) and len(set(combo.split("-")))==3 and (market!="3f" or combo.split("-")==sorted(combo.split("-")))
def main(a):
    annual={}
    with gzip.open(a.annual,"rt",encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        headers=reader.fieldnames
        for row in reader:
            match=re.fullmatch(r"(.*?)([0-9]+)R",row["会場・R"])
            k=key(row["営業日"],VENUES.index(match[1])+1,int(match[2]))
            if k in annual:raise ValueError("duplicate annual race")
            annual[k]=row
    quant={}
    with gzip.open(a.quant,"rt",encoding="utf-8") as f:
        for line in f:
            row=json.loads(line); k=key(row["date"],row["venue"],row["race"])
            if k in quant or not good(row["combination"],"3f"):raise ValueError("bad Quant replay record")
            quant[k]=row
    j=json.loads(a.live.read_text(encoding="utf-8"))
    live={}; live_count=Counter()
    for row in j["original_predictions"]:
        v,r=map(int,row["key"].split("-"))
        k=key(row["date"],v,r)
        family,market=row["family"],row["market"]
        if family not in FAMILIES or market not in MARKETS or not good(row["combination"],market):raise ValueError("bad live record")
        ident=k+(family,market)
        if ident in live:raise ValueError("duplicate live record")
        live[ident]=row
        live_count[family+":"+market]+=1
    # Older saved records kept in the source report only: their model IDs
    # and reconstructed 3t order are not interchangeable with these families.
    extra=["legacy_v02_status","quant_v20_3f","quant_v20_result","quant_v20_payout","quant_v20_hit","quant_v20_virtual_paid","quant_v20_source"]
    for family in FAMILIES:
        for market in MARKETS:
            extra.extend([family+"_"+market+"_combo",family+"_"+market+"_model",family+"_"+market+"_status"])
    keys=sorted(set(annual)|set(quant)|{x[:3] for x in live})
    counts=Counter(); full=Counter(); conflicts=0
    with a.output.open("wb") as dst:
        with gzip.GzipFile(filename="",fileobj=dst,mode="wb",mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=headers+extra);writer.writeheader()
                for k in keys:
                    d,v,r=k
                    out=dict(annual.get(k,{"営業日":d,"会場・R":VENUES[v-1]+str(r)+"R","結果出目":""}))
                    # A missing source remains missing, not a predicted number.
                    out["legacy_v02_status"]="not_verified"
                    for name in ("v0.3","V1.0","クオンツV3.0"):
                        x=out.get(name+"予測・判定","").split()
                        if x and good(x[0],"3f"):counts[name]+=1
                    q=quant.get(k)
                    if q:
                        y=out.get("結果出目")
                        if good(y,"3f") and y!=q["result"]:
                            conflicts+=1
                            raise ValueError("result mismatch "+str(k))
                        if not y:out["結果出目"]=q["result"]
                        out.update(quant_v20_3f=q["combination"],quant_v20_result=q["result"],quant_v20_payout=q["result_payout"],quant_v20_hit=q["hit"],quant_v20_virtual_paid=q["paid"],quant_v20_source=q["source_time"])
                        counts["quant-v2.0"]+=1
                    for market in MARKETS:
                        if all(k+(f,market) in live for f in FAMILIES):full[market]+=1
                        for family in FAMILIES:
                            x=live.get(k+(family,market)); prefix=family+"_"+market
                            out[prefix+"_status"]="saved_reference" if x else "not_available"
                            if x:
                                out[prefix+"_combo"]=x["combination"]
                                out[prefix+"_model"]=x.get("model") or "unverified_model_id"
                    writer.writerow(out)
    report=dict(policy="annual-identity-preserving-ledger-v1",annual_original_races=len(annual),
        union_races=len(keys),start=keys[0][0] if keys else None,end=keys[-1][0] if keys else None,
        historical_prediction_coverage=dict(counts),legacy_v02_verified=0,
        exact_saved_reference_coverage=dict(live_count),five_reference_common={m:full[m] for m in MARKETS},
        result_conflicts=conflicts,input_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in (("annual",a.annual),("quant",a.quant),("live",a.live))},
        limitations=["Historical v0.3/V1/V3 and Quant V2 replays are not interchangeable with current five reference family labels.",
                     "Quant V2 supplies 3f only; 3t and legacy v0.2 not reconstructed without original inputs and code.",
                     "Historical replays are not actual predictions issued on those dates; source-time proxy explicitly labeled.",
                     "All candidate outcomes are hypothetical; no live promotion or betting."])
    a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("annual","quant","live","output","report"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
