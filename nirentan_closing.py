"""Research-only capture of official ordered two-boat closing odds."""
import argparse
import collections
from datetime import date
from itertools import permutations
import json
import math
from pathlib import Path
import re
import time

from collect_live import request, stamp
from odds_metadata import odds_metadata
from race_pages import grid
from stable_transport import allowed
from nirentan_annual import git

EXPECTED={f"{a}-{b}" for a,b in permutations(range(1,7),2)}

def parse_ordered(doc):
    label=doc.find("span",class_="title7_mainLabel",string=lambda x:x and x.strip()=="2連単オッズ")
    if label is None:raise ValueError("missing exact 2連単オッズ heading")
    table=label.find_next("table")
    if table is None:raise ValueError("missing ordered table")
    result={}
    for row in grid(table):
        if len(row)!=12:continue
        for a in range(1,7):
            other,value=row[(a-1)*2:a*2]
            if not re.fullmatch("[1-6]",other) or int(other)==a:continue
            key=f"{a}-{other}"
            raw=value.replace(",","").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?",raw):
                number=float(raw)
                quote=number if math.isfinite(number) and number>0 else None
            elif raw in ("","-","--","–","—","欠場","返還"):
                quote=None
            else:continue
            if key in result:raise ValueError("duplicate ordered combination "+key)
            result[key]=quote
    if set(result)!=EXPECTED:
        raise ValueError("incomplete ordered matrix: "+str(len(result))+"/30")
    return result

def selftest():
    from bs4 import BeautifulSoup
    from itertools import permutations
    # Include unordered table as a decoy; require both directions and all 30 keys.
    header='<span class="title7_mainLabel">2連単オッズ</span><table><tbody>'
    body=""
    for row in range(5):
        body+="<tr>"
        for a in range(1,7):
            b=[j for j in range(1,7) if j!=a][row]
            body+=f"<td>{b}</td><td>{a*10+b}.1</td>"
        body+="</tr>"
    html=header+body+"</tbody></table>"+'<span class="title7_mainLabel">2連複オッズ</span><table></table>'
    result=parse_ordered(BeautifulSoup(html,"html.parser"))
    assert len(result)==30 and result["1-2"]==12.1 and result["2-1"]==21.1
    try:parse_ordered(BeautifulSoup(html.replace("<td>12.1</td>","<td>bad</td>"),"html.parser"))
    except ValueError:pass
    else:raise AssertionError("invalid quote accepted")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--date",type=date.fromisoformat,default=date(2026,12,13))
    p.add_argument("--output",default="nirentan_closing.json")
    args=p.parse_args()
    selftest()
    day=str(args.date)
    ref=git("rev-parse","origin/boatrace-live").decode().strip()
    schedule=json.loads(git("show",ref+f":live/{day}/schedule.json"))["races"]
    out={"date":day,"source_ref":ref,"kind":"closing_odds_only","research_only":True,"races":{}}
    target=Path(args.output)
    for key in sorted(schedule):
        v,r=map(int,key.split("-"))
        if not allowed():
            out["races"][key]={"status":"deferred","reason":"official source cooldown"}
            continue
        try:
            doc,received,url=request("odds2tf",args.date,v,r)
            final,updated=odds_metadata(doc)
            if not final:raise ValueError("not explicitly labeled closing odds")
            odds=parse_ordered(doc)
            valid=sum(x is not None for x in odds.values())
            out["races"][key]=dict(status="saved" if valid==30 else "partial",
                expected_quotes=30,valid_quotes=valid,odds=odds,
                fetched_at=stamp(received),source=url,closing=True,publisher_label=updated)
        except (ValueError,OSError) as e:
            out["races"][key]={"status":"missing","reason":str(e)}
        time.sleep(.25)
        target.write_text(json.dumps(out,ensure_ascii=False)+"\n")
    out["counts"]=dict(collections.Counter(r["status"] for r in out["races"].values()))
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print("ODDS_CLOSING",json.dumps({"date":day,"scheduled":len(schedule),"counts":out["counts"],
        "complete_quotes":sum(r.get("valid_quotes",0) for r in out["races"].values())},ensure_ascii=False))

if __name__=="__main__":
    main()
