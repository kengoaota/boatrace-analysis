"""Read-only display test. Never publish into prospective forecasts."""
import argparse,json
from pathlib import Path
from datetime import datetime
from scripts.axis_eight import history_counts,select

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--day",required=True);p.add_argument("--key",required=True)
    p.add_argument("--live",type=Path,required=True);p.add_argument("--research",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=json.loads((a.research/a.day/"x20_latest.json").read_text())
    rows=data["races"]
    row=next(r for r in rows if r["key"]==a.key and r["status"]=="saved")
    assert datetime.fromisoformat(row["calculated_at"])<datetime.fromisoformat(row["cutoff"])
    counts=history_counts(a.live,a.day)
    axis=select(row["exclusion24"],a.key.split("-")[0],counts)
    assert axis is not None and len(axis["tickets"])==len(set(axis["tickets"]))==8
    assert all(set(axis["lanes"]).issubset(set(map(int,t))) and set(map(int,t)).issubset(row["exclusion24"]["remaining"]) for t in axis["tickets"])
    out={"date":a.day,"key":a.key,"cutoff":row["cutoff"],"source_calculated_at":row["calculated_at"],"test_only":True,"production_eligible":False,"retrospective":True,"history_before":a.day,"history_n":sum(counts[0].values()),"venue_history_n":sum(counts[1][a.key.split("-")[0]].values()),"axis8":axis,"exclusion24":row["exclusion24"]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(out,ensure_ascii=False))
if __name__=="__main__":main()
