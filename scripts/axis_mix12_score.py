"""Score one verified forward snapshot. Never derive predictions from results."""
from saved_axis_v2_audit import read, stamp, payout, norm, I
from urllib.parse import urlparse,parse_qs
from pathlib import Path
import os,json,collections
record=read(Path("frozen.json"))
commit=stamp(os.environ["SAVED_AT"])
d=record["date"]
assert record["virtual_only"] and record["tickets"]
results={}
for k,x in record["tickets"].items():
    cut=stamp(x["cutoff"])
    assert stamp(x["calculated_at"])<=stamp(x["quote"])<=stamp(record["at"]).replace(microsecond=0)<=commit<cut
    assert 540<=(cut-stamp(x["quote"])).total_seconds()<660
    for name in ("prob","mix"):
        assert len(set(x[name]))==len(x[name])==2 and all(t in I for t in x[name])
    path=Path("official")/(k+".json")
    if not path.exists():
        results[k]={"status":"missing"}
        continue
    raw=read(path)
    v,n=map(int,k.split("-"));u=urlparse(raw["source"]);qs=parse_qs(u.query)
    assert u.hostname=="www.boatrace.jp" and qs["hd"]==[d.replace("-","")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n and int(raw["venue"])==v and int(raw["race"])==n and raw["status"]=="confirmed" and cut<=stamp(raw["fetched_at"])
    if any(tab and tab[0] and norm(tab[0][0])=="返還" and any(norm(cell) for row in tab[1:] for cell in row) for tab in raw["tables"]):
        results[k]={"status":"refund"};continue
    actual,y,_=payout(raw);actual="".join(map(str,actual))

    results[k]=dict(status="confirmed",actual=actual,yen=int(y),**{name:int(y)*(actual in x[name])-200 for name in ("prob","mix")})
done=[x for x in results.values() if x["status"]=="confirmed"]
def metric(name):
    n=len(done);net=sum(x[name] for x in done)
    return dict(n=n,hits=sum(x[name]>-200 for x in done),profit=net,roi=100+net/(2*n) if n else None)
report=dict(version="1.2.2",sha=os.environ["GITHUB_SHA"],frozen=os.environ["FROZEN"],official=os.environ["OFFICIAL"],saved_at=commit.isoformat(),results=results,prob=metric("prob"),mix=metric("mix"))
Path("report.json").write_text(json.dumps(report,indent=2)+"\n")
