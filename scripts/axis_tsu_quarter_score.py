"""Score one verified forward snapshot. Never derive predictions from results."""
from saved_axis_v2_audit import read, stamp, payout, norm, I
from urllib.parse import urlparse,parse_qs
from pathlib import Path
import os,json,collections
record=read(Path("frozen.json"))
commit=stamp(os.environ["SAVED_AT"])
d=record["cutoff"][:10]
assert record["virtual_only"] and record["tickets"]
results={}
for k,x in [(record["key"],record)]:
    cut=stamp(x["cutoff"])
    assert stamp(x['quote'])<=stamp(x['calculated_at'])<=commit<cut
    assert 840<=(cut-stamp(x["quote"])).total_seconds()<960
    assert len(set(x['tickets']))==len(x['tickets'])==3 and all(t in I for t in x['tickets'])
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

    results[k]=dict(status="confirmed",actual=actual,yen=int(y),quarter=int(y)*(actual in x["tickets"])-300)
done=[x for x in results.values() if x["status"]=="confirmed"]
def metric(name):
    n=len(done);net=sum(x[name] for x in done)
    return dict(n=n,hits=sum(x[name]>-300 for x in done),profit=net,roi=100+net/(3*n) if n else None)
report=dict(version="1.7.1",sha=os.environ["GITHUB_SHA"],frozen=os.environ["FROZEN"],official=os.environ["OFFICIAL"],saved_at=commit.isoformat(),results=results,quarter=metric("quarter"))
Path("report.json").write_text(json.dumps(report,indent=2)+"\n")
