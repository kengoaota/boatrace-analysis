"""Annual descriptive grade, lane, and historical market calibration audit."""
import collections as C
import datetime as dt
import hashlib
import json
from pathlib import Path
import tempfile
from model import archives as ar
from nirentan_annual import git,read,obj,START,END,PAIRS
from nirentan_december_backtest import load,matrix
from nirentan_market_balance import normalize

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive")]
    indices={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs}
    counts=C.Counter();boats=C.defaultdict(C.Counter);pairs=C.defaultdict(C.Counter);market=C.defaultdict(C.Counter)
    heads=C.defaultdict(C.Counter);adj=C.defaultdict(C.Counter);prior=C.defaultdict(C.Counter)
    grades={"A1":4,"A2":3,"B1":2,"B2":1}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"data.lzh"
        for i in range((END-START).days+1):
            d=START+dt.timedelta(days=i);day=str(d)
            def unpack(kind,parser):
                name=f"raw/{day}/{kind}{d:%y%m%d}.lzh"
                ref=next((r for r in refs if name in indices[r]),None)
                if not ref:return None
                raw=read(ref,name);m=f"raw/{day}/manifest.json"
                if m in indices[ref]:
                    sha=obj(ref,m).get("files",{}).get(kind,{}).get("sha256")
                    if sha and hashlib.sha256(raw).hexdigest()!=sha:raise ValueError("checksum "+name)
                path.write_bytes(raw);return parser(ar.text(path))
            programs=unpack("B",ar.program);k=unpack("K",ar.results)
            if programs is None or k is None:counts["missing_days"]+=1;continue
            op=Path("baseline")/(day+".json.gz")
            odds=load(op).get("races",{}) if op.exists() else {}
            updates=C.defaultdict(C.Counter)
            for key,(lanes,pay,_) in k.items():
                counts["listed"]+=1
                if key not in programs or ar.validate(programs[key],lanes,pay)!="分析対象":
                    counts["excluded"]+=1;continue
                bs=programs[key];g={l:bs[l][2] for l in range(1,7)}
                if any(z not in grades for z in g.values()):counts["unknown_grade"]+=1;continue
                counts["verified"]+=1
                t=tuple(l for pos in (1,2,3) for l,z in lanes.items() if z[1]==pos)
                h=g[1];max_other=max(grades[g[l]] for l in range(2,7))
                relation="higher" if grades[h]>max_other else "tied" if grades[h]==max_other else "lower"
                for group in (h,h+"/"+relation,"all/"+relation):
                    heads[group].update(n=1,wins=int(t[0]==1))
                for l in g:
                    z=g[l];f=lanes[l][1]
                    for group in (z,z+f"/lane{l}"):
                        boats[group].update(n=1,first=int(f==1),second=int(f==2),third=int(f==3))
                    stratum=(l,min(9,max(0,int(bs[l][3]))))
                    s=prior[stratum]
                    if s["n"]>=50:
                        adj[z].update(n=1,first=int(f==1),second=int(f==2),expected_first=s["first"]/s["n"],expected_second=s["second"]/s["n"])
                    updates[stratum].update(n=1,first=int(f==1),second=int(f==2))
                win=g[t[0]]+"-"+g[t[1]]
                available=C.Counter(g[a]+"-"+g[b] for a,b in PAIRS)
                for z,n in available.items():
                    pairs[z].update(eligible_races=1,available=n,uniform_expected=n/30,actual=int(win==z))
                q=matrix(odds.get(f"{key[0]:02}-{key[1]:02}",{}))
                if q:
                    counts["complete_market"]+=1
                    pr=normalize(q);gp=C.Counter()
                    for (lane_first,lane_second),v in pr.items():gp[g[lane_first]+"-"+g[lane_second]]+=v
                    # Common denominator across all complete races, absent categories have zero mass.
                    for grade_first in grades:
                        for grade_second in grades:
                            z=grade_first+"-"+grade_second
                            market[z].update(n=1,expected=gp[z],actual=int(win==z))
            for s,c in updates.items():prior[s].update(c)
    def rates(c):
        return dict(c,first_pct=100*c["first"]/c["n"],second_pct=100*c["second"]/c["n"],third_pct=100*c["third"]/c["n"],top2_pct=100*(c["first"]+c["second"])/c["n"])
    res=dict(research_only=True,coverage=dict(counts),source_sha=refs,
        boats={k:rates(v) for k,v in boats.items()},
        lane1={k:dict(v,win_pct=100*v["wins"]/v["n"]) for k,v in heads.items()},
        pairs={k:dict(v) for k,v in pairs.items()},
        adjusted={k:dict(v,first_pct=100*v["first"]/v["n"],expected_first_pct=100*v["expected_first"]/v["n"],second_pct=100*v["second"]/v["n"],expected_second_pct=100*v["expected_second"]/v["n"]) for k,v in adj.items()},
        historical_market={k:dict(v,actual_pct=100*v["actual"]/v["n"],expected_pct=100*v["expected"]/v["n"]) for k,v in market.items()},
        limitations=["Historical odds timestamps unverified; descriptive calibration only.","Prior-day pooled reference controls lane and integer national win-rate band, not causal.","No exhibition, weather or actual course adjustment. No production model changes."])
    Path("nirentan_grade_audit.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
    print("GRADE_COVERAGE",json.dumps(res["coverage"]))
    print("GRADE_BOATS",json.dumps({k:v for k,v in res["boats"].items() if "/" not in k}))
    for k in ("lane1","adjusted","historical_market"):print("GRADE_"+k.upper(),json.dumps(res[k]))
if __name__=="__main__":main()
