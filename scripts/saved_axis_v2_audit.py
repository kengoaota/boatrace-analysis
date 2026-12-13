"""Retrospective paired diagnostic on immutable saved X20 v2 axes; no live modifications."""
import argparse,collections,hashlib,itertools,json,math
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
from x20_settlement import stamp,payout,norm
from datetime import datetime
ORD=list(itertools.permutations(range(1,7),3))
T=["".join(map(str,x)) for x in ORD]
I={t:i for i,t in enumerate(T)}
S=[set(t) for t in T]
P=list(itertools.combinations("123456",2))
AX={p:[i for i,t in enumerate(S) if set(p)<=t] for p in P}
EX={(p,e):[i for i in AX[p] if not S[i].intersection(e)] for p in P for e in P if not set(p).intersection(e)}
def read(p):return json.loads(p.read_text())
def metric(rs,n):
    N=len(rs);h=sum(x[2] for x in rs);paid=sum(x[3] for x in rs);stake=N*n*100
    return dict(n=N,hits=h,hit_pct=100*h/N if N else None,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake if stake else None)
def main(a):
    counts=collections.Counter();groups=collections.defaultdict(list);rows=[]
    for d in ("2026-12-12","2026-12-13"):
        root=a.pred/d;latest=read(root/"x20_latest.json")
        assert latest["date"]==d
        for x in latest["races"]:
            axis=x.get("production_axis8")
            if not axis or axis.get("policy")!="venue-2pp-zero-excluded-high-odds-v2":continue
            counts[d+":saved_v2"]+=1
            k=x["key"]
            try:
                cut=stamp(x["cutoff"]);rev=cut.strftime("%H%M")
                assert cut.date().isoformat()==d
                f=root/"x20_predictions"/k/rev/"X20_60d_venue_frozen.json";p=read(f)
                assert p["key"]==k and p["cutoff"]==x["cutoff"] and p["status"]=="saved" and p["virtual_only"]
                at=stamp(axis["calculated_at"]);assert stamp(p["calculated_at"])<=at<cut
                if p.get("production_axis8")!=axis:
                    side=read(root/"axis8_predictions"/k/rev/"axis8.json")
                    assert side["axis"]==axis and side["key"]==k and side["cutoff"]==x["cutoff"] and side["source_sha256"]==hashlib.sha256(f.read_bytes()).hexdigest()
                assert stamp(axis["publisher_at"])<=stamp(axis["odds_at"])<=at
                q=np.array(p["probabilities"],float)
                assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                assert T[int(q.argmax())]==p["trifecta"].replace("-","")
                t8,t12,t24=[axis[z] for z in ("tickets","tickets12","tickets24")]
                assert len(set(t8))==8 and len(set(t12))==12 and len(set(t24))==24 and set(t8)<=set(t12)<=set(t24)<=set(T)
                odds=axis["ticket_odds"];assert set(odds)==set(t12) and all(math.isfinite(v) and v>=1 for v in odds.values())
                assert t8==t12[:8] and all(odds[t12[i]]>=odds[t12[i+1]] for i in range(11))
                raw=read(a.live/"live"/d/"results"/(k+".json"))
                v,n=map(int,k.split("-"));u=urlparse(raw["source"]);qs=parse_qs(u.query)
                assert u.hostname=="www.boatrace.jp" and qs["hd"]==[d.replace("-","")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n
                assert int(raw["venue"])==v and int(raw["race"])==n and raw["status"]=="confirmed" and cut<=stamp(raw["fetched_at"])
                actual,y,_=payout(raw);actual="".join(map(str,actual))
                if any(tab and tab[0] and norm(tab[0][0])=="返還" and any(norm(cell) for row in tab[1:] for cell in row) for tab in raw["tables"]):
                    counts[d+":refund_excluded"]+=1;continue
            except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError) as exc:
                counts[d+":"+type(exc).__name__]+=1;continue
            choices={"saved_24":t24,"saved_12":t12,"saved_8":t8}
            best=max(AX,key=lambda z:q[AX[z]].sum())
            joint=max(EX,key=lambda z:q[EX[z]].sum())
            bestex=max((e for pp,e in EX if pp==best),key=lambda e:q[EX[best,e]].sum())
            for name,ids in (("pair_24",AX[best]),("joint_24",AX[joint[0]]),("pair_12",EX[best,bestex]),("joint_12",EX[joint])):
                choices[name]=[T[i] for i in ids]
            for name,power in (("prob_8",0),("mixed25_8",.25),("mixed50_8",.5),("value_8",1)):
                choices[name]=sorted(t12,key=lambda t:(-q[I[t]]*odds[t]**power,t))[:8]
            # No odds for alternative axis sets: probability-only selection.
            choices["joint_prob_8"]=[T[i] for i in sorted(EX[joint],key=lambda i:(-q[i],i))[:8]]
            for name,tickets in choices.items():
                h=int(actual in tickets);groups[name].append((d,v,h,y*h))
            rows.append({"date":d,"key":k,"actual":actual,"payout":y,"hits":{n:int(actual in t) for n,t in choices.items()}})
            counts[d+":matched"]+=1
    assert rows and all(len(x)==len(rows) for x in groups.values())
    report={"research_only":True,"matched":len(rows),"coverage":dict(counts),"all":{},"daily":{},"venue":{},"limitations":["Reconstructed candidate sets using immutable predeadline probabilities and the saved v2 selection-time quotes; not previously saved alternative forecasts. Existing v2 is the actual saved reference.","December 12-13 is an already observed, small sample; no prospective validation. Refund and unresolved results excluded for all variants. Alternative axis 8 uses probabilities only, as saved ticket quotes cover the original 12 only. No production change."]}
    for name,rs in groups.items():
        n=int(name.rsplit("_",1)[1])
        report["all"][name]=metric(rs,n)
        for d in ("2026-12-12","2026-12-13"):report["daily"].setdefault(d,{})[name]=metric([x for x in rs if x[0]==d],n)
        for v in sorted({x[1] for x in rs}):report["venue"].setdefault(str(v),{})[name]=metric([x for x in rs if x[1]==v],n)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    (a.out/"rows.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")
    print(json.dumps({"coverage":dict(counts),"all":report["all"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pred","live","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
