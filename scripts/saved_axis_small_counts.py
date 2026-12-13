"""Broader immutable X20 saved-input replay. No live forecast writes or purchases."""
import argparse,collections,json,math
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
from saved_axis_v2_audit import ORD,T,I,S,P,AX,EX,stamp,payout,norm,metric,read
from axis_eight import history_counts,select
def quotes(root,k,cut,at):
    valid=[]
    for f in (root/"timed"/k).glob(cut.strftime("%H%M")+"-*.json"):
        try:
            x=read(f);p=x["pages"]["odds3t"]
            assert p["status"]=="saved" and p["matrix_complete"] is True
            assert stamp(x["deadline"])==stamp(p["deadline"])==cut
            u=urlparse(p["source"]);qs=parse_qs(u.query);v,n=map(int,k.split("-"))
            assert u.hostname=="www.boatrace.jp" and u.path.endswith("/odds3t") and qs["hd"]==[cut.strftime("%Y%m%d")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n
            fetch,pub=stamp(p["fetched_at"]),stamp(p["publisher_at"])
            assert pub<=fetch<=at<cut and pub.date()==cut.date()
            o={z.replace("-",""):float(y) for z,y in p["odds"].items()}
            assert set(o)==set(T) and all(math.isfinite(y) and y>=1 for y in o.values())
            valid.append((fetch,pub,o))
        except (AssertionError,KeyError,TypeError,ValueError):continue
    return max(valid,key=lambda z:z[:2])[2] if valid else None
def main(a):
    groups=collections.defaultdict(list);coverage=collections.Counter();rows=[]
    for folder in sorted(a.pred.glob("2026-12-*")):
        d=folder.name
        if not "2026-12-08"<=d<="2026-12-13":continue
        if not (folder/"x20_latest.json").is_file():
            coverage[d+":missing_x20_index"]+=1
            continue
        latest=read(folder/"x20_latest.json");assert latest["date"]==d
        history=history_counts(a.live/"live",d)
        for x in latest["races"]:
            if x.get("status")!="saved":continue
            coverage[d+":saved"]+=1;k=x["key"]
            try:
                cut=stamp(x["cutoff"]);at=stamp(x["calculated_at"])
                p=read(folder/"x20_predictions"/k/cut.strftime("%H%M")/"X20_60d_venue_frozen.json")
                assert cut.date().isoformat()==d and p["key"]==k and p["cutoff"]==x["cutoff"] and stamp(p["calculated_at"])==at<cut and p["status"]=="saved" and p["virtual_only"]
                q=np.asarray(p["probabilities"],float)
                assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6 and T[q.argmax()]==p["trifecta"].replace("-","")
                raw=read(a.live/"live"/d/"results"/(k+".json"))
                v,n=map(int,k.split("-"));u=urlparse(raw["source"]);qs=parse_qs(u.query)
                assert u.hostname=="www.boatrace.jp" and qs["hd"]==[d.replace("-","")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n and int(raw["venue"])==v and int(raw["race"])==n and raw["status"]=="confirmed" and cut<=stamp(raw["fetched_at"])
                if any(tab and tab[0] and norm(tab[0][0])=="返還" and any(norm(cell) for row in tab[1:] for cell in row) for tab in raw["tables"]):
                    coverage[d+":refund"]+=1;continue
                actual,y,_=payout(raw);actual="".join(map(str,actual))
                summary=p.get("exclusion24")
                if summary is None:
                    absent={str(i):float(sum(q[j] for j,t in enumerate(S) if str(i) not in t)) for i in range(1,7)}
                    excluded=sorted(absent,key=lambda i:(-absent[i],i))[:2]
                    assert int(excluded[0])==int(p["exclusion"]["outside_top3"]["lane"])
                    remain=sorted(set("123456")-set(excluded))
                    pairs0=[{"lanes":list(map(int,z)),"probability":float(q[AX[z]].sum())} for z in P if set(z)<=set(remain)]
                    pairs0.sort(key=lambda z:(-z["probability"],z["lanes"]))
                    summary={"excluded":[{"lane":int(z),"probability":absent[z]} for z in excluded],"remaining":list(map(int,remain)),"fixed_pairs":pairs0}
                    coverage[d+":derived_exclusion_from_saved_distribution"]+=1
                base=select(summary,k[:2],history);assert base
                bp=tuple(map(str,sorted(base["lanes"])));be=tuple(map(str,sorted(x["lane"] for x in summary["excluded"])))
                assert set(base["tickets12"])=={T[i] for i in EX[bp,be]}
            except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError) as exc:
                coverage[d+":"+type(exc).__name__]+=1;continue
            coverage[d+":matched"]+=1
            choices={"venue2pp":(bp,be)}
            pairs={z:float(q[AX[z]].sum()) for z in AX}
            best=max(pairs,key=pairs.get)
            joint=max(EX,key=lambda z:q[EX[z]].sum())
            for name,pp in (("maxpair",best),("joint",joint[0])):
                ee=max((e for p0,e in EX if p0==pp),key=lambda e:q[EX[pp,e]].sum())
                choices[name]=(pp,ee)
            for width in (0.01,0.04):
                cand=[z for z in pairs if pairs[z]>=pairs[best]-width]
                local=history[1][k[:2]]
                pp=max(cand,key=lambda z:(sum(n for order,n in local.items() if set(map(int,z))<=set(order)),pairs[z]))
                ee=max((e for p0,e in EX if p0==pp),key=lambda e:q[EX[pp,e]].sum())
                choices["venue"+str(int(width*100))+"pp_global"]=(pp,ee)
            o=quotes(a.live/"live"/d,k,cut,at)
            if o:coverage[d+":odds_matched"]+=1
            def add(group,name,tickets):
                h=int(actual in tickets);groups[group,name,len(tickets)].append((d,v,h,h*y))
            # Prior-day order counts only; shrink venue order frequencies toward nationwide frequencies.
            national,local=history[0],history[1][k[:2]]
            freq=np.array([national[t]+1 for t in ORD],float);freq/=freq.sum()
            vf=np.array([local[t] for t in ORD],float)+100*freq;vf/=vf.sum()
            for name,(pp,ee) in choices.items():
                a24=[T[i] for i in AX[pp]];a12=[T[i] for i in EX[pp,ee]]
                for scope,pool in (("axis24",a24),("excluded12",a12)):
                    for blend in (.15,.30,.50):
                        mix=(1-blend)*q+blend*vf
                        rank=sorted(pool,key=lambda t:(-mix[I[t]],t))
                        for n in (1,2,3,4,5,6):add("all",name+"_"+scope+"_freqblend"+str(int(blend*100)),rank[:n])
                    for mode,power in (("prob",0),("mixed25",.25),("mixed50",.5),("value",1),("high",None)):
                        if mode=="prob":
                            rank=sorted(pool,key=lambda t:(-q[I[t]],t))
                            for n in (1,2,3,4,5,6):
                                if n<=len(pool):add("all",name+"_"+scope+"_prob",rank[:n])
                        if o is not None:
                            rank=sorted(pool,key=lambda t:(-(o[t] if power is None else q[I[t]]*o[t]**power),t))
                            for n in (1,2,3,4,5,6):
                                if n<=len(pool):add("odds",name+"_"+scope+"_"+mode,rank[:n])
    assert groups
    report={"research_only":True,"coverage":dict(coverage),"groups":{},"limitations":["December 8-13 immutable X20 inputs; all alternative ticket sets are retrospective, not actual saved v2 forecasts. Baseline venue2pp reconstructed from prior-day results only. Exact full 120 odds at or before saved X20 calculation, not later or final odds. Fixed sizes 1 through 6; compare full fixed-pair and exclusion-constrained pools, plus prior-day order-frequency regularization. Missing old exclusion summaries are derived only from original immutable probability arrays. Early selection and later assessment are retrospective. No odds availability restriction for all group. Normal non-refunded unique results only. Previously observed dates and small per-venue groups; no automatic promotion."]}
    for cohort in ("all","odds"):
        for n in (1,2,3,4,5,6):
            ms={name:rs for (gr,name,nn),rs in groups.items() if gr==cohort and nn==n}
            if not ms:continue
            assert len({len(rs) for rs in ms.values()})==1
            def compare(fn):return {name:metric([x for x in rs if fn(x)],n) for name,rs in ms.items()}
            overall=compare(lambda x:True)
            assert len(next(iter(ms.values())))==(535 if cohort=="all" else 364), "cohort changed from previous comparison"
            early=compare(lambda x:x[0]<"2026-12-12");late=compare(lambda x:x[0]>="2026-12-12")
            base_name="venue2pp_"+("excluded12" if n<=12 else "axis24")+"_"+("high" if cohort=="odds" else "prob")
            # Choose using earlier days only; report later days independently.
            baseline=early[base_name]
            eligible=[k for k,m in early.items() if m["n"] and m["hit_pct"]>=baseline["hit_pct"] and m["roi"]>baseline["roi"]]
            chosen=max(eligible,key=lambda k:(early[k]["roi"],early[k]["profit"],k)) if eligible else base_name
            def sensitivity(rs):
                m=metric(rs,n);pays=sorted((x[3] for x in rs if x[2]),reverse=True)
                return {"roi_excluding_top1_same_stake":100*(m["paid"]-sum(pays[:1]))/m["stake"] if m["stake"] else None,"roi_excluding_top3_same_stake":100*(m["paid"]-sum(pays[:3]))/m["stake"] if m["stake"] else None,"max_payout":max(pays,default=0)}
            report["groups"][cohort+"_"+str(n)]={"sensitivity":{k:sensitivity(rs) for k,rs in ms.items()},"comparator":base_name,"selected_early":chosen,"all":overall,"early":compare(lambda x:x[0]<"2026-12-12"),"late":compare(lambda x:x[0]>="2026-12-12"),"daily":{d:compare(lambda x:x[0]==d) for d in sorted({r[0] for rs in ms.values() for r in rs})},"venue":{str(v):compare(lambda x:x[1]==v) for v in sorted({r[1] for rs in ms.values() for r in rs})}}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"coverage":dict(coverage),"groups":{k:{"selected":v["selected_early"],"later":v["late"][v["selected_early"]],"baseline":v["late"][v["comparator"]]} for k,v in report["groups"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pred","live","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
