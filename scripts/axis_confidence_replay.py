"""Probability reliability diagnostics on fixed saved ticket sets. Virtual research."""
import argparse,collections,gzip,itertools,json
from pathlib import Path
import numpy as np
ORD=list(itertools.permutations(range(1,7),3))
ORDER_INDEX={''.join(map(str,o)):i for i,o in enumerate(ORD)}
PRES=(np.array(ORD)[:,:,None]==np.arange(1,7)).any(1)
PAIRS=list(itertools.combinations(range(1,7),2))
EVENT=np.stack([PRES[:,a-1]&PRES[:,b-1] for a,b in PAIRS],axis=1)
PAIR_INDEX={p:i for i,p in enumerate(PAIRS)}
AXES=("baseline","full_shrunk")
SCOPES=("12_to_8","24_to_8")
FEATURES=("ticket_mass","axis_mass","axis_margin","exclusion_mass","agreement","concentration","ticket_mass_min")
MODELS=("B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions")
def readgz(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def key(r):return (r["day"],int(r["venue"]),int(r["race"]))
def metric(rows,total):
    n=len(rows);h=sum(x["hit"] for x in rows);paid=sum(x["paid"] for x in rows);stake=800*n
    return {"n":n,"eligible":total,"coverage_pct":100*n/total if total else None,"hits":h,"hit_pct":100*h/n if n else None,"mean_ticket_probability":100*float(np.mean([x["ticket_mass"] for x in rows])) if n else None,"stake":stake,"paid":paid,"profit":paid-stake,"roi":100*paid/stake if n else None}
def main(a):
    rows=readgz(a.rows);axes=readgz(a.axes)
    assert len(rows)==len(axes)==13500
    axis_by={key(r):r for r in axes}
    g=np.load(a.independent,allow_pickle=False)
    ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    assert len(ix)==len(g["keys"])
    stack=[]
    for m in MODELS:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        p/=p.sum(1,keepdims=True);stack.append(p)
    stack=np.stack(stack);mean=stack.mean(0)
    pair=mean@EVENT
    groups=collections.defaultdict(list)
    for r in sorted(rows,key=key):
        k=key(r);i=ix[k];ar=axis_by[k]
        p=mean[i];joint=pair[i];qsort=np.sort(joint)
        for ax in AXES:
            v=ar["variants"][ax];ab=tuple(sorted(v["axis"]));ex=tuple(sorted(v["excluded"]))
            j=PAIR_INDEX[ab];margin=float(joint[j]-max(np.delete(joint,j)))
            exmass=float(p@(~PRES[:,ex[0]-1]&~PRES[:,ex[1]-1]))
            concentration=1+float(np.sum(p*np.log(np.clip(p,1e-15,1))))/np.log(120)
            for scope in SCOPES:
                t=r["variants"][ax][scope];ti=[ORDER_INDEX[s] for s in t["tickets"]]
                assert len(set(ti))==8
                masses=stack[:,i,ti].sum(1)
                groups[ax+"_"+scope].append({"day":k[0],"venue":k[1],"race":k[2],"hit":t["hit"],"paid":t["paid"],
                    "ticket_mass":float(p[ti].sum()),"axis_mass":float(joint[j]),"axis_margin":margin,
                    "exclusion_mass":exmass,"agreement":-float(np.std(masses)),"concentration":float(concentration),
                    "ticket_mass_min":float(min(masses))})
    result={};saved=[]
    for name,rs in groups.items():
        warm=[r for r in rs if r["day"]<"2026-10-01"]
        test=[r for r in rs if r["day"]>="2026-10-01"]
        assert len(warm)==4307 and len(test)==9193
        thresholds={f:np.quantile([r[f] for r in warm],[.25,.5,.75]).tolist() for f in FEATURES}
        def summarize(xs):
            out={"all":metric(xs,len(xs)),"strata":{}}
            for f in FEATURES:
                cuts=thresholds[f]
                bins=[[] for _ in range(4)]
                for r in xs:bins[int(np.searchsorted(cuts,r[f],side="right"))].append(r)
                out["strata"][f]=[metric(b,len(xs)) for b in bins]
            return out
        result[name]={"september_thresholds":thresholds,"october":summarize([r for r in test if r["day"]<"2026-11-01"]),"nov_dec":summarize([r for r in test if r["day"]>="2026-11-01"]),"all":summarize(test)}
        saved.extend(dict(group=name,**r) for r in rs)
    report={"research_only":True,"retrospective":True,"source_n":13500,"evaluation_n":9193,"evaluation_range":["2026-10-01","2026-12-05"],"groups":result,"limitations":["Fixed saved historical ticket sets, no new ticket generation or real wagers. Diagnostic probabilities are equal-weight means of six existing ordered probability models, not the exact X20 or pair model probability. All probability components fitted before September per source audit.","September quantiles fixed before October evaluation, no payout-based threshold optimization. Ties may create uneven or empty bins. October and November-December shown separately; previously inspected cohort, not prospective. Exhibition timestamps not individually verified.","This measures reliability and historical outcome variation, not positive expected value or a recommendation to purchase. No odds, no automatic model promotion. Venue-race and dynamic switching not evaluated in this run."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(saved,f,separators=(",",":"))
    print(json.dumps({"evaluation_n":9193,"groups":list(result),"features":FEATURES},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("rows","axes","independent","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
