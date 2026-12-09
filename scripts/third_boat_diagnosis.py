"""Research only: chronological third-boat and first-position diagnosis on immutable OOF rows.
No odds, no live changes, no exclusions of difficult races within the common cohort.
"""
import argparse, collections, gzip, itertools, json, hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

A="A_refit_current14"
MODELS=("A_refit_current14","B_refit_skill_course","C_refit_exhibition","D_refit_equipment","E_refit_venue","F_refit_recent_form","G_refit_independent_positions","H_refit_ensemble","I_refit_direct_trio","X_context_consensus_refit")
LANES=tuple(range(1,7))

def rate(x,n): return round(100*x/n,4) if n else None
def features(rows,lane,anchors=()):
    votes=[int(lane in rows[m]["trio"]) for m in MODELS]
    pos=[int(rows[m].get("trifecta",[0,0,0])[p]==lane) for m in MODELS if m!="I_refit_direct_trio" for p in range(3)]
    venue=int(rows[A]["key"][1])
    base=list(rows[A]["trio"])
    return [*votes,*pos,sum(votes),*map(lambda z:int(lane==z),LANES),
            *[int(venue==v) for v in range(1,25)],
            *[int(z in anchors) for z in LANES],
            int(lane in base),len(anchors),
            *[sum(int(lane in rows[m]["trio"] and z in rows[m]["trio"]) for m in MODELS) if z in anchors else 0 for z in LANES]]

def anchors_for(rows):
    trio=rows[A]["trio"]
    return tuple(sorted(trio,key=lambda l:(-sum(l in rows[m]["trio"] for m in MODELS),l))[:2])

def fit(X,y):
    if len(set(y))<2: raise ValueError("degenerate training target")
    return LogisticRegression(C=.5,max_iter=300,solver="lbfgs").fit(np.array(X,dtype=np.float32),np.array(y))

def new_stats(): return collections.Counter()
def tally(s,pred,actual,anchors):
    n=len(set(pred)&set(actual));s["n"]+=1;s["overlap_"+str(n)]+=1
    s["exact"]+=n==3;s["two_plus"]+=n>=2
    if anchors:
        ok=set(anchors)<=set(actual);s["pair_correct"]+=ok
        s["third_correct_given_pair"]+=ok and n==3

def summary(s):
    n=s["n"]
    return dict(n=n,exact=s["exact"],exact_pct=rate(s["exact"],n),
                two_plus_pct=rate(s["two_plus"],n),overlap={str(i):s["overlap_"+str(i)] for i in range(4)},
                pair_correct=s["pair_correct"],third_given_pair_pct=rate(s["third_correct_given_pair"],s["pair_correct"]))

def main():
    p=argparse.ArgumentParser();p.add_argument("rows",type=Path);p.add_argument("report",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    source=json.loads(a.report.read_text());groups=collections.defaultdict(dict)
    with gzip.open(a.rows,"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line);m=r["model"]
            if m not in MODELS:continue
            k=tuple(r["key"]); assert m not in groups[k]
            groups[k][m]=r
    months=collections.defaultdict(list); missing=0; unverified=0
    for k,rows in sorted(groups.items()):
        if set(rows)!=set(MODELS):missing+=1;continue
        truth=tuple(rows[A]["actual"])
        assert len(truth)==3 and len(set(truth))==3
        assert all(tuple(r["actual"])==truth for r in rows.values())
        assert all(len(r["trio"])==3 and len(set(r["trio"]))==3 and set(r["trio"])<=set(LANES) for r in rows.values())
        if not all(r["settlement_verified"] for r in rows.values()):unverified+=1;continue
        months[str(k[0])[:7]].append((k,rows,truth))
    assert sum(map(len,months.values()))==source["models"][A]["all"]["settled_n"],"common cohort discrepancy"
    diag=collections.defaultdict(collections.Counter);errors=collections.Counter()
    for month,items in sorted(months.items()):
        for k,rows,actual in items:
            ar=rows[A];pred=ar["trio"];ap=anchors_for(rows)
            for scope in ("all","venue:"+str(k[1]),"month:"+month):
                d=diag[scope];tally(d,pred,actual,ap)
                first=int(ar["trifecta"][0]);d["first_correct"]+=first==actual[0];d["first_lane1"]+=first==1;d["actual_lane1"]+=actual[0]==1
                if first==1 and actual[0]!=1:d["first_lane1_wrong"]+=1
                if len(set(pred)&set(actual))==2:
                    miss=next(iter(set(actual)-set(pred)));extra=next(iter(set(pred)-set(actual)))
                    d["missed_lane_"+str(miss)]+=1;d["extra_lane_"+str(extra)]+=1
                    d["missed_actual_position_"+str(actual.index(miss)+1)]+=1
                    if scope=="all":errors[(miss,extra,actual.index(miss)+1)]+=1
    # Only previous months may train the candidate membership and conditional-third models.
    X=[];Y=[];CX=[];CY=[];records=[];overall=collections.defaultdict(new_stats);pervenue=collections.defaultdict(lambda:collections.defaultdict(new_stats))
    for month,items in sorted(months.items()):
        trained=bool(X and CX)
        if trained:
            full=fit(X,Y);conditional=fit(CX,CY)
            F=np.array([features(rows,l) for _,rows,_ in items for l in LANES],dtype=np.float32)
            C=np.array([features(rows,l,anchors_for(rows)) for _,rows,_ in items for l in LANES],dtype=np.float32)
            fp=full.predict_proba(F)[:,1].reshape(-1,6);cp=conditional.predict_proba(C)[:,1].reshape(-1,6)
            stats=collections.defaultdict(new_stats)
            for i,(k,rows,actual) in enumerate(items):
                anchors=anchors_for(rows)
                # Always predict exactly three boats for every race.
                third=max((l for l in LANES if l not in anchors),key=lambda l:(cp[i,l-1],-l))
                fulltrio=sorted(LANES,key=lambda l:(-fp[i,l-1],l))[:3]
                vote=sorted(LANES,key=lambda l:(-sum(l in rows[m]["trio"] for m in MODELS),l))[:3]
                options={"A":rows[A]["trio"],"consensus":vote,"conditional_third":[*anchors,third],"membership_refit":fulltrio}
                for name,pred in options.items():
                    pair=anchors if name in ("A","conditional_third") else ()
                    for s in (overall[name],stats[name],pervenue[str(k[1])][name]):tally(s,pred,actual,pair)
            records.append({"month":month,"training_races":len(Y)//6,"conditional_training_races":len(CY)//4,"test_n":len(items),"models":{n:summary(s) for n,s in stats.items()}})
        # Append only after testing the complete month; no lookahead across the boundary.
        for k,rows,actual in items:
            anchors=anchors_for(rows)
            for l in LANES:
                X.append(features(rows,l));Y.append(int(l in actual))
                if set(anchors)<=set(actual) and l not in anchors:
                    CX.append(features(rows,l,anchors));CY.append(int(l in actual))
    assert len({s["n"] for s in overall.values()})==1
    result={"research_only":True,"source_run":"48350617094-1","source_target_n":source["target_n"],"diagnostic_n":sum(map(len,months.values())),"missing_model_rows":missing,"unverified_excluded_from_scoring":unverified,
            "diagnosis":{k:{**summary(s),"first_accuracy_pct":rate(s["first_correct"],s["n"]),"first_lane1_pct":rate(s["first_lane1"],s["n"]),"actual_lane1_pct":rate(s["actual_lane1"],s["n"]),"counts":dict(s)} for k,s in diag.items()},
            "top_miss_extra_position":[{"miss":k[0],"extra":k[1],"actual_position":k[2],"n":v} for k,v in errors.most_common(25)],
            "walk_forward":records,"comparison":{k:summary(v) for k,v in overall.items()},"by_venue":{v:{k:summary(s) for k,s in x.items()} for v,x in pervenue.items()},
            "limitations":["First month used for training only; all candidate comparisons use identical subsequent race cohort.","Input predictions are historical monthly refits, not frozen live forecasts.","No odds or payout-based model selection; returns not measured because the derived rows do not store every actual payout.","No direct causal claims about player ability, motors or exhibition; a separate feature-level study is needed.","No production activation."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("diagnostic_n","missing_model_rows","unverified_excluded_from_scoring","comparison","limitations")},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
