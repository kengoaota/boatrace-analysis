"""Retrospective replay on saved Dec 8-12 predeadline model outputs, never live bets."""
import argparse,collections,csv,itertools,json,re,unicodedata
from datetime import datetime
from pathlib import Path
import numpy as np
from venue_context_learning import metrics,norm,key
ORD=list(itertools.permutations(range(1,7),3))
def stamp(x):
    t=datetime.fromisoformat(x)
    if t.tzinfo is None:raise ValueError("timezone required")
    return t
def main(a):
    prev=json.loads(a.previous.read_text());ctx=json.loads(a.context.read_text())
    names=prev["mixtures"]["t_"]["model_names"]
    assert names==ctx["mixtures"]["t_"]["model_names"] and len(names)==8
    month="2026-12";w=prev["mixtures"]["t_"]["monthly_weights"][month]
    cw=ctx["mixtures"]["t_"]["context_weights"][month]
    wins=collections.defaultdict(set)
    with (a.annual/"payouts.csv").open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not "2026-12-08"<=r["day"]<="2026-12-12" or norm(r["market"])!="3連単":continue
            nums=re.findall("[1-6]",norm(r["combination"]))
            if len(nums)!=3 or len(set(nums))!=3:continue
            try:pay=int(r["yen"].replace(",",""))
            except ValueError:continue
            if pay>0:wins[key(r)].add((tuple(map(int,nums)),pay))
    # Verify archived settlement independently; never infer missing payouts.
    from_archive=0;conflicts=0
    for p in sorted(a.settlement.glob("2026-12-*/x20_settlement.json")):
        d=p.parent.name
        if not "2026-12-08"<=d<="2026-12-12":continue
        for x in json.loads(p.read_text())["races"]:
            if x.get("status")!="settled":continue
            try:
                v,r=map(int,x["key"].split("-"));k=(d,v,r)
                actual=tuple(map(int,x["actual"].split("-")));pay=int(x["trifecta_payout"])
                assert actual in ORD and pay>0
                assert stamp(x["cutoff"])<stamp(x["result_at"])
            except (KeyError,ValueError,TypeError,AssertionError):continue
            pair=(actual,pay)
            if wins[k] and pair not in wins[k]:
                conflicts+=1;wins[k].add(pair)
            elif not wins[k]:
                from_archive+=1;wins[k].add(pair)
    print(json.dumps({"additional_verified_payouts":from_archive,"payout_conflicts":conflicts,"payout_dates":dict(collections.Counter(k[0] for k,v in wins.items() if len(v)==1))}),flush=True)
    rows=[];excluded=collections.Counter()
    for d in sorted(a.live.glob("2026-12-*")):
        if not "2026-12-08"<=d.name<="2026-12-12":continue
        for race in sorted((d/"predictions").glob("*")):
            v,r=map(int,race.name.split("-"));k=(d.name,v,r)
            if len(wins[k])!=1:excluded["unresolved_payout"]+=1;continue
            actual,pay=next(iter(wins[k]))
            valid=[]
            for slot in sorted(race.glob("*")):
                try:
                    records=[json.loads((slot/(name[2:]+".json")).read_text()) for name in names]
                    cutoffs={x["cutoff"] for x in records}
                    assert len(cutoffs)==1
                    cutoff=stamp(next(iter(cutoffs)))
                    assert cutoff.date().isoformat()==d.name
                    for n,x in zip(names,records):
                        assert x["key"]==race.name and x["model"]==n[2:] and x["status"]=="saved"
                        assert x["odds_used"] is False and x["virtual_only"] is True
                        assert stamp(x["calculated_at"])<cutoff
                        assert stamp(x["entry_fetched_at"])<=stamp(x["calculated_at"])
                        if x.get("exhibition_fetched_at"):assert stamp(x["exhibition_fetched_at"])<=stamp(x["calculated_at"])
                    p=np.asarray([x["probabilities"] for x in records],float)
                    assert p.shape==(8,120) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
                    for x,q in zip(records,p):
                        assert tuple(map(int,x["trifecta"].split("-")))==ORD[q.argmax()]
                    valid.append((max(stamp(x["calculated_at"]) for x in records),p))
                except (AssertionError,KeyError,TypeError,ValueError,FileNotFoundError) as exc:
                    excluded["slot_"+type(exc).__name__]+=1
                    if excluded["slot_"+type(exc).__name__]<=2:print("slot validation",d.name,race.name,slot.name,type(exc).__name__,str(exc),flush=True)
                    continue
            if not valid:excluded["no_complete_verified_predeadline_set"]+=1;continue
            p=min(valid,key=lambda x:x[0])[1]
            mean=p.mean(0);e=-(mean*np.log(mean.clip(1e-15))).sum()/np.log(120)
            disagree=np.abs(p-mean).sum(1).mean()
            group=2*int(e>cw["entropy_cut"])+int(disagree>cw["disagreement_cut"])
            old=np.asarray(w["venues"][str(v)]["weights"])@p
            new=np.asarray(cw["groups"][str(group)]["venues"][str(v)]["weights"])@p
            h={}
            for i,name in enumerate(names):
                a0=prev["models"][name]["venues"][str(v)]["frozen_coefficient"]
                a1=ctx["models"][name]["venues"][str(v)]["frozen_coefficient"]
                h[name]=[ORD[q.argmax()]==actual for q in (p[i],(1-a0)*p[i]+a0*old,(1-a1)*p[i]+a1*new)]
            rows.append((d.name,v,pay,h))
    print(json.dumps({"eligible":len(rows),"exclusions":dict(excluded)}),flush=True)
    assert rows,"no comparable archived rows"
    days=np.array([x[0] for x in rows]);venues=np.array([x[1] for x in rows]);paid=np.array([x[2] for x in rows])
    report={"research_only":True,"source_saved_predeadline":True,"replay_not_original_saved_predictions":True,"date_range":["2026-12-08","2026-12-12"],"n":len(rows),"excluded":dict(excluded),"models":{}}
    for name in names:
        h=np.array([x[3][name] for x in rows])
        def compare(mask):return {s:metrics(h[:,i],paid,mask) for i,s in enumerate(("original","venue_mixture","context_mixture"))}
        report["models"][name]={"all":compare(np.ones(len(rows),bool)),"daily":{d:compare(days==d) for d in sorted(set(days))},"venues":{str(v):compare(venues==v) for v in range(1,25)}}
    report["limitations"]=["December 8-12 archived predeadline probabilities are temporally separate from the original probability archive through December 6. New mixtures are retrospective reconstructions, not originally saved predictions. Research design was chosen after historical outcomes existed, so this is not a prospective test.","Frozen December weights used prior-month outcomes only. Original live model implementation and historical training cohorts may differ. Only complete A-H 3-trifecta sets and unique verified payouts; exclusions disclosed; no I-model or 3-trio claims.","No retraining on December 8-12, no production changes, no odds or wagers, no guarantee of returns."]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"n":report["n"],"excluded":report["excluded"],"models":{k:v["all"] for k,v in report["models"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("annual","live","previous","context","settlement","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
