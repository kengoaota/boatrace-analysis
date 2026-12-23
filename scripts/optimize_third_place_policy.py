#!/usr/bin/env python3
"""Evaluate accuracy-first policies for the independent exact-third model."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def races(report, end_day=None):
    out=[]
    for day in report.get("days",[]):
        if end_day and day["date"]>end_day:
            continue
        for race in day.get("races",[]):
            if race.get("status")!="evaluated":
                continue
            ranked=[int(x) for x in (race.get("ranked_boats") or [])]
            probs={int(k):float(v) for k,v in (race.get("probabilities") or {}).items()}
            if race.get("actual_third") in range(1,7) and len(ranked)==6:
                out.append({"date":day["date"],"actual":race["actual_third"],
                            "ranked":ranked,"probs":probs,
                            "p1":probs.get(ranked[0],0.0),
                            "margin":probs.get(ranked[0],0.0)-probs.get(ranked[1],0.0),
                            "decision":race.get("decision"),
                            "history_rows":max((v.get("history_rows",0) for v in (race.get("history_evidence") or {}).values()),default=0)})
    return out


def metric(rows, selector):
    if not rows:
        return {"races":0,"hits":0,"hit_rate_pct":None,"avg_picks":None}
    hits=sum(int(actual in selector(row)) for row in rows for actual in [row["actual"]])
    picks=sum(len(selector(row)) for row in rows)
    return {"races":len(rows),"hits":hits,"hit_rate_pct":round(100*hits/len(rows),2),"avg_picks":round(picks/len(rows),3)}


def base_policies(rows):
    return {
        "top1":metric(rows,lambda r:r["ranked"][:1]),
        "top2":metric(rows,lambda r:r["ranked"][:2]),
        "top3":metric(rows,lambda r:r["ranked"][:3]),
        "watch_top1":metric([r for r in rows if r["decision"]=="watch"],lambda r:r["ranked"][:1]),
        "watch_top2":metric([r for r in rows if r["decision"]=="watch"],lambda r:r["ranked"][:2]),
    }


def hybrid(rows, threshold, margin):
    def pick(r):
        return r["ranked"][:1] if r["p1"]>=threshold and r["margin"]>=margin else r["ranked"][:2]
    return metric(rows,pick)


def search(train):
    candidates=[]
    for threshold in [round(x/100,2) for x in range(20,46,2)]:
        for margin in [round(x/100,2) for x in range(0,16,2)]:
            m=hybrid(train,threshold,margin)
            if m["avg_picks"]<=1.65 and m["races"]>=100:
                candidates.append({"threshold":threshold,"margin":margin,**m})
    return sorted(candidates,key=lambda x:(x["hit_rate_pct"],-x["avg_picks"]),reverse=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    report=load(args.input)
    formal=races(report)
    train=[r for r in formal if r["date"]<="2026-12-18"]
    test=[r for r in formal if r["date"]>="2026-12-19"]
    grid=search(train)
    selected=grid[0] if grid else {"threshold":0.3,"margin":0.04}
    payload={
        "model":"exact-third-independent-v1-policy-search",
        "source_report":args.input,
        "selection_rule":"train through 2026-12-18; test on 2026-12-19 onward; no test data used for selection",
        "formal_races":len(formal),
        "base":base_policies(formal),
        "train":base_policies(train),
        "test":base_policies(test),
        "hybrid_selected":{
            "threshold":selected["threshold"],"margin":selected["margin"],
            "train":hybrid(train,selected["threshold"],selected["margin"]),
            "test":hybrid(test,selected["threshold"],selected["margin"]),
            "all_formal":hybrid(formal,selected["threshold"],selected["margin"]),
        },
        "top_grid_train":grid[:20],
        "recommendation":{
            "format":"3着候補を1艇または2艇で表示",
            "rule":f"top1確率>={selected['threshold']:.2f} かつ top1-top2差>={selected['margin']:.2f} の時は1艇、それ以外は上位2艇",
            "production_status":"research_only",
        },
    }
    Path(args.output).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"formal":len(formal),"base":payload["base"],"selected":payload["hybrid_selected"]},ensure_ascii=False))


if __name__=="__main__":
    main()
