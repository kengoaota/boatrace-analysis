"""Stability diagnostics for fixed-size saved-axis research, not a wager recommendation."""
import argparse,collections,json
from pathlib import Path
def read(p):return json.loads(p.read_text())
def ident(x):return x["date"],x["key"]
def metrics(rows,name,remove=0):
    n=int(name.rsplit("_",1)[1]);stake=100*n*len(rows)
    pays=sorted([r["payout"] for r in rows if r["hits"][name]],reverse=True)
    paid=sum(pays);hit=len(pays)
    return {"n":len(rows),"hits":hit,"hit_pct":100*hit/len(rows) if rows else None,"stake":stake,"paid":paid,"roi":100*paid/stake if stake else None,"profit":paid-stake,"max_payout":max(pays,default=0),"top3_payout_share_pct":100*sum(pays[:3])/paid if paid else None,"roi_without_top1_same_stake":100*(paid-sum(pays[:1]))/stake if stake else None,"roi_without_top3_same_stake":100*(paid-sum(pays[:3]))/stake if stake else None}
def main(a):
    old=read(a.old);fresh=read(a.fresh)
    oi={ident(r):r for r in old};fi={ident(r):r for r in fresh}
    assert len(oi)==len(old) and len(fi)==len(fresh)
    conflicts=[list(k) for k in oi.keys()&fi.keys() if oi[k]!=fi[k]]
    missing=[list(k) for k in oi.keys()-fi.keys()]
    new=[r for k,r in fi.items() if k not in oi]
    # Preserve the earlier immutable audit; do not merge contradictory result revisions.
    rows=list(oi.values())+new
    names=sorted(old[0]["hits"])
    pairs=[("saved_24","pair_24"),("saved_12","joint_12"),("saved_8","prob_8"),("saved_8","mixed25_8"),("saved_8","mixed50_8"),("saved_8","value_8"),("saved_8","joint_prob_8")]
    def summary(rs):
        mm={n:metrics(rs,n) for n in names}
        comp={}
        for b,c in pairs:
            x,y=mm[b],mm[c]
            comp[c]={"baseline":b,"hit_delta_pp":y["hit_pct"]-x["hit_pct"] if rs else None,"roi_delta_pp":y["roi"]-x["roi"] if rs else None,"profit_delta":y["profit"]-x["profit"],"both_improved":bool(rs and y["hit_pct"]>x["hit_pct"] and y["roi"]>x["roi"]),"roi_delta_without_top1_same_stake":y["roi_without_top1_same_stake"]-x["roi_without_top1_same_stake"] if rs else None,"roi_delta_without_top3_same_stake":y["roi_without_top3_same_stake"]-x["roi_without_top3_same_stake"] if rs else None}
        return {"metrics":mm,"paired":comp}
    report={"research_only":True,"previous_n":len(old),"additional_n":len(new),"merged_n":len(rows),"conflicting_previous_keys":conflicts,"previous_missing_from_new_snapshot":missing,"previous":summary(old),"additional":summary(new),"all":summary(rows),"daily":{d:summary([r for r in rows if r["date"]==d]) for d in sorted({r["date"] for r in rows})},"venue":{v:summary([r for r in rows if r["key"].split("-")[0]==v]) for v in sorted({r["key"].split("-")[0] for r in rows})},"source_coverage":read(a.coverage)["coverage"],"limitations":["Only normal settled races with saved v2 X20 axes and verified selection-time quotes. Candidate sets are reconstructed; extra rows are not true prospective predictions. Two dates cannot establish weekly stability. Top-payout exclusion is a sensitivity diagnostic with unchanged original hypothetical stake, not a selection rule. No venue filtering, no production changes. Previous audit rows kept unchanged even if later snapshot conflicts."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("previous_n","additional_n","merged_n","conflicting_previous_keys","previous_missing_from_new_snapshot","source_coverage")},ensure_ascii=False))
    print(json.dumps({"additional":report["additional"],"all":report["all"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("old","fresh","coverage","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
