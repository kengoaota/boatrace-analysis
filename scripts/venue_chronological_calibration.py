"""Historical venue calibration and fixed-method comparison; research only."""
import argparse,collections,gzip,itertools,json
from pathlib import Path
import numpy as np
ALPHAS=np.array([.75,.875,1.,1.05,1.125,1.2,1.35,1.5])
def load(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def scores(p,y):
    i=np.arange(len(y));return {"n":len(y),"log_loss":float(-np.log(p[i,y].clip(1e-15)).mean()) if len(y) else None,"brier":float((1-2*p[i,y]+(p*p).sum(1)).mean()) if len(y) else None,"top1_hit_pct":float(100*(p.argmax(1)==y).mean()) if len(y) else None}
def transform(p,a):
    z=np.power(p.clip(1e-15),a);return z/z.sum(1,keepdims=True)
def calibration(p,y,days,venues):
    q=p.copy();g=p.copy();eligible=np.zeros(len(y),bool);params={}
    # Every target month is evaluated with only preceding months, never its own outcomes.
    for m in sorted(set(d[:7] for d in days)):
        tr=days<m+"-01";te=np.char.startswith(days,m)
        if tr.sum()<500:continue
        losses=np.stack([-np.log(transform(p[tr],a)[np.arange(tr.sum()),y[tr]].clip(1e-15)) for a in ALPHAS],axis=1)
        glob=int(np.argmin(losses.mean(0)));g[te]=transform(p[te],ALPHAS[glob]);eligible|=te
        rec={}
        for v in range(1,25):
            fit=venues[tr]==v;test=te&(venues==v);n=int(fit.sum())
            # Shrink local empirical loss toward the national objective; no ROI tuning.
            loc=int(np.argmin((losses[fit].sum(0)+200*losses.mean(0))/(n+200))) if n>=100 else glob
            q[test]=transform(p[test],ALPHAS[loc]);rec[str(v)]={"prior_n":n,"alpha":float(ALPHAS[loc])}
        params[m]={"national_alpha":float(ALPHAS[glob]),"venues":rec}
    def compare(mask):
        return {"original":scores(p[mask],y[mask]),"national_calibration":scores(g[mask],y[mask]),"venue_calibration":scores(q[mask],y[mask])}
    return {"overall":compare(eligible),"monthly":{m:compare(eligible&np.char.startswith(days,m)) for m in params},"venues":{str(v):compare(eligible&(venues==v)) for v in range(1,25)},"parameters":params}
def fixed_metric(rows,point):
    n=len(rows);paid=sum(r["paid"] for r in rows);hits=sum(r["hit"] for r in rows);stake=n*point*100
    return {"n":n,"hit_pct":100*hits/n if n else None,"roi":100*paid/stake if stake else None,"profit":paid-stake}
def main(a):
    z=np.load(a.prob,allow_pickle=False);keys=z["keys"];days=keys[:,0].astype(str);venues=keys[:,1].astype(int)
    assert len(keys)==24078 and len(set(map(tuple,keys)))==len(keys)
    assert min(days)>="2026-07-01"
    report={"research_only":True,"probability_range":[str(min(days)),str(max(days))],"probability_n":len(keys),"models":{}}
    for name in sorted(z.files):
        if not (name.startswith("t_") or name.startswith("f_")):continue
        y=z["truth3t" if name.startswith("t_") else "truth3f"].astype(int)
        p=z[name].astype(float)
        assert p.shape==(len(keys),120 if name.startswith("t_") else 20) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        p/=p.sum(1,keepdims=True)
        report["models"][name]=calibration(p,y,days,venues)
    rows=load(a.fixed);assert len(rows)==13500
    report["fixed_scope"]={}
    for ax in ("baseline","full_shrunk"):
        for scope in ("12_to_8","24_to_8"):
            name=ax+"_"+scope
            report["fixed_scope"][name]={"overall":fixed_metric([r["variants"][ax][scope] for r in rows],8),"venues":{str(v):fixed_metric([r["variants"][ax][scope] for r in rows if int(r["venue"])==v],8) for v in range(1,25)}}
    odds=load(a.odds);report["odds_matched"]={}
    for name,rs in odds.items():
        assert len(rs)==2569
        report["odds_matched"][name]={"overall":fixed_metric(rs,8),"venues":{str(v):{"all":fixed_metric([r for r in rs if int(r["venue"])==v],8),"timestamp_only":fixed_metric([r for r in rs if int(r["venue"])==v and r["source"].endswith("_timestamp")],8)} for v in range(1,25)}}
    report["annual_reference"]=json.loads(a.annual.read_text())["overall"]
    report["limitations"]=["Probability archive has July onward test rows; January-June were used in source model training and cannot be claimed as out-of-sample. Historical exhibition timing is not individually proven.","Venue calibration is an offline predictive accuracy experiment, not a wager selection or automated production policy; positive historical returns do not establish profitability.","Fixed-scope return metrics use existing frozen retrospective results only, no ticket or return optimization. Odds cohort is incomplete and kept separate; source-relative labels not exact timestamps.","Only archived independent probability methods and four fixed-axis variants included; five live production modes and other research models not all available in comparable historical form. No production changes."]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"probability_n":report["probability_n"],"models":{k:v["overall"] for k,v in report["models"].items()},"fixed_scope":{k:v["overall"] for k,v in report["fixed_scope"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prob","fixed","odds","annual","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
