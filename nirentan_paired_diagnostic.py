"""Paired exacta/trifecta diagnostic, stored forecasts only; no prediction recomputation."""
import collections as C
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from nirentan_annual import git, read, obj, strict_k, strict_live, norm, PAIRS, TRIPLES
from nirentan_marginal import blobs, ranked, time
from model import archives

def official_results(refs, dates):
    indices={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs[:2]}
    live=refs[2]
    lp=set(git("ls-tree","-r","--name-only",live,"live").decode().splitlines())
    result={}; rejects=C.Counter()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"official.lzh"
        for day in dates:
            d=dt.date.fromisoformat(day);name=f"raw/{day}/K{d:%y%m%d}.lzh"
            ref=next((r for r in refs[:2] if name in indices[r]),None)
            if ref:
                raw=read(ref,name);m=f"raw/{day}/manifest.json"
                if m in indices[ref]:
                    sha=obj(ref,m).get("files",{}).get("K",{}).get("sha256")
                    if sha and hashlib.sha256(raw).hexdigest()!=sha:raise ValueError("archive checksum "+day)
                p.write_bytes(raw)
                for key,(lanes,pay,_) in archives.results(archives.text(p)).items():
                    two=strict_k(lanes,pay)
                    if not two:rejects["nonstandard"]+=1;continue
                    t=tuple(l for pos in (1,2,3) for l,x in lanes.items() if x[1]==pos)
                    three=pay.get("３連単",{})
                    if len(three)!=1 or t not in TRIPLES or t[:2]!=two[0] or t not in three or three[t]<70:
                        rejects["unverified_trifecta"]+=1;continue
                    result[(day,key)]=(t,two[1],three[t])
            else:
                prefix=f"live/{day}/results/"
                paths=sorted(x for x in lp if x.startswith(prefix) and re.fullmatch(r"\d\d-\d\d\.json",x[len(prefix):]))
                for path in paths:
                    raw=obj(live,path)
                    key=tuple(map(int,Path(path).stem.split("-")))
                    if key!=(int(raw["venue"]),int(raw["race"])):rejects["identity"]+=1;continue
                    two=strict_live(raw)
                    if not two:rejects["nonstandard"]+=1;continue
                    order=[];payout=[]
                    for table in raw.get("tables",[]):
                        if not table or not table[0]:continue
                        title=norm(table[0][0])
                        if title=="着":
                            order=[(norm(r[0]),norm(r[1])) for r in table[1:] if len(r)>=2 and norm(r[0])]
                        if title=="勝式":
                            active=False
                            for row in table[1:]:
                                if len(row)<3:continue
                                if norm(row[0]):active=norm(row[0])=="3連単"
                                if active:
                                    t=tuple(map(int,re.findall("[1-6]",norm(row[1]))))
                                    yen=re.sub("[^0-9]","",norm(row[2]))
                                    if t in TRIPLES and yen:payout.append((t,int(yen)))
                    t=tuple(int(x[1]) for x in sorted(order)[:3])
                    if len(set(payout))!=1 or t not in TRIPLES or t[:2]!=two[0] or payout[0][0]!=t or payout[0][1]<70:
                        rejects["unverified_trifecta"]+=1;continue
                    result[(day,key)]=(t,two[1],payout[0][1])
    return result,dict(rejects)

KS=(1,2,3,4,5,6,8,10,12,20,30)
class Stats:
    def __init__(self):
        self.n=0;self.pos=C.Counter();self.points=C.defaultdict(C.Counter)
    def add(self,t,ordered,pairs,y2,y3):
        self.n+=1;top=ordered[0];pair=pairs[0]
        for i in range(3):self.pos[f"position_{i+1}"]+=int(top[i]==t[i])
        self.pos["first_second_exact"]+=int(top[:2]==t[:2])
        self.pos["first_second_reversed"]+=int(top[:2]==t[:2][::-1])
        self.pos["first_second_unordered"]+=int(set(top[:2])==set(t[:2]))
        self.pos["three_boats_unordered"]+=int(set(top)==set(t))
        self.pos["trifecta_exact"]+=int(top==t)
        self.pos["only_third_wrong"]+=int(top[:2]==t[:2] and top!=t)
        self.pos["first_right_second_wrong"]+=int(top[0]==t[0] and top[1]!=t[1])
        self.pos["first_wrong"]+=int(top[0]!=t[0])
        self.pos["marginal_first"]+=int(pair[0]==t[0])
        self.pos["marginal_second"]+=int(pair[1]==t[1])
        self.pos["marginal_exact"]+=int(pair==t[:2])
        self.pos["marginal_reversed"]+=int(pair==t[:2][::-1])
        self.pos["marginal_changed"]+=int(pair!=top[:2])
        for k in KS:
            ts=ordered[:k];ps={x[:2] for x in ts};ms=set(pairs[:k])
            h3=t in ts;hp=t[:2] in ps;hm=t[:2] in ms
            assert not h3 or hp
            a=self.points[k]
            a.update(trifecta_hits=int(h3),prefix_hits=int(hp),marginal_hits=int(hm),
                prefix_unique=len(ps),prefix_duplicates=k-len(ps),trifecta_paid=y3*int(h3),
                prefix_paid=y2*int(hp),marginal_paid=y2*int(hm),
                third_only_gain=int(hp and not h3),marginal_gains=int(hm and not hp),
                marginal_losses=int(hp and not hm))
    def report(self):
        n=self.n
        if not n:return {"n":0}
        pos={k:dict(hits=v,pct=100*v/n) for k,v in self.pos.items()}
        pos["third_given_first_second_pct"]=100*self.pos["trifecta_exact"]/max(1,self.pos["first_second_exact"])
        result={}
        for k,a in self.points.items():
            x=dict(a)
            for method,points in [("trifecta",k*n),("prefix",a["prefix_unique"]),("marginal",k*n)]:
                h=a[method+"_hits"];paid=a[method+"_paid"];stake=points*100
                x[method]=dict(hits=h,hit_pct=100*h/n,points=points,stake=stake,paid=paid,
                    profit=paid-stake,roi=100*paid/stake)
            x["prefix_average_points"]=a["prefix_unique"]/n
            x["duplicate_pct"]=100*a["prefix_duplicates"]/(k*n)
            x["marginal_vs_trifecta_hit_ratio"]=a["marginal_hits"]/a["trifecta_hits"] if a["trifecta_hits"] else None
            result[str(k)]=x
        return dict(n=n,positions=pos,points=result)

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive","origin/boatrace-live","origin/research-independent-live")]
    paths=[p for p in git("ls-tree","-r","--name-only",refs[-1]).decode().splitlines()
           if re.fullmatch(r"2026-12-\d\d/(?:predictions|x20_predictions)/\d\d-\d\d/\d{4}/[^/]+\.json",p)]
    dates=sorted({p.split("/")[0] for p in paths})
    official,bad_off=official_results(refs,dates)
    best={};bad=C.Counter()
    for path,x in blobs(refs[-1],paths):
        day,kind,key,slot,file=path.split("/")
        if not isinstance(x,dict) or x.get("key")!=key or x.get("status")!="saved":bad["invalid_or_unsaved"]+=1;continue
        cut=time(x.get("cutoff"));calc=time(x.get("calculated_at"))
        if not cut or not calc or calc>=cut or cut.date().isoformat()!=day or cut.strftime("%H%M")!=slot:bad["timestamp"]+=1;continue
        inputs=[time(x.get(k)) for k in ("entry_fetched_at","exhibition_fetched_at","g_calculated_at") if x.get(k)]
        if any(t is None or t>calc for t in inputs):bad["input_timestamp"]+=1;continue
        out=ranked(x)
        if out is None:bad["probability_validation"]+=1;continue
        rkey=tuple(map(int,key.split("-")));rk=(day,rkey)
        if rk not in official:bad["missing_verified_result"]+=1;continue
        pairs,probs=out
        actual_top=tuple(map(int,re.findall("[1-6]",str(x["trifecta"]))))
        ps=x["probabilities"]
        ordered=sorted(TRIPLES,key=lambda t:(-ps[TRIPLES.index(t)],t!=actual_top,t))
        model=str(x.get("model") or file[:-5])
        cohorts=["before_deadline"]+(["10min"] if calc<=cut-dt.timedelta(minutes=10) else [])
        for cohort in cohorts:
            k=(cohort,model,rk)
            if k not in best or calc>best[k][0]:best[k]=(calc,ordered,pairs)
    groups=C.defaultdict(dict)
    for (cohort,model,rk),row in best.items():groups[cohort].setdefault(model,{})[rk]=row
    result=dict(research_only=True,source_sha=refs,dates=dates,source_files=len(paths),
        official_verified=len(official),official_rejected=bad_off,forecast_rejected=dict(bad),cohorts={},
        limitations=["Stored probability order, same forecast and race for both markets; no odds selection.",
            "10min cohort requires calculated_at at least ten minutes before cutoff, not proof of actual public availability.",
            "Normal verified results only, no annual forecast reconstruction.",
            "Prefix conversion has variable unique points; compare marginal with trifecta at equal points."])
    for cohort,models in groups.items():
        common=set.intersection(*(set(r) for r in models.values()))
        out={"common_races":len(common),"models":{}}
        for model,rows in sorted(models.items()):
            a=Stats();b=Stats()
            for rk,(_,ordered,pairs) in rows.items():
                t,y2,y3=official[rk]
                a.add(t,ordered,pairs,y2,y3)
                if rk in common:b.add(t,ordered,pairs,y2,y3)
            out["models"][model]={"all":a.report(),"common":b.report()}
            r=a.report()
            print("PAIRED",cohort,model,json.dumps({"n":r["n"],"positions":r["positions"],"points":{str(k):{x:r["points"][str(k)][x] for x in ("trifecta","prefix","marginal","prefix_average_points","duplicate_pct")} for k in (1,5,10)}},ensure_ascii=False),flush=True)
        result["cohorts"][cohort]=out
        print("COMMON",cohort,len(common),len(models),flush=True)
    Path("nirentan_paired_diagnostic.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("PAIRED_SUMMARY",json.dumps({k:result[k] for k in ("dates","source_files","official_verified","official_rejected","forecast_rejected")}),flush=True)
if __name__=="__main__":main()
