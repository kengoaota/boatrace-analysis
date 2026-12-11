"""Historical axis and fixed point-count factorial audit; no real wagers."""
import argparse,collections,gzip,hashlib,json,math,re,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORD,key,readgz
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import archives
O=list(ORD); A=np.asarray(O)
from itertools import combinations
PAIRS=list(combinations(range(1,7),2))
PAIR_MASK=np.asarray([[set(pair).issubset(o) for pair in PAIRS] for o in O],float)
PAIR_IDS=[np.flatnonzero(PAIR_MASK[:,j]).tolist() for j in range(15)]
PAIR_INDEX={p:i for i,p in enumerate(PAIRS)}
POINTS=(4,6,8,12,24)
METHODS=("逃げ","差し","まくり","まくり差し","抜き","恵まれ")
M={m:i for i,m in enumerate(METHODS)}
def norm(s):return unicodedata.normalize("NFKC",str(s)).strip().replace("捲り","まくり")
def normalize(a):return a/a.sum()
def metric(z):
    n=len(z);hits=sum(h for h,y,s in z);paid=sum(y for h,y,s in z);stake=sum(s for h,y,s in z)
    return dict(n=n,hits=hits,hit_pct=100*hits/n if n else None,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake if stake else None)
def main(a):
    rows=readgz(a.axes);assert len(rows)==len({key(r) for r in rows})==13500
    g=np.load(a.independent,allow_pickle=False);ix={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g["keys"])}
    ps=[]
    for m in MODELS:
        p=g["t_"+m].astype(float);assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        ps.append(p/p.sum(1,keepdims=True))
    mean=np.mean(ps,axis=0)
    geo=np.exp(np.mean(np.log(np.asarray(ps).clip(1e-12)),axis=0));geo/=geo.sum(1,keepdims=True)
    days=np.asarray([str(x[0]) for x in g['keys']]);venues=np.asarray([int(x[1]) for x in g['keys']]);truth=g['truth3t'].astype(int)
    month_fits={}
    wins=collections.defaultdict(set);fin=collections.defaultdict(set);entries=collections.defaultdict(dict);bad=set()
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as db:
        for d,v,r,c,y in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-01-01' AND '2026-12-05' AND market IN ('3連単','３連単') AND yen>0"):
            nums=re.findall("[1-6]",norm(c))
            if len(nums)==len(set(nums))==3:wins[d,int(v),int(r)].add((tuple(map(int,nums)),int(y)))
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:fin[d,int(v),int(r)].add((int(l),int(f)))
            except (ValueError,TypeError):pass
        for d,v,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:
                k=(d,int(v),int(r));l=int(l);reg=int(reg)
                if l in entries[k] and entries[k][l]!=reg:bad.add(k)
                entries[k][l]=reg
            except (ValueError,TypeError):pass
    settled={}
    for k,w in wins.items():
        fs=fin[k]
        if len(w)==1 and len(fs)==6 and {l for l,f in fs}==set(range(1,7)) and {f for l,f in fs}==set(range(1,7)):
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):settled[k]=(o,y)
    labels=collections.defaultdict(set);coverage=collections.Counter();file_days=set()
    for root in (a.archive1,a.archive2):
        for f in sorted((root/"raw").glob("*/K*.lzh")):
            d=f.parent.name
            if not "2026-01-01"<=d<="2026-12-05":continue
            if f.name.upper()!="K"+d[2:].replace("-","")+".LZH":raise ValueError("archive date mismatch")
            mf=f.parent/"manifest.json"
            if mf.exists():
                j=json.loads(mf.read_text())
                expected=j.get("files",{}).get("K",{}).get("sha256")
                if expected and hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise ValueError("archive SHA mismatch")
            file_days.add(d);coverage["archive_files"]+=1
            for (v,r),(lanes,pay,method) in archives.results(archives.text(f)).items():
                k=(d,v,r);method=norm(method)
                if method not in M:coverage["unrecognized_or_missing_method"]+=1;continue
                if k not in settled:coverage["not_normal_db_settlement"]+=1;continue
                o,y=settled[k]
                if set(lanes)!=set(range(1,7)) or {x[1] for x in lanes.values()}!=set(range(1,7)) or tuple(l for l,x in sorted(lanes.items(),key=lambda z:z[1][1])[:3])!=o or pay.get("３連単")!={o:y}:
                    coverage["archive_settlement_mismatch"]+=1;continue
                regs=entries.get(k,{})
                if k in bad or set(regs)!=set(range(1,7)) or any(regs[l]!=lanes[l][0] for l in regs):
                    coverage["entry_identity_mismatch"]+=1;continue
                labels[k].add(method)
    label={k:next(iter(ms)) for k,ms in labels.items() if len(ms)==1}
    coverage["conflicting_labels"]=sum(len(ms)>1 for ms in labels.values());coverage["verified_labels"]=len(label)
    # Technique mix by winner lane, venue, and registered rider. All updates after evaluation day.
    hist=sorted(settled.items());h=0
    nat=collections.Counter();loc=collections.defaultdict(collections.Counter)
    mn=collections.defaultdict(lambda:np.zeros(6));mv=collections.defaultdict(lambda:np.zeros(6));mr=collections.defaultdict(lambda:np.zeros(6))
    on=collections.defaultdict(collections.Counter);ov=collections.defaultdict(collections.Counter)
    all_=collections.defaultdict(list);daily=collections.defaultdict(lambda:collections.defaultdict(list));method_diag=[];counts=collections.Counter()
    for r in sorted(rows,key=key):
        k=key(r);d,v,_=k;o,y=settled[k];i=ix[k];assert tuple(r["actual"])==o and O[int(g["truth3t"][i])]==o
        while h<len(hist) and hist[h][0][0]<d:
            hk,(ho,hy)=hist[h];h+=1;hv=hk[1];l=ho[0]
            if hk[0]>="2026-08-01":nat[ho]+=1;loc[hv][ho]+=1
            if hk not in label:continue
            mi=M[label[hk]];reg=entries[hk][l]
            mn[l][mi]+=1;mv[hv,l][mi]+=1;mr[reg,l][mi]+=1
            on[l,mi][ho]+=1;ov[hv,l,mi][ho]+=1
        assert sum(nat.values())==r["history_n"]
        p=mean[i];month=d[:7]
        if month not in month_fits:
            prior=np.flatnonzero(days<month+"-01")
            assert len(prior)>=1000
            def loss(t):
                z=mean[prior].clip(1e-15)**(1/t);z/=z.sum(1,keepdims=True)
                return -np.log(z[np.arange(len(prior)),truth[prior]].clip(1e-15)).mean()
            temp=min((.65,.8,1.,1.25,1.5,2.),key=loss)
            q=mean[prior].clip(1e-15)**(1/temp);q/=q.sum(1,keepdims=True)
            obs=np.bincount(truth[prior],minlength=120);expected=q.sum(0)
            global_ratio=(obs+30)/(expected+30)
            ratios={}
            for vv in range(1,25):
                mask=venues[prior]==vv
                ob=np.bincount(truth[prior][mask],minlength=120);ex=q[mask].sum(0)
                ratios[vv]=(ob+30*global_ratio)/(ex+30)
            month_fits[month]=(temp,ratios,len(prior))
        temp,ratios,_=month_fits[month]
        venuecal=normalize(p.clip(1e-15)**(1/temp)*ratios[v])
        qproxy=np.zeros(120);qmethod=np.zeros(120);qmethod_rider=np.zeros(120);pm=np.zeros(6);pmr=np.zeros(6);regs=entries.get(k,{})
        for l in range(1,7):
            ids=np.flatnonzero(A[:,0]==l);os=[O[j] for j in ids];mass=p[ids].sum()
            base=normalize(np.array([nat[t]+2*loc[v][t]+1 for t in os],float))
            qproxy[ids]=base*mass
            global_mix=normalize(mn[l]+1)
            venue_mix=normalize(mv[v,l]+50*global_mix)
            rider_mix=normalize(mr[regs.get(l,-1),l]+30*venue_mix) if k not in bad else venue_mix
            pm+=mass*venue_mix;pmr+=mass*rider_mix
            for mi in range(6):
                order_global=normalize(np.array([on[l,mi][t] for t in os],float)+30*base)
                order_venue=normalize(np.array([ov[v,l,mi][t] for t in os],float)+30*order_global)
                qmethod[ids]+=mass*venue_mix[mi]*order_venue
                qmethod_rider[ids]+=mass*rider_mix[mi]*order_venue
        fixed=PAIR_INDEX[tuple(sorted(r["variants"]["full_shrunk"]["axis"]))]
        f=np.array([nat[t]+2*loc[v][t] for t in O],float)
        # Axis choices and order choices independently crossed, with fixed predeclared probabilities.
        scores={
            "joint":p,
            "venue":venuecal,
            "technique":.5*p+.5*qmethod,
            "A":.5*venuecal+.5*qmethod,
            "E":(venuecal+ps[MODELS.index("G_independent_positions")][i]+qmethod)/3,
            "G":normalize((.5*p+.5*qmethod).clip(1e-15)**(1/temp)*ratios[v]),
        }
        axis_choices={"fixed":fixed}
        axis_choices.update({name:int(np.argmax(q@PAIR_MASK)) for name,q in scores.items() if name in ("joint","venue","A","E","G")})
        # Compare identical point counts and identical race coverage, including all payouts.
        actual=int(g["truth3t"][i])
        for axname,j in axis_choices.items():
            ids=PAIR_IDS[j];assert len(ids)==24
            for name,q in {"frequency":f,**scores}.items():
                ranked=sorted(ids,key=lambda j:(-q[j],j))
                for n in POINTS:
                    hit=int(actual in ranked[:n]);z=(hit,hit*y,100*n)
                    tag=f"{axname}|{name}|{n}"
                    all_[tag].append(z);daily[d][tag].append(z)
        if k in label:
            mi=M[label[k]];counts[label[k]]+=1
            method_diag.append((d,mi,pm.tolist(),pmr.tolist()))
    all_metrics={k:metric(z) for k,z in all_.items()}
    assert len(all_metrics)==6*7*len(POINTS) and all(x["n"]==13500 for x in all_metrics.values()) and all_metrics["fixed|frequency|8"]["hits"]==5273 and all_metrics["fixed|joint|8"]["hits"]==5661 and all_metrics["fixed|A|8"]["hits"]==5742
    def diag(rs):
        result={}
        for name,j in (("venue",2),("rider_venue",3)):
            result[name]={"n":len(rs),"accuracy":100*np.mean([np.argmax(r[j])==r[1] for r in rs]) if rs else None,"log_loss":float(np.mean([-math.log(max(r[j][r[1]],1e-15)) for r in rs])) if rs else None}
        return result
    def subset(test):
        z=collections.defaultdict(list)
        for d,gp in daily.items():
            if test(d):
                for n,rs in gp.items():z[n].extend(rs)
        return {k:metric(rs) for k,rs in z.items()}
    assert all_metrics["fixed|venue|8"]["hits"]==5815 and all_metrics["fixed|technique|8"]["paid"]==8691580
    development=subset(lambda d:d<"2026-11-01");holdout=subset(lambda d:d>="2026-11-01")
    selected={};comparisons={}
    for n in POINTS:
        baseline=f"fixed|frequency|{n}";base=development[baseline]
        eligible=[k for k,m in development.items() if k.endswith(f"|{n}") and m["hit_pct"]>base["hit_pct"] and m["roi"]>base["roi"]]
        chosen=max(eligible,key=lambda k:(development[k]["roi"],development[k]["hit_pct"],k)) if eligible else baseline
        selected[str(n)]=chosen
        comparisons[str(n)]={}
        for ref in (baseline,f"fixed|A|{n}",f"fixed|venue|{n}"):
            arr=np.asarray([[len(z[chosen]),sum(h for h,y,s in z[chosen])-sum(h for h,y,s in z[ref]),sum(y for h,y,s in z[chosen])-sum(y for h,y,s in z[ref])] for d,z in sorted(daily.items()) if d>="2026-11-01"],float)
            rng=np.random.default_rng(20261212)
            sims=arr[rng.integers(0,len(arr),(3000,len(arr)))].sum(1)
            comparisons[str(n)][ref]={"hit_delta_ci_pp":np.quantile(100*sims[:,1]/sims[:,0],[.025,.975]).tolist(),"roi_delta_ci_pp":np.quantile(100*sims[:,2]/(100*n*sims[:,0]),[.025,.975]).tolist()}
    report={"research_only":True,"n":13500,"variant_count":len(all_metrics),"point_counts":POINTS,"all":all_metrics,"development":development,"holdout":holdout,"selected_on_development":selected,"paired_day_bootstrap":comparisons,"monthly":{m:subset(lambda d:d.startswith(m)) for m in ("2026-09","2026-10","2026-11","2026-12")},"coverage":dict(coverage),"cohort_verified_method_n":len(method_diag),"selection_rule":"Separate selection at each fixed point count; improve both hit and ROI vs same-count fixed frequency on Sep-Oct, then highest development ROI. No selection using Nov-Dec5.","limitations":["Same previously explored 13500 historical normal settlements, no odds or real wagers. All 210 combinations include identical races; 100 yen hypothetical stake per point. Axis probability maximizes joint top-three pair mass from chosen probability distribution, not an estimated return. The fixed full_shrunk axis is the archived comparator. Model calibration uses earlier months; technique history uses earlier days. November-December is not untouched prospective validation. Multiple comparisons and repeated historical research can inflate apparent improvement. No production changes."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"n":13500,"variants":len(all_metrics),"selected":selected,"selected_holdout":{n:holdout[k] for n,k in selected.items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","independent","db","archive1","archive2","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
