"""Fixed-cohort historical combination audit, prior-day technique and prior-month calibration."""
import argparse,collections,gzip,hashlib,json,math,re,sqlite3,unicodedata
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORD,key,readgz
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import archives
O=list(ORD); A=np.asarray(O)
METHODS=("逃げ","差し","まくり","まくり差し","抜き","恵まれ")
M={m:i for i,m in enumerate(METHODS)}
def norm(s):return unicodedata.normalize("NFKC",str(s)).strip().replace("捲り","まくり")
def normalize(a):return a/a.sum()
def metric(z):
    n=len(z);hits=sum(h for h,y in z);paid=sum(y for h,y in z);stake=800*n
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
        ax=set(r["variants"]["full_shrunk"]["axis"]);ids=[j for j,t in enumerate(O) if ax.issubset(t)];assert len(ids)==24
        f=np.array([nat[t]+2*loc[v][t] for t in O],float)
        alternatives={"frequency":f,"joint_probability":p,"winner_conditional_proxy":.5*p+.5*qproxy,"technique_venue":.5*p+.5*qmethod,"technique_rider_venue":.5*p+.5*qmethod_rider}
        alternatives.update({
            "independent_positions":ps[MODELS.index("G_independent_positions")][i],
            "geometric_consensus":geo[i],
            "venue_calibration":venuecal,
            "combined_venue_technique":.5*venuecal+.5*qmethod,
            "combined_venue_geo":.5*venuecal+.5*geo[i],
            "combined_venue_independent":.5*venuecal+.5*ps[MODELS.index("G_independent_positions")][i],
            "combined_venue_geo_technique":(venuecal+geo[i]+qmethod)/3,
            "combined_venue_independent_technique":(venuecal+ps[MODELS.index("G_independent_positions")][i]+qmethod)/3,
            "combined_all_four":(venuecal+geo[i]+ps[MODELS.index("G_independent_positions")][i]+qmethod)/4,
            "combined_venue_then_technique":normalize((.5*p+.5*qmethod).clip(1e-15)**(1/temp)*ratios[v]),
        })
        fr=sorted(ids,key=lambda j:(-f[j],j));pr=sorted(ids,key=lambda j:(-p[j],j))
        fused=np.zeros(120);fused[fr]=np.arange(24,0,-1);fused[pr]+=np.arange(24,0,-1)
        alternatives["frequency_probability_fusion"]=fused
        vr=sorted(ids,key=lambda j:(-venuecal[j],j))
        fused2=np.zeros(120);fused2[fr]=np.arange(24,0,-1);fused2[vr]+=np.arange(24,0,-1)
        alternatives["frequency_venue_fusion"]=fused2
        for name,q in alternatives.items():
            ts=sorted(ids,key=lambda j:(-q[j],j))[:8];hit=int(o in [O[j] for j in ts]);z=(hit,hit*y)
            all_[name].append(z);daily[d][name].append(z)
        if k in label:
            mi=M[label[k]];counts[label[k]]+=1
            method_diag.append((d,mi,pm.tolist(),pmr.tolist()))
    all_metrics={k:metric(z) for k,z in all_.items()}
    assert all(x["n"]==13500 for x in all_metrics.values()) and all_metrics["frequency"]["hits"]==5273 and all_metrics["joint_probability"]["hits"]==5661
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
    assert all_metrics["venue_calibration"]["hits"]==5815 and all_metrics["technique_venue"]["paid"]==8691580
    development=subset(lambda d:d<"2026-11-01");holdout=subset(lambda d:d>="2026-11-01")
    base=development["frequency"]
    eligible=[n for n,m in development.items() if n.startswith("combined_") and m["hit_pct"]>base["hit_pct"] and m["roi"]>base["roi"]]
    selected=max(eligible,key=lambda n:(development[n]["roi"],development[n]["hit_pct"],n)) if eligible else "frequency"
    # Paired day-block bootstrap on the fixed later subset, for chosen rule vs two comparators.
    comparisons={}
    for ref in ("frequency","venue_calibration"):
        arr=np.asarray([[len(z[selected]),sum(h for h,y in z[selected])-sum(h for h,y in z[ref]),sum(y for h,y in z[selected])-sum(y for h,y in z[ref])] for d,z in sorted(daily.items()) if d>="2026-11-01"],float)
        rng=np.random.default_rng(20261212)
        sims=arr[rng.integers(0,len(arr),(3000,len(arr)))].sum(1)
        comparisons[ref]={"hit_delta_ci_pp":np.quantile(100*sims[:,1]/sims[:,0],[.025,.975]).tolist(),"roi_delta_ci_pp":np.quantile(100*sims[:,2]/(800*sims[:,0]),[.025,.975]).tolist()}
    report={"development":development,"selected_on_development":selected,"selection_rule":"Combined alternatives only; both hit and ROI above frequency baseline on Sep-Oct; highest development ROI then hit. If none, frequency. Evaluation on Nov-Dec5; no later selection.","paired_day_bootstrap":comparisons,"monthly_calibration":{m:{"temperature":t,"prior_n":n} for m,(t,r,n) in month_fits.items()},"research_only":True,"n":13500,"coverage":dict(coverage),"archive_days":len(file_days),"cohort_verified_method_n":len(method_diag),"method_counts":dict(counts),"method_prediction":diag(method_diag),"method_prediction_holdout":diag([r for r in method_diag if r[0]>="2026-11-01"]),"all":all_metrics,"holdout":subset(lambda d:d>="2026-11-01"),"monthly":{m:subset(lambda d:d.startswith(m)) for m in ("2026-09","2026-10","2026-11","2026-12")},"limitations":["Official recorded winning technique only after settlement; never uses the current race's observed technique or result for predictions. All technique and conditional-order histories use strictly earlier dates. Same 13500 retrospective normal settlements, no actual wagers or production change. Conditional historical technique mixture is not a physics simulation of start or turn dynamics. Missing or conflicting labels excluded only from technique classification metrics, not basket comparison. Existing archive probabilities reused; historical exhibition timing not individually verified. November-December is a previously explored chronological subset, not prospective or untouched validation. Fixed mixture weights and development-only selection do not eliminate historical research selection bias."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="monthly"},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","independent","db","archive1","archive2","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
