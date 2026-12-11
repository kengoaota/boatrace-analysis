"""Seven remaining historical research diagnostics. Fixed cohort, prior-date labels only."""
import argparse,collections,gzip,itertools,json,re,sqlite3,unicodedata,math
from pathlib import Path
import numpy as np
from axis_confidence_replay import MODELS,ORD,key,readgz
ORD=np.asarray(ORD); O=[tuple(x) for x in ORD.tolist()]
PRESENT=(ORD[:,:,None]==np.arange(1,7)).any(1)
PAIRS=list(itertools.combinations(range(1,7),2))
PAIR=np.stack([PRESENT[:,l-1]&PRESENT[:,m-1] for l,m in PAIRS],axis=1)
ABS=np.stack([~PRESENT[:,l-1]&~PRESENT[:,m-1] for l,m in PAIRS],axis=1)
def norm(s):return unicodedata.normalize("NFKC",str(s)).strip()
def normalize(p):return p/np.sum(p,axis=-1,keepdims=True)
def rank(p,ids):return sorted(ids,key=lambda i:(-float(p[i]),i))
def metric(rows):
    n=len(rows);stake=sum(r[0] for r in rows);hits=sum(r[1] for r in rows);paid=sum(r[2] for r in rows)
    return dict(n=n,hits=hits,hit_pct=100*hits/n if n else None,stake=stake,paid=paid,profit=paid-stake,roi=100*paid/stake if stake else None)
def main(a):
    axes=readgz(a.axes);assert len(axes)==len({key(r) for r in axes})==13500
    g=np.load(a.independent,allow_pickle=False)
    keys=[(str(d),int(v),int(r)) for d,v,r in g["keys"]];ix={k:i for i,k in enumerate(keys)}
    assert len(ix)==len(keys)
    days=np.asarray([k[0] for k in keys]);venues=np.asarray([k[1] for k in keys])
    truth=g["truth3t"].astype(int);assert np.all((truth>=0)&(truth<120))
    stack=[]
    for m in MODELS:
        p=g["t_"+m].astype(float)
        assert p.shape==(len(ix),120) and np.isfinite(p).all() and (p>=0).all() and (p.sum(1)>0).all()
        stack.append(normalize(p))
    stack=np.asarray(stack);mean=stack.mean(0)
    geo=normalize(np.exp(np.mean(np.log(stack.clip(1e-12)),axis=0)))
    wins=collections.defaultdict(set);fin=collections.defaultdict(set);entries=collections.defaultdict(dict);bad=set();methods={};method_source=[]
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
        # Inspect actual schema; never infer a winning technique from finish order.
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",table):continue
            cols={c[1] for c in db.execute(f'PRAGMA table_info("{table}")')}
            if not {"day","venue","race"}<=cols:continue
            for col in sorted(cols&{"kimarite","winning_method","winning_technique","win_method","決まり手"}):
                method_source.append([table,col])
                for d,v,r,x in db.execute(f'SELECT DISTINCT day,venue,race,"{col}" FROM "{table}" WHERE day BETWEEN \'2026-01-01\' AND \'2026-12-05\''):
                    m=norm(x)
                    if m in ("逃げ","差し","まくり","まくり差し","抜き","恵まれ"):
                        methods.setdefault((d,int(v),int(r)),set()).add(m)
    settled={}
    for k,w in wins.items():
        fs=fin[k]
        if len(w)==1 and len(fs)==6 and {l for l,f in fs}==set(range(1,7)) and {f for l,f in fs}==set(range(1,7)):
            o,y=next(iter(w))
            if o==tuple(l for l,f in sorted(fs,key=lambda x:x[1])[:3]):settled[k]=(o,y)
    # Only verified prior-day normal outcomes; no same-day update.
    hist=sorted(settled.items());h=0;nat=collections.Counter();loc=collections.defaultdict(collections.Counter)
    rider_pairs=collections.defaultdict(lambda:[0,0]);rider_course=collections.defaultdict(lambda:[0,0]);tactics=collections.defaultdict(collections.Counter)
    groups=collections.defaultdict(lambda:collections.defaultdict(list));diag=collections.defaultdict(list)
    methods_count=0;id_count=0;month_fits={};agreement_cuts={}
    for r in sorted(axes,key=key):
        k=key(r);d,v,_=k;i=ix[k];o,y=settled[k];assert tuple(r["actual"])==o and O[truth[i]]==o
        while h<len(hist) and hist[h][0][0]<d:
            hk,(ho,hy)=hist[h];hv=hk[1];h+=1
            if hk[0]>="2026-08-01":nat[ho]+=1;loc[hv][ho]+=1
            regs=entries.get(hk,{})
            if hk not in bad and set(regs)==set(range(1,7)) and len(set(regs.values()))==6:
                for l,m in PAIRS:
                    z=rider_pairs[tuple(sorted((regs[l],regs[m])))];z[0]+=1;z[1]+=int(l in ho and m in ho)
                    z=rider_course[(regs[l],regs[m],l,m)];z[0]+=1;z[1]+=int(l in ho and m in ho)
            ms=methods.get(hk,set())
            if len(ms)==1:tactics[(hv,ho[0],next(iter(ms)))][ho]+=1;methods_count+=1
        assert sum(nat.values())==r["history_n"]
        p=mean[i];month=d[:7]
        if month not in month_fits:
            prior=np.flatnonzero(days<month+"-01")
            # Temperature selected by log-loss only, not payout, from earlier archive dates.
            candidates=(.65,.8,1.,1.25,1.5,2.)
            def loss(t):
                z=normalize(mean[prior].clip(1e-15)**(1/t))
                return -np.log(z[np.arange(len(prior)),truth[prior]].clip(1e-15)).mean()
            temp=min(candidates,key=loss) if len(prior)>=1000 else 1.
            q=normalize(mean[prior].clip(1e-15)**(1/temp))
            obs=np.bincount(truth[prior],minlength=120);expected=q.sum(0)
            global_ratio=(obs+30)/(expected+30)
            ratios={}
            for vv in range(1,25):
                mask=venues[prior]==vv
                ex=q[mask].sum(0);ob=np.bincount(truth[prior][mask],minlength=120)
                ratios[vv]=(ob+30*global_ratio)/(ex+30)
            month_fits[month]=(temp,global_ratio,ratios,len(prior))
        temp,gr,vr,nprior=month_fits[month]
        cal=normalize(p.clip(1e-15)**(1/temp));venuecal=normalize(cal*vr[v])
        axis=set(r["variants"]["full_shrunk"]["axis"])
        ids=[j for j,t in enumerate(O) if axis.issubset(t)];assert len(ids)==24
        f=np.asarray([nat[t]+2*loc[v][t] for t in O],float);fr=rank(f,ids)
        def record(name,ts):
            ts=list(ts);assert len(ts)==len(set(ts)) and len(ts)>0
            hit=int(truth[i] in ts);groups[d][name].append((100*len(ts),hit,y*hit))
            return hit
        for n in (1,4,6,8,12,24):
            record("point_count_frequency_"+str(n),fr[:n])
            record("point_count_probability_"+str(n),rank(p,ids)[:n])
        for name,q in (("raw",p),("temperature",cal),("venue_calibrated",venuecal),("geometric_consensus",geo[i])):
            ts=rank(q,ids)[:8];hit=record("calibration_"+name,ts)
            diag[name].append((d,float(q[ts].sum()),hit,float(-math.log(max(q[truth[i]],1e-15)))))
        # Agreement strata: fixed probability dispersion; no races discarded from overall.
        ts=rank(p,ids)[:8];masses=stack[:,i,ts].sum(1);disp=float(np.std(masses))
        diag["agreement"].append((d,disp,int(truth[i] in ts),y*int(truth[i] in ts)))
        # Conditional race development proxy: predicted winner distribution with prior-day venue order conditional.
        cond=np.zeros(120)
        for l in range(1,7):
            mask=ORD[:,0]==l
            pri=np.array([nat[t]+2*loc[v][t]+1 for t in O],float)[mask]
            cond[mask]=normalize(pri)*p[mask].sum()
        record("scenario_winner_conditional_proxy",rank(normalize(.5*p+.5*cond),ids)[:8])
        # Real technique available only if explicit historical labels were stored.
        if methods_count:
            tq=np.zeros(120)
            for l in range(1,7):
                mask=ORD[:,0]==l;ts=[t for t in O if t[0]==l]
                histcounts=np.array([sum(tactics[v,l,m][t] for m in ("逃げ","差し","まくり","まくり差し","抜き","恵まれ")) for t in ts],float)
                tq[mask]=normalize(histcounts+10*normalize(cond[mask]+1e-15))*p[mask].sum()
            record("scenario_label_history",rank(normalize(.5*p+.5*tq),ids)[:8])
        # Joint exclusion versus marginal exclusion, identical 24 ordered permutations of remaining four.
        marginal=sorted(range(1,7),key=lambda l:(-float(p@(~PRESENT[:,l-1])),l))[:2]
        joint=PAIRS[int(np.argmax(p@ABS))]
        for name,ex in (("marginal",marginal),("joint",joint)):
            allowed=[j for j,t in enumerate(O) if not set(ex).intersection(t)];assert len(allowed)==24
            record("exclusion_"+name+"_24",allowed)
        # Rider pair comparison: regularized prior co-top3 rates and course-specific overlap.
        regs=entries.get(k,{})
        pairp=p@PAIR;adjust=pairp.copy()
        if k not in bad and set(regs)==set(range(1,7)) and len(set(regs.values()))==6:
            id_count+=1
            for j,(l,m) in enumerate(PAIRS):
                n,z=rider_pairs[tuple(sorted((regs[l],regs[m])))];nc,zc=rider_course[regs[l],regs[m],l,m]
                globalp=(z+30*pairp[j])/(n+30)
                adjust[j]=(zc+50*globalp)/(nc+50)
        for name,score in (("raw",pairp),("history_course_shrunk",adjust)):
            pair=PAIRS[int(np.argmax(score))]
            ids2=[j for j,t in enumerate(O) if set(pair).issubset(t)]
            record("pair_"+name+"_24",ids2)
            record("pair_"+name+"_8",rank(p,ids2)[:8])
    def summarize(ds):
        merged=collections.defaultdict(list)
        for d in ds:
            for name,rs in groups[d].items():merged[name].extend(rs)
        return {n:metric(rs) for n,rs in merged.items()}
    overall=summarize(groups);hold=summarize([d for d in groups if d>="2026-11-01"])
    assert overall["point_count_frequency_8"]["hits"]==5273
    assert all(v["n"]==13500 for k,v in overall.items() if k!="scenario_label_history")
    def reliability(rs):
        bins=[[] for _ in range(10)]
        for d,p,h,ll in rs:bins[min(9,int(p*10))].append((p,h,ll))
        return {"n":len(rs),"mean_probability":float(np.mean([p for d,p,h,ll in rs])),"actual_hit_rate":float(np.mean([h for d,p,h,ll in rs])),"brier":float(np.mean([(p-h)**2 for d,p,h,ll in rs])),"order_log_loss":float(np.mean([ll for d,p,h,ll in rs])),"bins":[{"n":len(b),"predicted":float(np.mean([x[0] for x in b])) if b else None,"actual":float(np.mean([x[1] for x in b])) if b else None} for b in bins]}
    reliability_report={m:{ "all":reliability(rs),"holdout":reliability([r for r in rs if r[0]>="2026-11-01"])} for m,rs in diag.items() if m!="agreement"}
    ag=diag["agreement"];cuts=np.quantile([p for d,p,h,y in ag if d<"2026-11-01"],[.25,.5,.75])
    bins=[[] for _ in range(4)]
    for d,p,h,y in ag:
        if d>="2026-11-01":bins[int(np.searchsorted(cuts,p,side="right"))].append((800,h,y))
    report={"research_only":True,"n":13500,"range":["2026-09-01","2026-12-05"],"all":overall,"holdout":hold,"monthly":{m:summarize([d for d in groups if d.startswith(m)]) for m in ("2026-09","2026-10","2026-11","2026-12")},"calibration_reliability":reliability_report,"agreement":{"development_cuts":cuts.tolist(),"holdout_quartiles":[metric(z) for z in bins]},"monthly_calibration":{m:{"temperature":t,"prior_n":n} for m,(t,gr,vr,n) in month_fits.items()},"identity_coverage":id_count,"tactical_label_source":method_source,"prior_label_count":methods_count,"tactical_label_status":"explicit_label_history_available" if methods_count else "blocked_no_verified_winning_method_labels","limitations":["Same previously examined retrospective 13500 normal settlements, no real bets or production changes. Fixed predeclared alternatives; all days and payouts retained. Model probabilities archived before evaluation; prior-month calibration uses only earlier archive dates. Actual winning technique never inferred from winner lane; winner-conditional proxy is not actual tactical prediction. Technique-history variant may have smaller coverage and is not directly comparable unless its n matches. Pair identities sourced from entries; absent/conflicting identities fall back to raw probabilities. No claim of prospective profitability."]}
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"n":13500,"all":overall,"holdout":hold,"tactical_label_status":report["tactical_label_status"],"prior_label_count":methods_count},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("axes","independent","db","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
