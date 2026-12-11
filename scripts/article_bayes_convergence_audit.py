"""Article-inspired historical rank probability research, not a wagering system."""
import argparse,collections,itertools,json,sqlite3
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import OneHotEncoder
from datetime import date
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import archives

LANES=set(range(1,7))
ORD=np.array(list(itertools.permutations(range(6),3)))
PRESENT=(ORD[:,:,None]==np.arange(6)).any(1).astype(float)
def num(x):
    try:
        x=float(x);return x if np.isfinite(x) else None
    except (ValueError,TypeError):return None
def read_data(db,ex):
    E=collections.defaultdict(dict);F=collections.defaultdict(dict);X=collections.defaultdict(dict);bad=set();bx=set()
    def put(rows,invalid,k,l,v):
        if l in rows[k] and rows[k][l]!=v:invalid.add(k)
        rows[k][l]=v
    with sqlite3.connect(f"file:{db}?mode=ro",uri=True) as c:
        cols={r[1] for r in c.execute("PRAGMA table_info(entries)")}
        motorcol=next((k for k in ("motor_number","motor_no","motor") if k in cols),None)
        msql='"'+motorcol+'"' if motorcol else 'NULL'
        for d,v,r,l,reg,n,local,m,bt,mid in c.execute(f"SELECT DISTINCT day,venue,race,lane,registration,national,local,motor_rate,boat_rate,{msql} FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:
                n,local,m,bt=map(num,(n,local,m,bt))
                if n is None or m is None:continue
                put(E,bad,(d,int(v),int(r)),int(l),(int(reg),n,local if local is not None else n,m,bt if bt is not None else 35.,str(mid) if mid is not None else None))
            except (ValueError,TypeError):pass
        for d,v,r,l,reg,f in c.execute("SELECT DISTINCT day,venue,race,lane,registration,finish FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:put(F,bad,(d,int(v),int(r)),int(l),(int(reg),int(f)))
            except (ValueError,TypeError):pass
    with sqlite3.connect(f"file:{ex}?mode=ro",uri=True) as c:
        cols={r[1] for r in c.execute("PRAGMA table_info(exhibition)")}
        if not {"day","venue","race","lane","registration","exhibition_time"}<=cols:raise ValueError("saved exhibition schema unavailable")
        for d,v,r,l,reg,t in c.execute("SELECT DISTINCT day,venue,race,lane,registration,exhibition_time FROM exhibition WHERE day BETWEEN '2026-01-01' AND '2026-12-05'"):
            try:
                t=float(t)
                if 5<t<9:put(X,bx,(d,int(v),int(r)),int(l),(int(reg),t))
            except (ValueError,TypeError):pass
    keys=[];entries=[];times=[];ys=[];coverage=collections.Counter();daily=collections.defaultdict(collections.Counter)
    for k,e in sorted(E.items()):
        d,v,r=k;daily[d]["entry_races"]+=1
        f=F[k]
        if k in bad or set(e)!=LANES or set(f)!=LANES or len({x[0] for x in e.values()})!=6 or {a[1] for a in f.values()}!=LANES or any(e[l][0]!=f[l][0] for l in LANES):
            coverage["ineligible_identity_or_result"]+=1;continue
        daily[d]["normal_races"]+=1
        x=X[k]
        if k in bx or set(x)!=LANES or any(x[l][0]!=e[l][0] for l in LANES):
            coverage["missing_or_conflicting_exhibition"]+=1;continue
        daily[d]["complete_races"]+=1
        keys.append(k);entries.append([e[l] for l in range(1,7)]);times.append([x[l][1] for l in range(1,7)])
        ys.append([l-1 for l,_ in sorted(f.items(),key=lambda z:z[1][1])[:3]])
    return keys,entries,np.array(times),np.array(ys),dict(coverage),daily,motorcol
def extra_inputs(a,keys,e,y):
    ix={k:i for i,k in enumerate(keys)};n=len(keys)
    reg=np.array([[b[0] for b in row] for row in e]);st=np.full((n,6),np.nan);course=np.zeros((n,6),int)
    counts=collections.Counter();schema={}
    with sqlite3.connect(f"file:{a.exhibition}?mode=ro",uri=True) as c:
        cols={r[1] for r in c.execute("PRAGMA table_info(exhibition)")}
        sc=next((x for x in ("exhibition_st","exhibition_start_timing") if x in cols),None)
        cc="exhibition_course" if "exhibition_course" in cols else None
        schema["exhibition_st"]=sc;schema["exhibition_course"]=cc
        if sc or cc:
            ss=sc or "NULL";cs=cc or "NULL";rows=collections.defaultdict(set)
            for d,v,r,l,rid,s,co in c.execute(f"SELECT DISTINCT day,venue,race,lane,registration,{ss},{cs} FROM exhibition"):
                k=(d,int(v),int(r));i=ix.get(k)
                if i is None:continue
                try:
                    l=int(l);rid=int(rid)
                    if 1<=l<=6 and rid==reg[i,l-1]:rows[i,l-1].add((num(s),num(co)))
                except (ValueError,TypeError):pass
            for (i,l),vals in rows.items():
                if len(vals)!=1:counts["conflicting_st_or_course"]+=1;continue
                s,co=next(iter(vals))
                if s is not None and -.5<=s<=.5:st[i,l]=s
                if co in range(1,7):course[i,l]=int(co)
    # Official B archive has motor number; verify all six registrations and motor rates.
    motors=collections.defaultdict(set);file_days=set()
    for root in (a.archive1,a.archive2):
        for f in sorted((root/"raw").glob("*/B*.lzh")):
            d=f.parent.name
            if not "2026-01-01"<=d<="2026-12-05":continue
            if f.name.upper()!="B"+d[2:].replace("-","")+".LZH":raise ValueError("date mismatch")
            mf=f.parent/"manifest.json"
            if mf.exists():
                expected=json.loads(mf.read_text()).get("files",{}).get("B",{}).get("sha256")
                if expected and hashlib.sha256(f.read_bytes()).hexdigest()!=expected:raise ValueError("archive checksum mismatch")
            file_days.add(d);counts["archive_files"]+=1
            v=r=None;rows=collections.defaultdict(dict);bad=set()
            for raw in archives.text(f).splitlines():
                loc=archives.B_VENUE.match(raw)
                if loc:v=int(loc[1]);r=None;continue
                line=raw.translate(archives.DIGITS).strip();m=archives.B_RACE.match(line)
                if m:r=int(m[1]) if v and archives.B_TIME.search(line) else None;continue
                if v is None or r is None:continue
                m=archives.PROGRAM_LINE.match(line)
                if m:
                    l,rid,name,grade,*numbers,form=m.groups()
                    k=(d,v,r);l=int(l);value=(int(rid),int(numbers[4]),float(numbers[5]))
                    if l in rows[k] and rows[k][l]!=value:bad.add(k)
                    rows[k][l]=value
            for k,rs in rows.items():
                i=ix.get(k)
                if i is None or k in bad or set(rs)!=LANES:continue
                if any(rs[l][0]!=reg[i,l-1] or abs(rs[l][2]-e[i][l-1][3])>.011 or not 1<=rs[l][1]<=999 for l in LANES):counts["motor_identity_or_rate_mismatch"]+=1;continue
                motors[i].add(tuple(rs[l][1] for l in range(1,7)))
    motor=np.zeros((n,6),int)
    for i,vals in motors.items():
        if len(vals)==1:motor[i]=next(iter(vals))
        else:counts["motor_conflicts"]+=1
    # Past-only rolling motor-number proxy, not verified physical motor generation.
    hist=collections.defaultdict(collections.deque);mf=np.zeros((n,6,5));requests=collections.defaultdict(list)
    for i,k in enumerate(keys):requests[k[0]].append(i)
    top=np.zeros((n,6),bool);top[np.arange(n)[:,None],y]=True
    for d,ids in sorted(requests.items()):
        t=date.fromisoformat(d).toordinal()
        for i in ids:
            v=keys[i][1]
            for l,m in enumerate(motor[i]):
                if not m:continue
                q=hist[v,int(m)]
                while q and q[0][0]<t-30:q.popleft()
                for j,span in enumerate((14,30)):
                    z=[x for x in q if t-span<=x[0]<t];nn=len(z)
                    mf[i,l,2*j]=(sum(x[1] for x in z)+.5*12)/(nn+12)-.5
                    mf[i,l,2*j+1]=np.log1p(nn)/4
                mf[i,l,4]=1
        for i in ids:
            for l,m in enumerate(motor[i]):
                if m:hist[keys[i][1],int(m)].append((t,int(top[i,l])))
    with sqlite3.connect(f"file:{a.db}?mode=ro",uri=True) as c:
        for (tab,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            safe='"'+tab.replace('"','""')+'"'
            cols=[r[1] for r in c.execute("PRAGMA table_info("+safe+")")]
            matched=[x for x in cols if any(q in x.lower() for q in ("weather","wind","wave","temperature","straight","lap","turn","motor_number","motor_no"))]
            if matched:schema[tab]=matched
    # Only schema inventory for weather/other times: no race-result weather silently treated as pre-race.
    counts["archive_days"]=len(file_days)
    return st,course,motor,mf,dict(counts),schema
def context(a,keys,e,y,motor):
    n=len(keys);ix={k:i for i,k in enumerate(keys)};wx=np.full((n,6),np.nan)
    with sqlite3.connect(f"file:{a.exhibition}?mode=ro",uri=True) as db:
        for d,v,r,*vals in db.execute("SELECT day,venue,race,wind,direction,wave,weather,air,water FROM preview_weather"):
            i=ix.get((d,int(v),int(r)))
            if i is not None:wx[i]=[float(x) if x is not None else np.nan for x in vals]
    # Candidate batch reset inferred from prior and present program rates, never from future dates.
    # Require broad simultaneous zero rates among at least 12 distinct motor numbers.
    by=collections.defaultdict(list)
    for i,(d,v,r) in enumerate(keys):by[d,v].append(i)
    last={};events=[];h=collections.defaultdict(collections.deque)
    out=np.zeros((n,6,7))
    top=np.zeros((n,6),bool);top[np.arange(n)[:,None],y]=True
    rates=np.array([[z[3] for z in row] for row in e])
    # Daily batch reset inference uses all published programs, not results. No same-day outcomes.
    for (d,v),ids in sorted(by.items()):
        t=date.fromisoformat(d).toordinal()
        rates_by=collections.defaultdict(list)
        for i in ids:
            for l,m in enumerate(motor[i]):
                if m:rates_by[int(m)].append(rates[i,l])
        nn=len(rates_by);zeros=sum(all(abs(x)<.001 for x in z) for z in rates_by.values())
        frac=zeros/max(1,nn)
        prev=last.get(v)
        reset=nn>=12 and frac>=.8 and prev is not None and prev[1]<=.2
        if reset:
            events.append({"day":d,"venue":v,"numbers":nn,"zero_rate_fraction":frac,"previous_day":prev[0],"previous_zero_rate_fraction":prev[1],"status":"inferred_program_reset_not_verified"})
            for k in [k for k in h if k[0]==v]:del h[k]
        if nn>=12:last[v]=(d,frac)
        for i in ids:
            for l,m in enumerate(motor[i]):
                if not m:continue
                q=h[v,int(m)]
                while q and q[0][0]<t-90:q.popleft()
                for j,span in enumerate((14,30,90)):
                    z=[x for x in q if t-span<=x[0]<t];nn0=len(z)
                    out[i,l,2*j]=(sum(x[1] for x in z)+6)/(nn0+12)-.5
                    out[i,l,2*j+1]=np.log1p(nn0)/4
                out[i,l,6]=1
        for i in ids:
            for l,m in enumerate(motor[i]):
                if m:h[v,int(m)].append((t,int(top[i,l])))
    return wx,out,events
def original_features(a,keys,e):
    import csv,unicodedata
    from datetime import datetime,timedelta,timezone
    norm=lambda x:''.join(unicodedata.normalize('NFKC',str(x)).split())
    ix={k:i for i,k in enumerate(keys)};programs=collections.defaultdict(set)
    for root in (a.archive1,a.archive2):
        for f in sorted((root/"raw").glob("*/B*.lzh")):
            d=f.parent.name
            if not "2026-01-01"<=d<="2026-09-30":continue
            raw=archives.text(f);p=archives.program(raw);v=None
            for line in raw.splitlines():
                loc=archives.B_VENUE.match(line)
                if loc:v=int(loc[1]);continue
                line=line.translate(archives.DIGITS).strip();rr=archives.B_RACE.match(line);tm=archives.B_TIME.search(line)
                if rr and tm:
                    k=(d,v,int(rr[1]));i=ix.get(k);rows=p.get(k[1:],{})
                    if i is not None and set(rows)==LANES and all(rows[l][0]==e[i][l-1][0] for l in LANES):
                        programs[k].add((tm[0],tuple(norm(rows[l][1]) for l in range(1,7))))
    labels={"一周":"lap","1周":"lap","周回":"lap","まわり足":"turn","回り足":"turn","回足":"turn","直線":"straight","半周ラップ":"half_lap"}
    cols=["straight","lap","turn","half_lap"];rawdata=collections.defaultdict(set);stats=collections.Counter();strict_rows=set();conservative_rows=set();deltas=collections.Counter();venue_stats=collections.defaultdict(collections.Counter)
    jst=timezone(timedelta(hours=9))
    for f in sorted((a.original/"data/previews/original_exhibition/2026").glob("*/*.csv")):
        with f.open(encoding="utf-8-sig",newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    d=row["レース日"];v=int(row["レース場"]);r=int(row["レース回"].rstrip("R"));k=(d,v,r);i=ix.get(k)
                    if i is None:continue
                    if row["レースコード"]!=d.replace("-","")+f"{v:02d}{r:02d}" or len(programs[k])!=1:raise ValueError("identity")
                    cut,names=next(iter(programs[k]))
                    names_ok=names==tuple(norm(row[f"艇{l}_選手名"]) for l in range(1,7))
                    cut_ok=cut==row["締切時刻"]
                    reason=("names_match" if names_ok else "names_mismatch")+("_cut_match" if cut_ok else "_cut_mismatch")
                    stats[reason]+=1;venue_stats[v][reason]+=1
                    if not names_ok:raise ValueError("name_mismatch")
                    at=datetime.fromisoformat(row["取得日時"]);deadline=datetime.fromisoformat(d+"T"+cut).replace(tzinfo=jst)
                    source_cut=datetime.fromisoformat(d+"T"+row["締切時刻"]).replace(tzinfo=jst)
                    if not cut_ok:deltas[str(int((source_cut-deadline).total_seconds()/60))]+=1
                    # Accept differing planned deadlines only if observation precedes both, within 30 minutes of each.
                    if at.tzinfo is None or not all(0<(c-at).total_seconds()<=1800 for c in (deadline,source_cut)):
                        raise ValueError("outside_both_predeadlines")
                    quality="strict" if cut_ok else "conservative_dual_cutoff"
                    vals={}
                    for j in range(1,int(row["計測数"])+1):
                        lab=labels.get(norm(row[f"計測項目{j}"]))
                        if lab is None:stats["unknown_metric"]+=1;continue
                        z=tuple(float(row[f"艇{l}_値{j}"]) for l in range(1,7))
                        if not all(np.isfinite(x) and 0<x<100 for x in z):raise ValueError("invalid_measure")
                        if lab in vals:raise ValueError("duplicate_metric")
                        vals[lab]=z
                    if not vals:raise ValueError("no_supported_measure")
                    for lab,z in vals.items():rawdata[i,lab].add((at.astimezone(jst).isoformat(),z))
                    (strict_rows if cut_ok else conservative_rows).add(i)
                    stats["accepted_rows"]+=1;stats["accepted_"+quality]+=1;venue_stats[v]["accepted_"+quality]+=1
                except (KeyError,TypeError,ValueError) as ex:stats["rejected:"+str(ex)[:80] if isinstance(ex,ValueError) else type(ex).__name__]+=1
    x=np.zeros((len(keys),6,len(cols)*3));present=np.zeros((len(keys),len(cols)),bool)
    for (i,lab),obs in rawdata.items():
        # The latest valid observation before the independently matched planned cutoff.
        latest=max(t for t,z in obs);vals={z for t,z in obs if t==latest}
        if len(vals)!=1:stats["same_time_conflict"]+=1;continue
        z=np.array(next(iter(vals)));sd=max(float(z.std()),.02);j=cols.index(lab)
        x[i,:,j*3]=(z.mean()-z)/sd;x[i,:,j*3+1]=(z[:,None]>z[None,:]).sum(1)/5;x[i,:,j*3+2]=1;present[i,j]=True
    return x,present,cols,{"counts":dict(stats),"strict_races":len(strict_rows),"additional_dual_cutoff_races":len(conservative_rows-strict_rows),"cutoff_delta_minutes":dict(deltas),"venue":{str(k):dict(v) for k,v in venue_stats.items()}}

def bayes_rank(A,groups,train,y):
    """Gaussian latent rank Gibbs posterior, six boats, top three ordered, lower three unordered."""
    from scipy.special import ndtr,ndtri,log_ndtr,ndtri_exp
    import arviz as az
    from scipy.linalg import cho_factor,cho_solve,solve_triangular
    from scipy.stats import qmc
    ids=np.flatnonzero(train);ev=np.flatnonzero(~train);nt=len(ids)
    tr=(ids[:,None]*6+np.arange(6)).ravel();te=(ev[:,None]*6+np.arange(6)).ravel()
    X=A[tr].toarray();Xe=A[te].toarray()
    # Race-constant columns are removed by within-race centering.
    X=(X.reshape(nt,6,-1)-X.reshape(nt,6,-1).mean(1,keepdims=True)).reshape(nt*6,-1)
    Xe=(Xe.reshape(len(ev),6,-1)-Xe.reshape(len(ev),6,-1).mean(1,keepdims=True)).reshape(len(ev)*6,-1)
    sd=np.maximum(X.std(0),.1);X/=sd;Xe/=sd
    xt=X.T.copy();P=X.T@X+np.eye(X.shape[1])*4
    chol=np.linalg.cholesky(P);fac=(chol,True)
    gtrain=[];gtest=[];sizes=[]
    for g in groups:
        m=g[tr];me=g[te];gi=np.full(len(tr),-1,int);ge=np.full(len(te),-1,int)
        rows,cols=m.nonzero();gi[rows]=cols
        rows,cols=me.nonzero();ge[rows]=cols
        assert (gi>=0).all()
        gtrain.append(gi);gtest.append(ge);sizes.append(g.shape[1])
    count=[np.bincount(g,minlength=s) for g,s in zip(gtrain,sizes)]
    # Exact conditional interweaving: each venue-lane belongs to one lane, each rider-lane to one rider.
    nested=[]
    for parent,child in ((0,1),(2,3)):
        mp=np.full(sizes[child],-1,int);mp[gtrain[child]]=gtrain[parent]
        assert (mp>=0).all() and np.array_equal(mp[gtrain[child]],gtrain[parent])
        nested.append((parent,child,mp,np.bincount(mp,minlength=sizes[parent])))
    yy=y[ids];lower=np.argsort(np.isin(np.arange(6),[])) if False else np.array([sorted(set(range(6))-set(row)) for row in yy])
    order=np.concatenate([yy,lower],axis=1);inv=np.argsort(order,axis=1)
    records=[];draws=[]
    chains=4;iterations=1600;burn=800;thin=10
    for chain in range(chains):
        rng=np.random.default_rng(20261212+chain)
        b=np.zeros(X.shape[1]);u=rng.normal(0,.1,size=(nt,6));u=np.sort(u,axis=1)[:,::-1]
        ge=[rng.normal(0,.1,size=s) for s in sizes];var=np.full(len(sizes),(.08,.2,.4,.7)[chain])
        trace=[]
        for step in range(iterations):
            mu=X@b
            for g,w in zip(gtrain,ge):mu+=w[g]
            m=np.take_along_axis(mu.reshape(nt,6),order,axis=1)
            # Conditional normal utilities constrained by observed rank, no fictitious bottom order.
            for j in (0,1,2,3,4,5):
                lo=u[:,j+1] if j<2 else u[:,3:].max(1) if j==2 else np.full(nt,-np.inf)
                hi=np.full(nt,np.inf) if j==0 else u[:,j-1] if j<3 else u[:,2]
                aa=lo-m[:,j];bb=hi-m[:,j];reflect=aa>0
                low=np.where(reflect,-bb,aa);high=np.where(reflect,-aa,bb)
                un=np.clip(rng.random(nt),1e-15,1-1e-15)
                logp=np.logaddexp(log_ndtr(low)+np.log1p(-un),log_ndtr(high)+np.log(un))
                draw=ndtri_exp(logp);draw=np.where(reflect,-draw,draw)
                u[:,j]=np.minimum(hi,np.maximum(lo,m[:,j]+draw))
                if not np.isfinite(u[:,j]).all():raise ValueError("nonfinite truncated normal draw")
            latent=np.take_along_axis(u,inv,axis=1).ravel()
            resid=latent-mu
            for j,(g,w,c) in enumerate(zip(gtrain,ge,count)):
                rr=resid+w[g];precision=c+1/var[j]
                new=np.bincount(g,weights=rr,minlength=len(w))/precision+rng.normal(size=len(w))/np.sqrt(precision)
                resid=rr-new[g];ge[j]=new
            # Joint shift within each nested parent preserves every utility and likelihood exactly.
            for parent,child,mp,nchild in nested:
                precision=1/var[parent]+nchild/var[child]
                loc=(np.bincount(mp,weights=ge[child],minlength=sizes[parent])/var[child]-ge[parent]/var[parent])/precision
                shift=loc+rng.normal(size=sizes[parent])/np.sqrt(precision)
                ge[parent]+=shift;ge[child]-=shift[mp]
            for j,w in enumerate(ge):
                var[j]=1/rng.gamma(3+len(w)/2,1/(.15+np.dot(w,w)/2))
            rr=resid+X@b;b=cho_solve(fac,xt@rr)+solve_triangular(chol.T,rng.normal(size=len(b)),lower=False)
            if step>=burn and (step-burn)%thin==0:
                # Identifiable contrasts and hypervariances rather than common intercept shifts.
                trace.append(np.r_[var,ge[0][0]-ge[0][-1],b])
                pred=Xe@b
                for g,w in zip(gtest,ge):pred+=np.where(g>=0,w[np.maximum(g,0)],0)
                draws.append(pred.reshape(len(ev),6))
        records.append(trace)
        print(json.dumps({"completed_chain":chain+1,"retained_draws":len(trace)}),flush=True)
    traces=np.asarray(records)
    names=["variance_lane","variance_venue_lane","variance_rider","variance_rider_lane","lane_contrast"]+[f"beta_{j}" for j in range(X.shape[1])]
    idata=az.from_dict(posterior={"parameter":traces})
    # Constant within-race columns are not identifiable from rank; their posterior is prior-only,
    # but the sampler must still pass diagnostics on all monitored parameters.
    rhat=np.asarray(az.rhat(idata,method="rank")["parameter"])
    bulk=np.asarray(az.ess(idata,method="bulk")["parameter"])
    tail=np.asarray(az.ess(idata,method="tail")["parameter"])
    if not (np.isfinite(rhat).all() and np.isfinite(bulk).all() and np.isfinite(tail).all()):raise ValueError("nonfinite posterior diagnostics")
    ds=np.asarray(draws);mean=ds.mean(0);out=np.zeros((len(ev),120));point=np.zeros_like(out)
    lookup=np.full(216,-1,int)
    for i,(l,j,k) in enumerate(ORD):lookup[l*36+j*6+k]=i
    # Common scrambled quasi-random normal samples; identical smoothing for both Gaussian estimates.
    z=ndtri(np.clip(qmc.Sobol(d=6,scramble=True,seed=1212).random_base2(15),1e-12,1-1e-12))
    for start in range(0,len(ev),128):
        end=min(start+128,len(ev));nn=end-start
        for i,dd in enumerate(ds):
            zz=z[i*64:(i+1)*64]
            for target,mu in ((out,dd),(point,mean)):
                r=np.argsort(-(mu[start:end,None,:]+zz[None,:,:]),axis=2)[:,:,:3]
                idx=lookup[r[:,:,0]*36+r[:,:,1]*6+r[:,:,2]]
                target[start:end]+=np.bincount((np.arange(nn)[:,None]*120+idx).ravel(),minlength=nn*120).reshape(nn,120)
    out=(out+.5)/(out.sum(1,keepdims=True)+60);point=(point+.5)/(point.sum(1,keepdims=True)+60)
    diag={"chains":chains,"iterations":iterations,"burn_in":burn,"thin":thin,"retained_draws":len(ds),"normal_draws_per_race":len(ds)*64,"max_rank_split_rhat":float(rhat.max()),"min_bulk_ess":float(bulk.min()),"min_tail_ess":float(tail.min()),"convergence_gate_pass":bool((rhat<=1.05).all() and (bulk>=100).all() and (tail>=100).all()),"worst_rhat":[{"parameter":names[i],"rhat":float(rhat[i]),"bulk_ess":float(bulk[i]),"tail_ess":float(tail[i])} for i in np.argsort(-rhat)[:12]],"rank_likelihood":"Gaussian latent rank with top3 ordered; exact nested-effect conditional shifts","priors":"same Gaussian coefficients and inverse-gamma group variance; fixed residual variance 1","caution":"Diagnostic screen on global parameters and variance components, not every random effect or a proof of convergence."}
    return out,point,diag

def softmax(a):return np.exp(a-logsumexp(a,axis=-1,keepdims=True))
def fit(A,y,train,pen):
    ids=np.flatnonzero(train);i=np.arange(len(ids));yy=y[ids]
    rows=(ids[:,None]*6+np.arange(6)).ravel();x=A[rows];n=len(ids)
    # Shared latent strength, Plackett-Luce likelihood for observed top three.
    # Ridge penalties are fixed, analogous to zero-centered Gaussian priors (MAP, not MCMC).
    masks=[]
    for j in range(3):
        ok=np.ones((n,6),bool)
        for t in range(j):ok[i,yy[:,t]]=False
        masks.append(ok)
    def obj(w):
        z=(x@w).reshape(n,6);err=np.zeros_like(z);loss=0.
        for j,ok in enumerate(masks):
            a=np.where(ok,z,-np.inf);lz=logsumexp(a,axis=1)
            loss+=float(np.mean(lz-z[i,yy[:,j]]))/3
            q=np.exp(a-lz[:,None]);q[i,yy[:,j]]-=1;err+=q/(3*n)
        return loss+float(np.dot(pen,w*w)),np.asarray(x.T@err.ravel()).ravel()+2*pen*w
    result=minimize(obj,np.zeros(A.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300,"ftol":1e-8,"gtol":1e-6})
    if not result.success:raise RuntimeError(str(result.message))
    return result.x
def probability(z):
    e=np.exp(z-z.max(1,keepdims=True));a,b,c=ORD.T;s=e.sum(1)[:,None]
    p=e[:,a]/s*e[:,b]/(s-e[:,a])*e[:,c]/(s-e[:,a]-e[:,b])
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    return p
def metrics(p,y,mask):
    p=p[mask];y=y[mask];n=len(y)
    if not n:return {"n":0}
    i=np.arange(n);first=p@((ORD[:,0,None]==np.arange(6)).astype(float));top=p@PRESENT
    truth=np.zeros((n,6));truth[i[:,None],y]=1
    actual=np.argmax((ORD[None,:,:]==y[:,None,:]).all(2),axis=1)
    best=first.argmax(1)
    return {"n":n,"first_accuracy":100*float(np.mean(best==y[:,0])),"first_log_loss":float(-np.mean(np.log(first[i,y[:,0]].clip(1e-15)))),"order_log_loss":float(-np.mean(np.log(p[i,actual].clip(1e-15)))),"top3_brier":float(np.mean((top-truth)**2)),"first_mean_confidence":100*float(np.mean(first[i,best]))}
def main(a):
    keys,e,times,y,coverage,daily,motorcol=read_data(a.db,a.exhibition)
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);n=len(keys)
    train=d<"2026-09-01";test=~train;assert train.sum()>=1000 and test.sum()>=1000,(int(train.sum()),int(test.sum()),coverage)
    st,course,motor,mf,extra_coverage,schema=extra_inputs(a,keys,e,y)
    wx,reset_mf,events=context(a,keys,e,y,motor)
    lane=np.tile(np.arange(1,7),(n,1));venue=np.broadcast_to(v[:,None],lane.shape)
    reg=np.array([[b[0] for b in x] for x in e]);rates=np.asarray([[[b[1],b[2],b[3],b[4]] for b in x] for x in e])
    speed=(times.mean(1,keepdims=True)-times)/.1
    gap=np.round(times-times.min(1,keepdims=True),2)
    rank=(times[:,:,None]>times[:,None,:]).sum(2)/5
    def cat(values,penalty):
        raw=np.asarray(values).reshape(n*6,1).astype(str)
        enc=OneHotEncoder(handle_unknown="ignore",sparse_output=True)
        enc.fit(raw[np.repeat(train,6)])
        mat=enc.transform(raw).tocsr()
        return mat,np.full(mat.shape[1],penalty),enc.categories_[0]
    def dense(x,penalty):
        z=np.asarray(x).reshape(n*6,-1);return csr_matrix(z),np.full(z.shape[1],penalty),None
    L=cat(lane,.002);V=cat(venue*10+lane,.015);R=cat(reg,.00005);RL=cat(reg*10+lane,.0002)
    skill=dense(np.stack([(rates[:,:,0]-5)/2,(rates[:,:,1]-rates[:,:,0])/2],axis=-1),.005)
    equipment=dense((rates[:,:,2:]-35)/20,.005)
    timing=dense(np.stack([speed,rank],axis=-1),.005)
    # Lane/venue timing residual means fit on training dates alone.
    residual=speed.copy();means={}
    for vv in range(1,25):
        for l in range(1,7):
            z=train&(v==vv);n0=int(z.sum())
            local=float(speed[z,l-1].sum()/(n0+100))
            residual[v==vv,l-1]-=local
            means[f"{vv:02d}-{l}"]=local
    adjust=dense(np.stack([residual,rank,speed*(lane!=1),gap>=.15],axis=-1),.005)
    interaction=dense(np.stack([residual*(rates[:,:,2]-35)/20,residual*(rates[:,:,0]-5)/2],axis=-1),.01)
    valid=np.isfinite(st);normal=valid&(st>=0);fly=valid&(st<0)
    safe_st=np.where(normal,st,.17)
    mean_st=np.sum(np.where(normal,st,0),axis=1,keepdims=True)/np.maximum(1,normal.sum(1,keepdims=True))
    mean_st=np.where(normal.any(1,keepdims=True),mean_st,.17)
    ST=dense(np.stack([np.where(normal,(.17-safe_st)*10,0),np.where(normal,(mean_st-safe_st)*10,0),normal,fly,~valid],axis=-1),.005)
    co_ok=np.all(np.sort(course,axis=1)==np.arange(1,7),axis=1)
    COURSE=dense(np.stack([np.where(co_ok[:,None],(lane-course)/5,0),np.broadcast_to(co_ok[:,None],lane.shape)],axis=-1),.005)
    MOTOR=dense(mf,.005)
    STX=dense(np.stack([np.where(normal,(.17-safe_st)*10,0)*residual,np.where(normal,(.17-safe_st)*10,0)*(lane==1)],axis=-1),.01)
    base_blocks=[L,V,skill,R,RL,equipment,adjust,interaction]
    weather_valid=np.isfinite(wx)
    # Fit centering on training only, use explicit missing indicators, no future weather.
    centers=np.array([3,0,3,0,20,20],float);scales=np.array([3,1,5,1,10,10],float)
    for j in (0,2,4,5):
        z=train&weather_valid[:,j]
        if z.any():centers[j]=wx[z,j].mean()
    w0=np.where(weather_valid,wx,centers)
    continuous=(w0-centers)/scales
    weather_feats=[]
    for j in (0,2,4,5):
        q=continuous[:,j,None];miss=(~weather_valid[:,j])[:,None]
        weather_feats.extend([q*(lane==1),q*(lane-3.5)/2.5,q*residual,miss*(lane==1)])
    W=dense(np.stack(weather_feats,axis=-1),.01)
    # Direction codes are categorical; no compass interpretation without venue mapping.
    directional=[]
    for j in (1,3):
        for val in sorted(set(wx[train&weather_valid[:,j],j])):
            q=(wx[:,j,None]==val)
            directional.extend([q*(lane==1),q*(lane-3.5)/2.5])
    D=dense(np.stack(directional,axis=-1),.015) if directional else dense(np.zeros((n,6,1)),.015)
    local=[]
    for vv in range(1,25):
        q=(v==vv)[:,None]
        for j in (0,2):
            local.extend([q*continuous[:,j,None]*(lane==1),q*continuous[:,j,None]*(lane-3.5)/2.5])
    VW=dense(np.stack(local,axis=-1),.02)
    RM=dense(reset_mf[:,:,:4],.005)
    R90=dense(reset_mf,.005)
    h7=base_blocks+[ST,COURSE,MOTOR,STX]
    hreset=base_blocks+[ST,COURSE,RM,STX]
    h90=base_blocks+[ST,COURSE,R90,STX]
    original,present,metric_names,original_stats=original_features(a,keys,e)
    blocks={name:dense(original[:,:,j*3:j*3+3],.005) for j,name in enumerate(metric_names)}
    base_i7=h90+[W,D,VW]
    variants={"base_I7":base_i7,**{"I7_"+name:base_i7+[block] for name,block in blocks.items()},"I7_all_original":base_i7+list(blocks.values())}
    bayes_dense=[skill,equipment,adjust,interaction,ST,COURSE,R90,STX,W]
    variants["matched_feature_PL"]=[L,V,R,RL]+bayes_dense
    truth=np.zeros((n,6),bool);truth[np.arange(n)[:,None],y]=True
    results={};effects={};daily_losses={};actual=np.argmax((ORD[None,:,:]==y[:,None,:]).all(2),axis=1)
    first_truth=(lane-1==y[:,0,None])
    for name,blocks in variants.items():
        A=hstack([b[0] for b in blocks],format="csr");pen=np.concatenate([b[1] for b in blocks]);w=fit(A,y,train,pen)
        z=(A@w).reshape(n,6);p=probability(z)
        results[name]={"all":metrics(p,y,test),"monthly":{m:metrics(p,y,test&np.char.startswith(d,m)) for m in sorted(set(x[:7] for x in d[test]))},"venue":{str(k):metrics(p,y,test&(v==k)) for k in range(1,25)}}
        results[name]["original_covered"]={metric:metrics(p,y,test&present[:,j]) for j,metric in enumerate(metric_names)}
        results[name]["any_original_covered"]=metrics(p,y,test&present.any(1))
        daily_losses[name]={day:[int(mask.sum()),float(-np.log(p[np.flatnonzero(mask),actual[mask]].clip(1e-15)).sum())] for day in sorted(set(d[test])) if (mask:=test&(d==day)).any()}
        effects[name]={"lane":{str(k):float(a) for k,a in zip(L[2],w[:L[0].shape[1]])},"coefficient_sd_by_block":[]}
        j=0
        for b in blocks:
            a0=w[j:j+b[0].shape[1]];effects[name]["coefficient_sd_by_block"].append(float(a0.std()));j+=len(a0)
    prob,point,diag=bayes_rank(hstack([b[0] for b in bayes_dense],format="csr"),[L[0],V[0],R[0],RL[0]],train,y)
    bayes={"posterior_predictive":metrics(prob,y[test],np.ones(int(test.sum()),bool)),"posterior_mean":metrics(point,y[test],np.ones(int(test.sum()),bool)),"diagnostics":diag}
    def bands(mask):
        out={}
        for lo,hi in ((0,.05),(.05,.10),(.10,.15),(.15,.20),(.20,1e9)):
            z=mask&(gap>=lo)&(gap<hi);nn=int(z.sum())
            out[f"{lo:.2f}-{hi if hi<10 else 'plus'}"]={"boats":nn,"top3_pct":100*float(truth[z].mean()) if nn else None,"first_pct":100*float((lane-1==y[:,0,None])[z].mean()) if nn else None}
        return out
    base=np.broadcast_to(test[:,None],lane.shape)
    def cov(mask):
        return {"races":int(mask.sum()),"st_six":int((mask&valid.all(1)).sum()),"course_six":int((mask&co_ok).sum()),"motor_six":int((mask&(motor>0).all(1)).sum()),"st_boats":int(valid[mask].sum()),"motor_boats":int((motor[mask]>0).sum())}
    def st_bands(mask):
        groups={"flying":fly,"0-.09":normal&(st<.1),".10-.19":normal&(st>=.1)&(st<.2),".20-.29":normal&(st>=.2)&(st<.3),".30+":normal&(st>=.3),"missing":~valid}
        return {k:{"n":int((mask&z).sum()),"first_pct":100*float(first_truth[mask&z].mean()) if (mask&z).any() else None,"top3_pct":100*float(truth[mask&z].mean()) if (mask&z).any() else None} for k,z in groups.items()}
    cis={}
    rng=np.random.default_rng(20261212)
    ds=sorted(daily_losses["base_I7"])
    for k,m in daily_losses.items():
        z=np.array([[m[day][0],m[day][1]-daily_losses["base_I7"][day][1]] for day in ds])
        b=z[rng.integers(0,len(z),(2000,len(z)))].sum(1)
        cis[k]=np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist()
    assert n==48578 and int(test.sum())==13500
    assert abs(results["base_I7"]["all"]["order_log_loss"]-3.875292812415624)<1e-6
    weather_fields=["wind_speed","wind_direction_number","wave_height","weather_number","air_temperature","water_temperature"]
    wxcoverage={k:{"train":int((train&weather_valid[:,j]).sum()),"evaluation":int((test&weather_valid[:,j]).sum())} for j,k in enumerate(weather_fields)}
    original_coverage={lab:{"train":int((train&present[:,j]).sum()),"evaluation":int((test&present[:,j]).sum()),"monthly":{m:int((np.char.startswith(d,m)&present[:,j]).sum()) for m in sorted(set(x[:7] for x in d))}} for j,lab in enumerate(metric_names)}
    original_coverage["any"]={"train":int((train&present.any(1)).sum()),"evaluation":int((test&present.any(1)).sum())}
    report={"research_only":True,"cohort":n,"training_n":int(train.sum()),"evaluation_n":int(test.sum()),"model_metrics":results,"order_log_loss_delta_ci":cis,"coverage":coverage,"monthly_coverage":{},"extra_coverage":{"all":cov(np.ones(n,bool)),"training":cov(train),"evaluation":cov(test),"archive":extra_coverage},"weather_coverage":wxcoverage,"inferred_motor_reset_candidates":events,"original_coverage":original_coverage,"original_source_stats":original_stats,"original_source_commit":"576d1cee3498043207bec0d8915f422e608aa0eb","bayesian":bayes,"limitations":["Original archived CSV only: exact six normalized names and race identity required. If planned cutoff differs, observation must precede both independently recorded cutoffs within 30 minutes; this is conservative timing evidence, not proof of actual adjusted cutoff. No raw CSV saved in this repository. Half-lap is distinct from full lap. Missing values explicitly masked, original effects on covered subsets are retrospective. Motor replacement dates remain inferred unless separately corroborated. Gaussian Bayesian model uses same historical split and a matched-feature PL comparator; it is not a recreation of the article's precise model. Rank-normalized split R-hat and bulk/tail ESS screen; no actual wagering or production changes."]}
    for day,counts in daily.items():
        m=report["monthly_coverage"].setdefault(day[:7],{})
        for k,vv in counts.items():m[k]=m.get(k,0)+vv
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"cohort":n,"training_n":int(train.sum()),"evaluation_n":int(test.sum()),"metrics":{k:v["all"] for k,v in results.items()},"extra_coverage":report["extra_coverage"],"original_coverage":original_coverage,"bayesian":bayes},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("db","exhibition","archive1","archive2","original","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
