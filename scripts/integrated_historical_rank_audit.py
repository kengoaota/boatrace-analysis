"""Retrospective integrated rank distribution audit. No wagering or live policy."""
from article_bayes_convergence_audit import *
import exclusion_probability_stability as ex
import gzip
def score(p,y):
    n=len(y);mask=np.ones(n,bool)
    out=metrics(p,y,mask)
    absent=np.array([sorted(set(range(1,7))-set(row+1)) for row in y])
    truth=np.argmax((absent[:,None,:]==ex.SETS[None,:,:]).all(2),axis=1)
    q=p@MAP
    out["exclusion_set_log_loss"]=float(-np.log(q[np.arange(n),truth].clip(1e-15)).mean())
    out["individual_exclusion_brier"]=float(np.mean((q@ex.INC-ex.INC[truth])**2))
    out["pair_exclusion_brier"]=float(np.mean((q@ex.PAIR-ex.PAIR[truth])**2))
    return out
MAP=np.zeros((120,20))
for j,row in enumerate(ORD):
    a=tuple(sorted(set(range(1,7))-set(row+1)))
    MAP[j,list(map(tuple,ex.SETS)).index(a)]=1
assert np.all(MAP.sum(1)==1) and np.all(MAP.sum(0)==6)
def order_from_absent(p,q):
    marginal=p@MAP
    assert (marginal>0).all()
    out=p*((q/marginal)@MAP.T)
    assert np.allclose(out.sum(1),1) and np.allclose(out@MAP,q)
    return out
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
    # Rebuild only two prior fitted models; the previous audit did not export per-race probabilities.
    variants={"I7":base_i7,"I7_original":base_i7+list(blocks.values())}
    article={}
    assert n==48578 and int(test.sum())==13500
    for name,bb in variants.items():
        A=hstack([b[0] for b in bb],format="csr")
        w=fit(A,y,train,np.concatenate([b[1] for b in bb]))
        article[name]=probability((A@w).reshape(n,6))[test]
    assert abs(score(article["I7"],y[test])["order_log_loss"]-3.875292812415624)<1e-6
    assert abs(score(article["I7_original"],y[test])["order_log_loss"]-3.874623681653692)<1e-6
    z=np.load(a.consensus,allow_pickle=False);g=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z["keys"],g["keys"])
    kk=[(str(d0),int(v0),int(r0)) for d0,v0,r0 in z["keys"]]
    ix={k:i for i,k in enumerate(kk)};assert len(ix)==len(kk)
    dd=np.array([k[0] for k in kk]);vv=np.array([k[1] for k in kk])
    yt=ORD[g["truth3t"].astype(int)];truth=z["truth"].astype(int)
    assert np.array_equal(ex.SETS[truth],np.array([sorted(set(range(1,7))-set(row+1)) for row in yt]))
    with gzip.open(a.axes,"rt") as f:ax=json.load(f)
    ak=[ex.key(r) for r in ax];assert len(ak)==13500 and len(set(ak))==13500
    ai=np.array([ix[k] for k in ak]);assert all("2026-09-01"<=k[0]<="2026-12-05" for k in ak)
    tk=[k for k,b in zip(keys,test) if b];ti={k:i for i,k in enumerate(tk)}
    common=[k for k in ak if k in ti]
    assert len(common)>=1000
    ca=np.array([ti[k] for k in common]);cg=np.array([ix[k] for k in common])
    assert np.array_equal(y[test][ca],yt[cg])
    X=ex.normalize(np.mean([ex.normalize(z[m].astype(float)) for m in ex.MODELS],axis=0))
    logp=np.log(X.clip(1e-15));Xcal=np.full((len(ai),20),np.nan)
    for month in sorted(set(k[0][:7] for k in ak)):
        prior=dd<month+"-01";dest=np.char.startswith(dd[ai],month)
        assert prior.sum()>=1000
        s=ex.calibrate(logp,vv,truth,prior,"pair_venue")[ai[dest]]
        Xcal[dest]=np.exp(s-logsumexp(s,axis=1,keepdims=True))
    assert np.isfinite(Xcal).all() and np.allclose(Xcal.sum(1),1)
    assert abs(np.mean((Xcal@ex.INC-ex.INC[truth[ai]])**2)-.18943303485125262)<1e-7
    axidx={k:i for i,k in enumerate(ak)};cj=np.array([axidx[k] for k in common])
    names=("B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions")
    ps=[]
    for name in names:
        q=g["t_"+name].astype(float)
        assert q.shape==(len(kk),120) and np.isfinite(q).all() and (q>=0).all() and (q.sum(1)>0).all()
        ps.append(q/q.sum(1,keepdims=True))
    independent=np.mean(ps,axis=0)
    # Unweighted, preregistered mixtures; no tuning on the evaluation interval.
    P=article["I7_original"][ca];Q=independent[cg]
    Z=Xcal[cj]
    ordermean=.5*P+.5*Q
    integrated={
      "I7":article["I7"][ca],
      "I7_original":P,
      "independent_mean":Q,
      "independent_plus_X_raw":order_from_absent(Q,X[cg]),
      "independent_plus_X_E":order_from_absent(Q,Z),
      "article_independent_equal":ordermean,
      "article_independent_X_E_equal":order_from_absent(ordermean,(P@MAP+Q@MAP+Z)/3),
    }
    days=np.array([k[0] for k in common]);venues=np.array([k[1] for k in common]);actual=yt[cg]
    order_idx=np.argmax((ORD[None,:,:]==actual[:,None,:]).all(2),axis=1)
    all_scores={};loss={}
    for name,p in integrated.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        all_scores[name]={"all":score(p,actual),"monthly":{},"venue":{}}
        for m in sorted(set(x[:7] for x in days)):
            mask=np.char.startswith(days,m);all_scores[name]["monthly"][m]=score(p[mask],actual[mask])
        for v0 in sorted(set(venues.tolist())):
            mask=venues==v0;all_scores[name]["venue"][str(v0)]=score(p[mask],actual[mask])
        loss[name]=-np.log(p[np.arange(len(p)),order_idx].clip(1e-15))
    rng=np.random.default_rng(20261212);ds=sorted(set(days));draw=rng.integers(0,len(ds),(4000,len(ds)));ci={}
    for name,l in loss.items():
        delta=l-loss["I7_original"]
        dat=np.array([[int((days==day).sum()),float(delta[days==day].sum())] for day in ds])
        b=dat[draw].sum(1);ci[name]=np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist()
    report={"research_only":True,"article_cohort":len(tk),"archived_cohort":len(ak),"common_cohort":len(common),"article_only":len(set(tk)-set(ak)),"archive_only":len(set(ak)-set(tk)),"period":[min(days.tolist()),max(days.tolist())],"article_full":{k:score(p,y[test]) for k,p in article.items()},"independent_full":score(independent[ai],yt[ai]),"methods_common":all_scores,"order_log_loss_delta_vs_I7_original_ci95":ci,"limitations":["Fixed archive inputs and chronological prior-month calibration; previous evaluation interval reused, not untouched validation. Historical preview timestamp coverage limited. Bayesian model excluded because its previous convergence screen failed and per-race draws were not retained. Rider-history axis selection and actual purchase, payout, or return are not evaluated. All original cohorts accounted for; comparison restricted to shared verified keys, with non-overlap counted. No production change."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    np.savez_compressed(a.out/"historical_distributions.npz",keys=np.array(common),truth=actual,**{k:p.astype(np.float32) for k,p in integrated.items()})
    print(json.dumps({"article_cohort":len(tk),"archived_cohort":len(ak),"common_cohort":len(common),"metrics":{k:v["all"] for k,v in all_scores.items()},"ci":ci},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("db","exhibition","archive1","archive2","original","consensus","independent","axes","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
