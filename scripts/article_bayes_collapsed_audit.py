"""Historical hierarchical rank convergence audit; no purchase policy."""
from article_bayes_convergence_audit import *
from integrated_market_probability_audit import scores,normalize
def collapsed_rank(A,groups,train,y):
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
    # Marginalize one group of Gaussian effects conditional on the latent utilities
    # and the other groups, then redraw its effects. This avoids the slow
    # variance/effect feedback of the centered inverse-gamma Gibbs update.
    def sample_logvar(current,c,s,rng):
        def logdensity(t):
            if not -700<t<700:return -np.inf
            v=np.exp(t)
            return -3*t-.15/v-.5*np.log1p(c*v).sum()+.5*np.sum(s*s/(c+1/v))
        x=np.log(current);level=logdensity(x)-rng.exponential()
        width=.7;lo=x-width*rng.random();hi=lo+width
        for _ in range(1000):
            if logdensity(lo)<=level:break
            lo-=width
        else:raise RuntimeError("slice left bracket not found")
        for _ in range(1000):
            if logdensity(hi)<=level:break
            hi+=width
        else:raise RuntimeError("slice right bracket not found")
        for _ in range(1000):
            t=rng.uniform(lo,hi)
            if logdensity(t)>=level:return np.exp(t)
            if t<x:lo=t
            else:hi=t
        raise RuntimeError("slice shrinkage failed")
    # Exact conditional interweaving: each venue-lane belongs to one lane, each rider-lane to one rider.
    nested=[]
    for parent,child in ((0,1),(2,3)):
        mp=np.full(sizes[child],-1,int);mp[gtrain[child]]=gtrain[parent]
        assert (mp>=0).all() and np.array_equal(mp[gtrain[child]],gtrain[parent])
        nested.append((parent,child,mp,np.bincount(mp,minlength=sizes[parent])))
    yy=y[ids];lower=np.argsort(np.isin(np.arange(6),[])) if False else np.array([sorted(set(range(6))-set(row)) for row in yy])
    order=np.concatenate([yy,lower],axis=1);inv=np.argsort(order,axis=1)
    records=[];draws=[]
    chains=4;iterations=2000;burn=1000;thin=5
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
                rr=resid+w[g];s=np.bincount(g,weights=rr,minlength=len(w))
                var[j]=sample_logvar(var[j],c,s,rng)
                precision=c+1/var[j]
                new=s/precision+rng.normal(size=len(w))/np.sqrt(precision)
                resid=rr-new[g];ge[j]=new
            # Joint shift within each nested parent preserves every utility and likelihood exactly.
            for parent,child,mp,nchild in nested:
                precision=1/var[parent]+nchild/var[child]
                loc=(np.bincount(mp,weights=ge[child],minlength=sizes[parent])/var[child]-ge[parent]/var[parent])/precision
                shift=loc+rng.normal(size=sizes[parent])/np.sqrt(precision)
                ge[parent]+=shift;ge[child]-=shift[mp]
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
    z=ndtri(np.clip(qmc.Sobol(d=6,scramble=True,seed=1212).random_base2(16),1e-12,1-1e-12))
    for start in range(0,len(ev),128):
        end=min(start+128,len(ev));nn=end-start
        for i,dd in enumerate(ds):
            zz=z[i*64:(i+1)*64]
            for target,mu in ((out,dd),(point,mean)):
                r=np.argsort(-(mu[start:end,None,:]+zz[None,:,:]),axis=2)[:,:,:3]
                idx=lookup[r[:,:,0]*36+r[:,:,1]*6+r[:,:,2]]
                target[start:end]+=np.bincount((np.arange(nn)[:,None]*120+idx).ravel(),minlength=nn*120).reshape(nn,120)
    out=(out+.5)/(out.sum(1,keepdims=True)+60);point=(point+.5)/(point.sum(1,keepdims=True)+60)
    diag={"chains":chains,"iterations":iterations,"burn_in":burn,"thin":thin,"retained_draws":len(ds),"normal_draws_per_race":len(ds)*64,"max_rank_split_rhat":float(rhat.max()),"min_bulk_ess":float(bulk.min()),"min_tail_ess":float(tail.min()),"convergence_gate_pass":bool((rhat<=1.05).all() and (bulk>=100).all() and (tail>=100).all()),"worst_rhat":[{"parameter":names[i],"rhat":float(rhat[i]),"bulk_ess":float(bulk[i]),"tail_ess":float(tail[i])} for i in np.argsort(-rhat)[:12]],"rank_likelihood":"Gaussian latent rank with marginalized group variance slice updates and exact nested-effect conditional shifts","priors":"same Gaussian coefficients and inverse-gamma group variance; fixed residual variance 1","caution":"Diagnostic screen on global parameters and variance components, not every random effect or a proof of convergence."}
    return out,point,diag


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
    bayes_dense=[skill,equipment,adjust,interaction,ST,COURSE,R90,STX,W]
    assert n==48578 and int(test.sum())==13500
    prob,point,diag=collapsed_rank(hstack([b[0] for b in bayes_dense],format="csr"),[L[0],V[0],R[0],RL[0]],train,y)
    saved=np.load(a.integrated,allow_pickle=False)
    kk=[(str(d0),int(v0),int(r0)) for d0,v0,r0 in saved["keys"]]
    ix={k:i for i,k in enumerate(kk)}
    tk=[k for k,b in zip(keys,test) if b]
    assert len(ix)==len(tk)==13500 and set(ix)==set(tk)
    si=np.array([ix[k] for k in tk])
    assert np.array_equal(saved["truth"][si],y[test])
    models={"J5":normalize(saved["independent_plus_X_E"][si].astype(float)),"J7":normalize(saved["article_independent_X_E_equal"][si].astype(float)),"collapsed_posterior":prob,"collapsed_mean":point}
    actual=np.argmax((ORD[None,:,:]==y[test,None,:]).all(2),axis=1)
    assert abs(scores(models["J5"],actual)["order_log_loss"]-3.800378035895707)<1e-6
    dd=np.array([k[0] for k in tk]);vv=np.array([k[1] for k in tk])
    report={"research_only":True,"training_n":int(train.sum()),"evaluation_n":len(tk),"diagnostics":diag,"previous_diagnostics":{"rhat_max":1.2125574536724424,"bulk_ess_min":15.30889516268737,"tail_ess_min":75.85478683449095,"passed":False},"metrics":{},"paired_order_loss_delta_ci95":{},"limitations":["Same historical evaluation interval, not independent prospective validation. New sampler uses identical Gaussian prior and likelihood, collapsed group variance conditional updates; diagnostic screen does not prove convergence. No raw preview data persisted previously, so existing historical import adapter is reused; no original exhibition archive is fetched because this Bayesian feature set did not use it. No purchase, payout or production changes."]}
    for name,p in models.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        report["metrics"][name]={"all":scores(p,actual),"monthly":{mo:scores(p[np.char.startswith(dd,mo)],actual[np.char.startswith(dd,mo)]) for mo in sorted(set(x[:7] for x in dd))},"venue":{str(v):scores(p[vv==v],actual[vv==v]) for v in range(1,25)}}
    ds=sorted(set(dd.tolist()));rng=np.random.default_rng(20261212);draw=rng.integers(0,len(ds),(4000,len(ds)))
    for name in ("collapsed_posterior","collapsed_mean"):
        report["paired_order_loss_delta_ci95"][name]={}
        for base in ("J5","J7"):
            i=np.arange(len(actual));delta=-np.log(models[name][i,actual].clip(1e-15))+np.log(models[base][i,actual].clip(1e-15))
            dat=np.array([[int((dd==day).sum()),float(delta[dd==day].sum())] for day in ds]);b=dat[draw].sum(1)
            report["paired_order_loss_delta_ci95"][name][base]=np.quantile(b[:,1]/b[:,0],[.025,.975]).tolist()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    np.savez_compressed(a.out/"bayes_distributions.npz",keys=np.array(tk),truth=y[test],posterior=prob.astype(np.float32),posterior_mean=point.astype(np.float32),convergence_pass=np.array(diag["convergence_gate_pass"]))
    print(json.dumps({"diagnostics":diag,"metrics":{k:v["all"] for k,v in report["metrics"].items()},"ci":report["paired_order_loss_delta_ci95"]},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("db","exhibition","archive1","archive2","integrated","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
