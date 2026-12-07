"""Paired chronological historical exhibition evaluation; research only."""
import json,sqlite3,sys
from collections import defaultdict
import numpy as np
from scipy.special import logsumexp
from annual_order_audit import data,fit,metrics,TRAIN_END,ORD
from annual_return_audit import probabilities
from annual_form_audit import histories
from preview_paired_pilot import centered

def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,coverage=data(db)
        hist,matched=histories(db,keys)
    with sqlite3.connect('file:'+sys.argv[2]+'?mode=ro',uri=True) as db:
        rows=defaultdict(dict)
        for d,v,r,l,t,c,s in db.execute('SELECT day,venue,race,lane,exhibition_time,exhibition_course,exhibition_st FROM exhibition'):
            rows[d,v,r][l]=(t,c,s)
    ix=[i for i,k in enumerate(keys) if matched[i] and set(rows[k])==set(range(1,7))]
    keys=[keys[i] for i in ix]; x=x[ix]; y=y[ix];pay=pay[ix];hist=hist[ix]
    d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys])
    tr=d<=TRAIN_END;test=~tr
    if min(tr.sum(),test.sum())<5000:raise ValueError('insufficient matched exhibition data')
    raw=[list(rows[k][l] for l in range(1,7)) for k in keys]
    a=np.array(raw,dtype=float); t=-centered(a[:,:,0],.04)
    c=np.clip((np.arange(1,7)[None,:]-a[:,:,1])/2,-2,2)
    st=a[:,:,2];valid=np.isfinite(st)&(st>=0)&(st<=.5)
    ordinary=np.where(valid,st,np.nan);mu=np.nansum(ordinary,axis=1)/np.maximum(valid.sum(axis=1),1)
    s=np.where(valid,-centered(np.where(valid,st,mu[:,None]),.04),0)
    usual=.17-hist[:,:,8]/10
    delta=np.where(valid,usual-st,0);delta=np.where(valid,centered(delta,.04),0)
    # Signed flying ST and missing values are not interpreted as fast starts.
    flags=np.stack([valid.astype(float),np.isfinite(st)&(st<0),np.isfinite(st)&(st>.5)],axis=2).astype(float)
    yy=y[test];pp=pay[test];dd=d[test];vv=v[test];month=dd.astype('U7')
    truth=(ORD[None,:,:]==yy[:,None,:]).all(axis=2).argmax(axis=1)
    def score(q,mask):
        if not mask.any():return None
        pred=ORD[q[mask].argmax(axis=1)];r=metrics(pred,yy[mask],pp[mask])
        r['log_loss']=round(float(-np.log(q[np.arange(len(q)),truth][mask].clip(1e-15)).mean()),6)
        return r
    def fit_model(extra):
        z=x if extra is None else np.concatenate([x,extra],axis=2)
        train=z[tr];w=[fit(train,y[tr],j) for j in range(3)]
        return probabilities(z[test],w)
    base=fit_model(None)
    def tilt(signal):
        a=np.log(base.clip(1e-15))+signal[test][:,ORD[:,0]]+.7*signal[test][:,ORD[:,1]]+.5*signal[test][:,ORD[:,2]]
        return np.exp(a-logsumexp(a,axis=1)[:,None])
    # Predeclared fixed pilot coefficients, compared against learned effects.
    models={'baseline':base,'fixed_time':tilt(.12*t),'fixed_ST':tilt(.12*s),'fixed_course':tilt(.12*c),
            'fixed_ST_difference':tilt(.12*delta),'fixed_combined':tilt(.12*t+.12*s+.12*c),
            'fixed_relative_combined':tilt(.12*t+.12*delta+.12*c)}
    for name,extra in [('learned_time',t[:,:,None]),('learned_ST',np.concatenate([s[:,:,None],flags],axis=2)),
        ('learned_course',c[:,:,None]),('learned_ST_difference',np.concatenate([delta[:,:,None],flags],axis=2)),
        ('learned_combined',np.concatenate([np.stack([t,s,c,delta],axis=2),flags],axis=2))]:
        models[name]=fit_model(extra)
    groups={'jul_sep':dd<'2026-10-01','oct_dec':dd>='2026-10-01','all':np.ones(len(yy),bool)}
    results={};base_paid=(ORD[base.argmax(axis=1)]==yy).all(axis=1)*pp
    for name,q in models.items():
        paid=(ORD[q.argmax(axis=1)]==yy).all(axis=1)*pp;diff=paid-base_paid
        m=groups['oct_dec'];days=np.array(sorted(set(dd[m])))
        daily=np.array([[np.sum(diff[m&(dd==day)]),np.sum(paid[m&(dd==day)]),np.sum(m&(dd==day))] for day in days])
        rng=np.random.default_rng(20261207);boot=daily[rng.integers(0,len(days),(2000,len(days)))].sum(axis=1)
        results[name]={'periods':{k:score(q,m) for k,m in groups.items()},'monthly':{k:score(q,month==k) for k in sorted(set(month))},
            'venues_oct_dec':{str(i):score(q,m&(vv==i)) for i in range(1,25)},
            'oct_dec_paired_delta_ci95':np.round(np.quantile(boot[:,0]/boot[:,2],[.025,.975]),3).tolist(),
            'oct_dec_roi_ci95':np.round(np.quantile(boot[:,1]/boot[:,2],[.025,.975]),3).tolist()}
    chosen=min(results,key=lambda k:results[k]['periods']['jul_sep']['log_loss'])
    report=dict(research_only=True,training_n=int(tr.sum()),holdout_n=int(test.sum()),matched_n=len(keys),
        all_ordinary_ST_races=int(valid.all(axis=1).sum()),selected_by_jul_sep_logloss=chosen,models=results,
        limitations=['third-party historical preview source; not proof of actual predeadline capture','chronological train Jan-Jun; July-Sep model comparison; Oct-Dec historical holdout previously examined in other studies','fixed coefficients chosen previously in December pilot; fixed methods are descriptive rather than untouched holdout','no odds, actual ST or actual course used as prediction features','no purchase or production change'])
    with open(sys.argv[3],'w') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({**report,'models':{k:{a:b for a,b in r.items() if a!='venues_oct_dec'} for k,r in results.items()}},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
