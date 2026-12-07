"""Paired retrospective exhibition ST audit; fixed effects, no live decisions."""
import json,sqlite3,sys
import numpy as np
from scipy.special import logsumexp
from annual_order_audit import data,fit,TRAIN_END,ORD
from annual_form_audit import histories
from annual_return_audit import probabilities
from preview_paired_pilot import snapshots,centered,evaluate

def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,cov=data(db)
        hist,matched=histories(db,keys)
        cohorts,rejected,conflicts,cutoff_conflicts=snapshots(db)
    dates=np.array([k[0] for k in keys]); tr=dates<=TRAIN_END
    w=[fit(x[tr],y[tr],j) for j in range(3)]
    indices={k:i for i,k in enumerate(keys) if matched[i]}
    results={}
    for label,rows in cohorts.items():
        ks=sorted(k for k in rows if k in indices and k[0]>TRAIN_END)
        if not ks:results[label]={'n':0};continue
        idx=np.array([indices[k] for k in ks]); yy=y[idx];pp=pay[idx]
        q=probabilities(x[idx],w)
        d=dates[idx];v=np.array([k[1] for k in ks]);t=np.array([rows[k][0] for k in ks]);c=np.array([rows[k][1] for k in ks])
        start=np.array([[np.nan if a is None else a for a in rows[k][2]] for k in ks])
        valid=np.isfinite(start);mean=np.nansum(start,axis=1)/np.maximum(valid.sum(axis=1),1)
        s=np.where(valid,start,mean[:,None]);s=-centered(s,.04);s=np.where(valid,s,0)
        # histories() uses only previous days. Index 8 is 90-day ST deviation
        # from .17 with a 12-observation shrinkage prior.
        usual=.17-hist[idx,:,8]/10
        delta=np.where(valid,usual-start,0)
        delta=np.where(valid,centered(delta,.04),0)
        speed=-centered(t,.04);course=np.clip((np.arange(1,7)[None,:]-c)/2,-2,2)
        def tilt(signal):
            a=np.log(q.clip(1e-15))+signal[:,ORD[:,0]]+.7*signal[:,ORD[:,1]]+.5*signal[:,ORD[:,2]]
            return np.exp(a-logsumexp(a,axis=1)[:,None])
        methods={'baseline':q,'absolute_ST':tilt(.12*s),'usual_ST_difference':tilt(.12*delta),
                 'previous_combined':tilt(.12*speed+.12*s+.12*course),
                 'relative_ST_combined':tilt(.12*speed+.12*delta+.12*course)}
        base=(ORD[q.argmax(axis=1)]==yy).all(axis=1)*pp
        result={}
        for name,p in methods.items():
            hit=(ORD[p.argmax(axis=1)]==yy).all(axis=1);paid=hit*pp;diff=paid-base
            def group(m):
                return dict(n=int(m.sum()),baseline_roi=round(float(base[m].mean()),3),roi=round(float(paid[m].mean()),3),delta_points=round(float(diff[m].mean()),3))
            # Leave-one-day/venue and highest positive payout influence; no subset selection.
            day={str(k):group(d==k) for k in sorted(set(d))}
            venue={str(k):group(v==k) for k in sorted(set(v))}
            without_day=[group(d!=k)['delta_points'] for k in set(d) if (d!=k).any()]
            without_venue=[group(v!=k)['delta_points'] for k in set(v) if (v!=k).any()]
            keep=np.ones(len(ks),bool);keep[np.argmax(diff)]=False
            result[name]=dict(metrics=evaluate(p,yy,pp),changed_predictions=int((p.argmax(axis=1)!=q.argmax(axis=1)).sum()),
                gained_hits=int((hit&(base==0)).sum()),lost_hits=int((~hit&(base>0)).sum()),
                delta_points=round(float(diff.mean()),3),largest_positive_delta_yen=int(max(0,diff.max())),
                delta_excluding_largest_positive=group(keep)['delta_points'] if keep.any() else None,
                leave_one_day_delta_range=[min(without_day),max(without_day)] if without_day else None,
                leave_one_venue_delta_range=[min(without_venue),max(without_venue)] if without_venue else None,
                daily=day,venues=venue)
        results[label]=dict(n=len(ks),date_range=[ks[0][0],ks[-1][0]],days=len(set(d)),valid_ordinary_st=int(valid.sum()),total_st=int(valid.size),methods=result)
    print(json.dumps(dict(research_only=True,training_n=int(tr.sum()),cohorts=results,limitations=['same previously examined December cohort; descriptive sensitivity only','usual ST is shrunk prior-day 90-day estimate; no same-day results','fixed coefficient .12; no fitted ST adjustments or live model promotion','future test must be separate from this retrospective audit']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
