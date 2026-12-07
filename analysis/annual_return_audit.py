"""Finite retrospective research grid; no live selection or model promotion."""
import json,sqlite3,sys
import numpy as np
from annual_order_audit import data,fit,ORD,GROUP,TRAIN_END

def probabilities(x,w):
    z=np.exp(np.clip(np.stack([x@a for a in w],axis=1),-30,30))
    i,j,k=ORD.T
    q=z[:,0,i]/z[:,0].sum(axis=1)[:,None]
    q*=z[:,1,j]/(z[:,1].sum(axis=1)[:,None]-z[:,1,i])
    q*=z[:,2,k]/(z[:,2].sum(axis=1)[:,None]-z[:,2,i]-z[:,2,j])
    assert np.allclose(q.sum(axis=1),1)
    return q

def main():
    with sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True) as db:
        keys,x,y,pay,coverage=data(db)
    dates=np.array([k[0] for k in keys]); v=np.array([k[1] for k in keys])
    train=dates<=TRAIN_END
    w=[fit(x[train],y[train],j) for j in range(3)]
    d=dates[~train];v=v[~train];y=y[~train];pay=pay[~train]
    q=probabilities(x[~train],w); n=len(d); idx=np.arange(n)
    truth=(ORD[None,:,:]==y[:,None,:]).all(axis=2).argmax(axis=1)
    cal=d<'2026-08-01'; dev=(d>='2026-08-01')&(d<'2026-10-01'); test=d>='2026-10-01'
    assert min(cal.sum(),dev.sum(),test.sum())>1000
    month=d.astype('U7')
    # Estimate historical payout conditional on a correct prediction from July only.
    # Pool probability buckets and first lane; cap extreme calibration payouts to
    # reduce variance; actual evaluation payouts remain uncapped.
    edges=np.array([0,.001,.003,.007,.015,.03,.06,.1,.2,.4,1.01])
    bins=np.clip(np.searchsorted(edges,q,side='right')-1,0,len(edges)-2)
    cb=bins[idx,truth][cal]; first=ORD[truth[cal],0]
    pcap=np.minimum(pay[cal],np.quantile(pay[cal],.98))
    avg=float(pcap.mean())
    bg=np.array([(pcap[cb==b].sum()+20*avg)/((cb==b).sum()+20) for b in range(len(edges)-1)])
    est=np.zeros((len(edges)-1,6))
    for b in range(len(edges)-1):
        for f in range(6):
            m=(cb==b)&(first==f)
            est[b,f]=(pcap[m].sum()+40*bg[b])/(m.sum()+40)
    expected=q*est[bins,ORD[:,0][None,:]]
    ranked=np.argsort(-q,axis=1,kind='stable')
    direct=ranked[:,0]
    trio=np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1)
    separate=np.where(GROUP[None,:]==trio.argmax(axis=1)[:,None],q,-1).argmax(axis=1)
    def value_candidate(top):
        rr=ranked[:,:top]
        return rr[idx,expected[idx[:,None],rr].argmax(axis=1)]
    candidates={'123':np.zeros(n,int),'joint':direct,'separate':separate,'rank2':ranked[:,1],'rank3':ranked[:,2],'historical_value_top3':value_candidate(3),'historical_value_top6':value_candidate(6),'historical_value_top12':value_candidate(12)}
    def eval_(c,mask,ci=False):
        count=int(mask.sum())
        if not count:return dict(n=0,roi=None)
        win=c==truth; paid=np.where(win,pay,0)
        a=paid[mask]; h=win[mask]
        out=dict(n=count,hits=int(h.sum()),hit_pct=round(100*h.mean(),3),stake=count*100,paid=int(a.sum()),roi=round(float(a.mean()),3),mean_hit_payout=round(float(a[h].mean()),2) if h.any() else None,largest_payout_share=round(float(a.max()/a.sum()),4) if a.sum() else None)
        if ci:
            days=np.unique(d[mask])
            sums=np.array([paid[mask&(d==day)].sum() for day in days]); counts=np.array([(mask&(d==day)).sum() for day in days])
            rng=np.random.default_rng(20261207); r=rng.integers(0,len(days),size=(2000,len(days)))
            rois=sums[r].sum(axis=1)/counts[r].sum(axis=1)
            out['day_bootstrap_95pct']=[round(float(t),3) for t in np.quantile(rois,[.025,.975])]
        return out
    def dev_score(c,m):
        a=eval_(c,m&dev)
        if a['n']<500:return None
        months=[eval_(c,m&dev&(month==s)) for s in ('2026-08','2026-09')]
        if any(a['n']<150 for a in months):return None
        return min(a['roi'] for a in months),a['roi']
    grids={}
    def add(family,name,c,m):
        score=dev_score(c,m)
        if score is not None:grids.setdefault(family,[]).append((score,name,c,m))
    allmask=np.ones(n,bool)
    # Round 1: raw order method and confidence concentration.
    for name,c in candidates.items():
        add('1_order',name,c,allmask)
        conf=q[idx,c]
        for quant in (.25,.5,.75):
            threshold=np.quantile(conf[cal],quant)
            add('1_order',f'{name}:confidence_ge_july_q{quant}',c,conf>=threshold)
    # Round 2: historical payout association, never using a race's final payout to decide.
    for name,c in candidates.items():
        if name=='123':continue
        value=expected[idx,c]
        for quant in (.0,.25,.5,.75):
            threshold=np.quantile(value[cal],quant)
            add('2_historical_value',f'{name}:historical_value_ge_july_q{quant}',c,value>=threshold)
    # Round 3: venue consistency from July, requiring minimum samples and shrinkage.
    for name,c in candidates.items():
        pool=eval_(c,cal)['roi']
        venue_roi={}
        for j in range(1,25):
            r=eval_(c,cal&(v==j))
            if r['n']>=100:venue_roi[j]=(r['n']*r['roi']+150*pool)/(r['n']+150)
        for cutoff in (75,85,95,100):
            allowed=[j for j,r in venue_roi.items() if r>=cutoff]
            add('3_venue',f'{name}:july_shrunk_venue_ge_{cutoff}',c,np.isin(v,allowed))
    # Freeze selection using August-September only; do not reselect on test.
    selected={}
    for family,items in grids.items():
        score,name,c,m=max(items,key=lambda a:(a[0],a[1]))
        selected[family]=(score,name,c,m)
    overall=max(selected.values(),key=lambda a:(a[0],a[1]))
    def summary(item):
        score,name,c,m=item
        final=eval_(c,m&test,True)
        return dict(rule=name,development=eval_(c,m&dev),development_min_month_roi=score[0],final=final,final_monthly={s:eval_(c,m&test&(month==s)) for s in sorted(set(month[test]))},same_final_cohort_123=eval_(candidates['123'],m&test),passes_point_100=bool(final['n']>=500 and final['roi']>100),passes_ci_100=bool(final['n']>=500 and final['day_bootstrap_95pct'][0]>100) if final['n'] else False)
    result=dict(research_only=True,source_release='unified-db-47743891460-1',train_n=int(train.sum()),calibration_july_n=int(cal.sum()),development_aug_sep_n=int(dev.sum()),final_oct_dec_n=int(test.sum()),tested_valid_rules={k:len(a) for k,a in grids.items()},raw_baselines={name:eval_(c,test,True) for name,c in candidates.items() if name in ('123','joint','separate')},rounds={k:summary(a) for k,a in selected.items()},preselected_overall=summary(overall),limitations=['retrospective: prior baseline aggregates for final interval were already viewed','minimum sample development 500 and 150 per month; thresholds chosen only before final interval','historical conditional payout is not a current quote; no contemporaneous odds','single winner complete consistent archived programs only; no live promotion'])
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
