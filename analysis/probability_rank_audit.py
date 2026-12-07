"""Read-only rank, uncertainty, and calibration diagnostics on frozen forecasts."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np
from annual_order_audit import ORD,TRIOS,GROUP
dbpath,probpath,reportpath=sys.argv[1:]
z=np.load(probpath,allow_pickle=False);report=json.loads(Path(reportpath).read_text())
keys=[(d,int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);n=len(d);idx=np.arange(n)
cal=d<'2026-09-01';dev=(d>='2026-09-01')&(d<'2026-10-01');hold=d>='2026-10-01'
assert (cal.sum(),dev.sum(),hold.sum())==(9730,4553,9795)
truth={'3t':z['truth3t'],'3f':z['truth3f']}
markets={'3t':('3連単','３連単'),'3f':('3連複','３連複')}
settled={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for m,aliases in markets.items():
        a=defaultdict(set)
        for day,venue,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[day,venue,r].add((nums if m=='3t' else tuple(sorted(nums)),int(yen)))
        orders=ORD if m=='3t' else np.array(TRIOS)
        assert all(len(a[k])==1 and next(iter(a[k]))[0]==tuple(orders[truth[m][i]]) for i,k in enumerate(keys))
        settled[m]=np.array([next(iter(a[k]))[1] for k in keys])
    odds={}
    for (tab,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name) LIKE '%odds%'"):
        safe='"'+tab.replace('"','""')+'"';odds[tab]=db.execute('SELECT COUNT(*) FROM '+safe).fetchone()[0]
def stats(hit,pay,mask,k=1):
    count=int(mask.sum());h=hit&mask;paid=int(pay[h].sum());stake=100*count*k
    return dict(n=count,hits=int(h.sum()),hit_pct=round(100*h.sum()/count,3) if count else None,stake=stake,paid=paid,profit=paid-stake,roi=round(100*paid/stake,3) if stake else None,mean_hit_yen=round(paid/h.sum(),2) if h.any() else None)
periods={'calibration_jul_aug':cal,'selection_sep':dev,'evaluation_oct_dec':hold}
out={};detailed={}
for m,prefix in [('3t','t_'),('3f','f_')]:
    t=truth[m];pay=settled[m];models={}
    for k in sorted(z.files):
        if not k.startswith(prefix):continue
        name=k[len(prefix):];q=z[k].astype(float)
        assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1,atol=1e-6)
        # Stable tie break, report that identical probabilities share an arbitrary rank.
        ranked=np.argsort(-q,axis=1,kind='stable')
        rank=(ranked==t[:,None]).argmax(axis=1)+1
        top=q[idx,ranked[:,0]];second=q[idx,ranked[:,1]]
        concentration={'top_probability':top,'top_gap':top-second,'entropy':-np.sum(q*np.log(q.clip(1e-15)),axis=1)/np.log(q.shape[1]),'top3_mass':np.take_along_axis(q,ranked[:,:3],axis=1).sum(axis=1)}
        # Check top candidate consistency against previous report.
        prev=name if m=='3t' else name+'_marginal'
        assert abs(stats(rank==1,pay,hold)['roi']-report['models'][m][prev]['evaluation_oct_dec']['roi'])<.0011
        ranks={p:{str(j):stats(rank==j,pay,mask) for j in range(1,min(20,q.shape[1])+1)} for p,mask in periods.items()}
        cumulative={p:{str(j):stats(rank<=j,pay,mask,k=j) for j in (1,2,3,5,10,20)} for p,mask in periods.items()}
        strata={}
        for tag,a in concentration.items():
            edges=np.unique(np.quantile(a[cal],[.25,.5,.75]));bins=np.digitize(a,edges)
            strata[tag]={'edges':edges.tolist(),'groups':{str(b):{p:{'rank1':stats(rank==1,pay,mask&(bins==b)),'rank2':stats(rank==2,pay,mask&(bins==b)),'top3_coverage_pct':round(100*float((rank[mask&(bins==b)]<=3).mean()),3) if (mask&(bins==b)).any() else None} for p,mask in periods.items()} for b in range(len(edges)+1)}}
        venue={str(j):{str(r):stats(rank==r,pay,hold&(v==j)) for r in range(1,21)} for j in range(1,25)}
        # Diagnostic association only: probability vs realized frequency across all candidates,
        # and conditional winning payout. Missing losing-choice odds cannot be reconstructed.
        temp=report['calibration'][m][name]['temperature'];log=np.log(q.clip(1e-15))/temp;log-=log.max(axis=1,keepdims=True);qc=np.exp(log);qc/=qc.sum(axis=1,keepdims=True)
        pbins=[0,.005,.01,.02,.05,.1,.15,.2,.3,.5,1.00001];reliability=[]
        for lo,hi in zip(pbins[:-1],pbins[1:]):
            a=(qc[hold]>=lo)&(qc[hold]<hi);nh=int(a.sum());win=a[np.arange(hold.sum()),t[hold]]
            if not nh:continue
            reliability.append(dict(range=[lo,hi],candidates=nh,mean_probability_pct=round(100*float(qc[hold][a].mean()),4),realized_frequency_pct=round(100*win.sum()/nh,4),winning_mean_payout_yen=round(float(pay[hold][win].mean()),2) if win.any() else None))
        models[name]=dict(rank=ranks,cumulative=cumulative,uncertainty=strata,venue=venue,reliability=reliability,median_rank={p:float(np.median(rank[mask])) for p,mask in periods.items()},tie_top_pct=round(100*float((top==second).mean()),3))
    detailed[m]=models
    # Compact log, not an optimization or recommendation based on evaluation returns.
    out[m]={k:dict(rank_evaluation=a['rank']['evaluation_oct_dec'],cumulative_evaluation=a['cumulative']['evaluation_oct_dec'],median_rank=a['median_rank'],tie_top_pct=a['tie_top_pct'],uncertainty=a['uncertainty'] if k in ('A_current14','I_direct_trio','C_exhibition') else None) for k,a in models.items()}
result=dict(n=n,period_counts={k:int(mask.sum()) for k,mask in periods.items()},odds_tables=odds,limitations=['frozen forecasts; historical cohort already explored, no prospective evidence','rank ties broken by fixed combination order; exact top candidate checked against prior audit','top-k figures use k virtual equal-cost candidates and one winning payout; descriptive diagnostics not a selection strategy','payouts are observed winners only; no actual predeadline losing-candidate prices in this database','quantile cutoffs learned Jul-Aug; no model retraining, no new exhibition collection, no production change'])
Path('probability-rank-audit.json').write_text(json.dumps({**result,'models':detailed},ensure_ascii=False,indent=2))
# Keep log small, include every model rank 1-5 + cumulative and representative uncertainty.
print(json.dumps({**result,'models':{m:{k:{'rank':{r:{'hits':x['hits'],'hit_pct':x['hit_pct'],'roi':x['roi']} for r,x in a['rank_evaluation'].items() if int(r)<=5},'cumulative':{r:{'hit_pct':x['hit_pct'],'roi':x['roi']} for r,x in a['cumulative_evaluation'].items()},'median_rank':a['median_rank'],'tie_top_pct':a['tie_top_pct'],'uncertainty':{t:{'edges':b['edges'],'groups':{g:{'n':c['evaluation_oct_dec']['rank1']['n'],'rank1_roi':c['evaluation_oct_dec']['rank1']['roi'],'rank2_roi':c['evaluation_oct_dec']['rank2']['roi'],'top3_pct':c['evaluation_oct_dec']['top3_coverage_pct']} for g,c in b['groups'].items()}} for t,b in a['uncertainty'].items()} if a['uncertainty'] else None} for k,a in models.items()} for m,models in out.items()}},ensure_ascii=False))
