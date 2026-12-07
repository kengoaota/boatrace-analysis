"""Race-context model selector on frozen independent eight-model shadow forecasts.
Training Jul-Aug, selection Sep, evaluation Oct-Dec6. Research only."""
import sys,json,sqlite3
from pathlib import Path
from datetime import date,timedelta
from collections import defaultdict,Counter,deque
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from annual_order_audit import data
dbpath,expath,ledgerpath=sys.argv[1:]
ledger=json.loads(Path(ledgerpath).read_text())
names=['A_current14','B_skill_course','C_exhibition','D_equipment','E_venue','F_recent_form','G_independent_positions','H_ensemble']
assert len(ledger)==24078 and all(set(r['pred'])==set(names)==set(r['paid']) for r in ledger)
ledger.sort(key=lambda r:(r['day'],r['venue'],r['race']))
keys=[(r['day'],r['venue'],r['race']) for r in ledger];assert len(keys)==len(set(keys))
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    k,x,y,pay,_=data(db)
    kindex={a:i for i,a in enumerate(k)}
    ix=[kindex[a] for a in keys];x=x[ix];y=y[ix]
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    obs=defaultdict(dict)
    for d,v,r,l,t in db.execute('SELECT day,venue,race,lane,exhibition_time FROM exhibition'):
        obs[d,v,r][l]=t
times=np.array([[obs[k].get(l,np.nan) for l in range(1,7)] for k in keys],float)
assert np.isfinite(times).all(), 'missing exhibition in frozen cohort'
d=np.array([r['day'] for r in ledger]);v=np.array([r['venue'] for r in ledger]);race=np.array([r['race'] for r in ledger])
p=np.array([[[int(a)-1 for a in r['pred'][m].split('-')] for m in names] for r in ledger])
assert p.shape==(len(ledger),8,3)
paid=np.array([[r['paid'][m] for m in names] for r in ledger],float)
hit=np.array([[r['hits'][m] for m in names] for r in ledger],int)
assert np.array_equal(hit[:,:,0],(p==y[:,None,:]).all(axis=2))
assert np.array_equal(hit[:,:,1],(np.sort(p,axis=2)==np.sort(y[:,None,:],axis=2)).all(axis=2))
N=len(d);fit=(d<'2026-09-01');dev=(d>='2026-09-01')&(d<'2026-10-01');hold=d>='2026-10-01';assert min(fit.sum(),dev.sum(),hold.sum())>4000
# Racecard and exhibition features, not results, payouts or odds of current race.
rates=x[:,:,9:13];strength=rates[:,:,0];motor=rates[:,:,2];hull=rates[:,:,3]
tt=times-times.mean(axis=1,keepdims=True)
def gaps(a):return np.sort(a,axis=1)[:,-1]-np.sort(a,axis=1)[:,-2]
agreement_order=(p[:,:,None,:]==p[:,None,:,:]).all(axis=3).sum(axis=2)
ps=np.sort(p,axis=2);agreement_trio=(ps[:,:,None,:]==ps[:,None,:,:]).all(axis=3).sum(axis=2)
onehot=np.eye(6)[p]
context=np.column_stack([np.eye(24)[v-1],race/12,x[:,:,:13].reshape(N,-1),tt,tt.std(axis=1),np.ptp(tt,axis=1),gaps(-tt),rates.std(axis=1),strength[:,0]-strength[:,1:].max(axis=1),gaps(strength),np.ptp(motor,axis=1),np.ptp(hull,axis=1)])
consensus=np.column_stack([onehot.reshape(N,-1),agreement_order,agreement_trio,agreement_order.max(axis=1),agreement_trio.max(axis=1)])
# Prior completed days only. Never update history until all forecasts on that date are fixed.
# Use shrunk paired returns and hit rates, not the present race's result.
byday=defaultdict(list)
for i,a in enumerate(d):byday[a].append(i)
prior=np.zeros((N,8*4*3));national={};local={};daylist=[]
for day,ixs in sorted(byday.items()):
    day0=date.fromisoformat(day);valid=[a for a in daylist if date.fromisoformat(a)>=day0-timedelta(days=30)]
    for i in ixs:
        values=[]
        for span in (7,30):
            dates=[a for a in valid if date.fromisoformat(a)>=day0-timedelta(days=span)]
            for vv in (None,int(v[i])):
                z=[national[a] if vv is None else local.get((a,vv)) for a in dates]
                z=[a for a in z if a is not None]
                if z:
                    n=sum(a[0] for a in z);total=sum(a[1] for a in z);h3=sum(a[2] for a in z);hf=sum(a[3] for a in z)
                    values.extend((total/(n+30)).tolist());values.extend((h3/(n+30)).tolist());values.extend((hf/(n+30)).tolist())
                else:values.extend([0.]*24)
        prior[i]=values
    def aggregate(ii):
        return (len(ii),np.minimum(paid[ii],2000).sum(axis=0)/200,hit[ii,:,0].sum(axis=0),hit[ii,:,1].sum(axis=0))
    national[day]=aggregate(ixs)
    for vv in set(v[ixs]):
        ii=[i for i in ixs if v[i]==vv];local[day,int(vv)]=aggregate(ii)
    daylist.append(day)
F={'context':context,'agreement':consensus,'context_agreement':np.column_stack([context,consensus]),'prior_history':prior,'all':np.column_stack([context,consensus,prior])}
# Equal cost per model; compare fixed methods, prior-day heuristics, and shallow
# independently fitted reward / hit-score predictors. No tuning on holdout.
choices={m:np.full(N,j,int) for j,m in enumerate(names)}
choices['prior_7d_national']=prior[:,:8].argmax(axis=1)
choices['prior_30d_venue']=prior[:,72:80].argmax(axis=1)
scores={}
for key,z in F.items():
    for objective in ('capped_return','raw_return','hit_score'):
        if objective=='capped_return':target=np.minimum(paid,2000)/200
        elif objective=='raw_return':target=paid/200
        else:target=hit[:,:,0]+hit[:,:,1]
        q=[]
        for j in range(8):
            model=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,learning_rate=.06,l2_regularization=10,min_samples_leaf=180,early_stopping=False,random_state=20261208)
            model.fit(z[fit],target[fit,j])
            q.append(model.predict(z))
        name=key+'_'+objective;scores[name]=np.stack(q,axis=1)
        choices[name]=scores[name].argmax(axis=1)
def stats(c,m):
    n=int(m.sum())
    if not n:return None
    i=np.where(m)[0];a=c[i];payout=int(paid[i,a].sum());h=hit[i,a]
    return dict(n=n,stake=200*n,paid=payout,profit=payout-200*n,roi=round(payout/(2*n),2),hits3t=int(h[:,0].sum()),hits3f=int(h[:,1].sum()),selected_counts={names[j]:int(cn) for j,cn in sorted(Counter(a).items())})
periods={'fit_jul_aug':fit,'selection_sep':dev,'evaluation_oct_dec':hold,'all_evaluation':~fit}
report={k:{m:stats(c,mask) for m,mask in periods.items()} for k,c in choices.items()}
# Select among all fixed and learned selectors using September only.
selected=max(choices,key=lambda k:report[k]['selection_sep']['roi'])
learned=max(scores,key=lambda k:report[k]['selection_sep']['roi'])
c=choices[selected];base=choices[names[0]]
def monthly(c):return {m:stats(c,np.char.startswith(d,m)) for m in sorted(set(a[:7] for a in d)) if m>='2026-09'}
# Paired day-block bootstrap; only holdout.
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
def ci(c):
    delta=paid[np.arange(N),c]-paid[:,0]
    a=np.array([[delta[d==day].sum(),(d==day).sum()] for day in days]);b=a[draw].sum(axis=1)
    return np.round(np.quantile(b[:,0]/(2*b[:,1]),[.025,.975]),2).tolist()
# Context-stratified diagnostics. Quantile thresholds frozen on training only.
any_t=hit[:,:,0].any(axis=1);any_f=hit[:,:,1].any(axis=1)
variables={'skill_gap':gaps(strength),'exhibition_spread':np.ptp(times,axis=1),'motor_spread':np.ptp(motor,axis=1),'inner_skill_advantage':strength[:,0]-strength[:,1:].max(axis=1),'trio_consensus':agreement_trio.max(axis=1),'order_consensus':agreement_order.max(axis=1)}
def subgroup(mask):
    n=int(mask.sum())
    if not n:return None
    return dict(n=n,all_miss3t_pct=round(100*float((~any_t[mask]).mean()),2),all_miss3f_pct=round(100*float((~any_f[mask]).mean()),2),roi={m:stats(choices[m],mask)['roi'] for m in names},selector_roi=stats(c,mask)['roi'])
groups={}
for name,a in variables.items():
    edges=np.unique(np.quantile(a[fit],[1/3,2/3]));bins=np.digitize(a,edges)
    groups[name]=dict(edges=edges.tolist(),groups={str(j):subgroup(hold&(bins==j)) for j in range(len(edges)+1)})
venue={str(j):subgroup(hold&(v==j)) for j in range(1,25)}
# No future result in any selector feature. A theoretical outcome oracle remains diagnostic.
oracle=round(float(paid[hold].max(axis=1).sum()/(2*hold.sum())),2)
out=dict(n=N,fit_n=int(fit.sum()),selection_n=int(dev.sum()),evaluation_n=int(hold.sum()),selected=selected,selected_learned=learned,methods=report,selected_ci95=ci(c),learned_ci95=ci(choices[learned]),monthly={k:monthly(choices[k]) for k in dict.fromkeys([names[0],selected,learned])},groups=groups,venue=venue,oracle_roi=oracle,limitations=['eight frozen forecasts from previously explored historical cohort; no prospective validation','selector trained July-August, chosen September, evaluated Oct-Dec6','previous-day outcomes assumed available next calendar day; exact intraday timestamps unavailable before Dec1','historical exhibition data reconstructed, exact predeadline availability not proven','no odds as features, virtual stakes only; no production changes','all-miss group ROI is descriptive, not a new selection rule'])
Path('context-selector-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({**out,'methods':{k:{m:{a:b for a,b in z.items() if a!='selected_counts'} for m,z in v.items() if m!='fit_jul_aug'} for k,v in report.items()},'venue':{v:{'n':a['n'],'selector_roi':a['selector_roi'],'base_roi':a['roi'][names[0]]} if a else None for v,a in venue.items()}},ensure_ascii=False))
