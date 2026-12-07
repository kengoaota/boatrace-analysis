"""Race-context model selector on frozen independent eight-model shadow forecasts.
Training Jul-Aug, selection Sep, evaluation Oct-Dec6. Research only."""
import sys,json,sqlite3,itertools,re,unicodedata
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

# Reconstruct settlement components; no current payout enters a feature.
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    win3f=defaultdict(set)
    for day,venue,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN ('3連複','３連複') AND yen>0"):
        a=tuple(sorted(int(i)-1 for i in re.findall('[1-6]',unicodedata.normalize('NFKC',c))))
        if len(a)==len(set(a))==3:win3f[day,venue,r].add((a,yen))
    odds_schema={}
    for (tab,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name) LIKE '%odds%'"):
        safe='"'+tab.replace('"','""')+'"'
        odds_schema[tab]={'columns':[a[1] for a in db.execute('PRAGMA table_info('+safe+')')],'rows':db.execute('SELECT COUNT(*) FROM '+safe).fetchone()[0]}
pt=pay[ix];pf=np.array([next(iter(win3f[k]))[1] for k in keys]);assert all(len(win3f[k])==1 and next(iter(win3f[k]))[0]==tuple(sorted(y[j])) for j,k in enumerate(keys))
p3t=pt[:,None]*hit[:,:,0];p3f=pf[:,None]*hit[:,:,1]
assert np.array_equal(p3t+p3f,paid)
# Quantile thresholds fixed on Jul-Aug. Subgroup estimates shrink to parent
# using pseudo-counts; prevent a small venue cell from dominating.
variables=[gaps(strength),np.ptp(times,axis=1),np.ptp(motor,axis=1),strength[:,0]-strength[:,1:].max(axis=1),agreement_trio.max(axis=1)]
edges=[np.unique(np.quantile(z[fit],[1/3,2/3])) for z in variables]
bins=np.column_stack([np.digitize(z,e) for z,e in zip(variables,edges)])
# For payout decomposition estimate conditional winning payout and probability
# separately, with shrinkage on hits and samples. Each target fitted on Jul-Aug.
def aggregate(mask):
    n=int(mask.sum())
    return n,hit[mask].sum(axis=0).astype(float),np.stack([p3t[mask].sum(axis=0),p3f[mask].sum(axis=0)],axis=1).astype(float),np.minimum(paid[mask],2000).sum(axis=0)/200
def root_est(a):
    n,h,p,c=a
    return h/n,p/np.maximum(h,1),c/n
def shrink(a,parent,alpha):
    n,h,p,c=a;ph,pp,pc=parent
    hp=(h+alpha*ph)/(n+alpha)
    # use expected parent hits as payout prior
    pseudo=np.maximum(alpha*ph,1)
    ep=(p+pseudo*pp)/(h+pseudo)
    cp=(c+alpha*pc)/(n+alpha)
    return hp,ep,cp
root=root_est(aggregate(fit))
levels={'venue':((),),'venue_exhibition':((1,),),'venue_skill':((0,3),),'venue_consensus':((4,),),'venue_equipment':((2,),),'venue_all':((0,1,2,3,4),)}
# precompute cell training aggregates once
venue_ag={j:aggregate(fit&(v==j)) for j in range(1,25)}
families={}
for name,(cols,) in levels.items():
    # Use national context prior plus venue prior, then local context.
    global_ag={};local_ag={};groups=defaultdict(list)
    for i in range(N):
        g=tuple(int(bins[i,j]) for j in cols);groups[int(v[i]),g].append(i)
    for vv,g in groups:
        if g not in global_ag:
            m=fit.copy()
            for j,b in zip(cols,g):m&=bins[:,j]==b
            global_ag[g]=aggregate(m)
        m=fit&(v==vv)
        for j,b in zip(cols,g):m&=bins[:,j]==b
        local_ag[vv,g]=aggregate(m)
    families[name]=(global_ag,local_ag,groups)
def score_grid(family,alpha):
    ga,la,groups=families[family]
    hp=np.zeros((N,8,2));ep=np.zeros_like(hp);cp=np.zeros((N,8))
    for (vv,g),ixs in groups.items():
        ve=shrink(venue_ag[vv],root,alpha)
        ge=shrink(ga[g],root,alpha)
        # combine independent marginal priors; shrink again into venue-context cell
        parent=tuple((a+b)/2 for a,b in zip(ve,ge))
        z=ve if family=='venue' else shrink(la[vv,g],parent,alpha)
        hp[ixs]=z[0];ep[ixs]=z[1];cp[ixs]=z[2]
    return hp,ep,cp
def stats(choice,mask):
    n=int(mask.sum())
    if not n:return dict(n=0,roi=None)
    i=np.where(mask)[0];a=choice[i];h=hit[i,a];tt=p3t[i,a];ff=p3f[i,a];total=int((tt+ff).sum())
    return dict(n=n,stake=200*n,paid=total,profit=total-200*n,roi=round(total/(2*n),2),roi3t=round(float(tt.sum()/n),2),roi3f=round(float(ff.sum()/n),2),hit3t_pct=round(100*float(h[:,0].mean()),2),hit3f_pct=round(100*float(h[:,1].mean()),2),mean_hit3t_yen=round(float(tt[h[:,0]>0].mean()),2) if h[:,0].any() else None,mean_hit3f_yen=round(float(ff[h[:,1]>0].mean()),2) if h[:,1].any() else None,largest_race_share=round(float((tt+ff).max()/total),4) if total else None,methods={names[j]:int(z) for j,z in sorted(Counter(a).items())})
rules={};allmask=np.ones(N,bool)
for j,m in enumerate(names):rules[m]=(np.full(N,j,int),allmask)
for family,alpha in itertools.product(families,(50,150,400)):
    hp,ep,cp=score_grid(family,alpha)
    # Historical expected payout conditional on a hit is not a current odds quote.
    for obj,score in [('hit',hp.sum(axis=2)),('return', (hp*ep).sum(axis=2)/200),('capped',cp)]:
        choice=score.argmax(axis=1);name=f'{family}_{alpha}_{obj}'
        rules[name]=(choice,allmask)
        if obj in ('return','capped'):
            value=score[np.arange(N),choice]
            # Fixed thresholds estimated on train; test no more than 3 coverages.
            for q in (.25,.5,.75):
                rules[f'{name}_q{q}']=(choice,value>=np.quantile(value[fit],q))
periods={'selection_sep':dev,'evaluation_oct_dec':hold}
report={k:{p:stats(c,m&mask) for p,mask in periods.items()} for k,(c,m) in rules.items()}
# Select full-coverage policy and partial-coverage research policy separately.
eligible=[k for k,a in report.items() if a['selection_sep']['n']>=1000]
full=[k for k in eligible if report[k]['selection_sep']['n']==int(dev.sum())]
selected=max(full,key=lambda k:report[k]['selection_sep']['roi'])
filtered=max(eligible,key=lambda k:report[k]['selection_sep']['roi'])
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
def detail(k):
    c,m=rules[k];mask=m&hold
    vals=paid[np.arange(N),c]
    daily=np.array([[vals[mask&(d==a)].sum(),(mask&(d==a)).sum(),(vals-paid[:,0])[mask&(d==a)].sum()] for a in days]);z=daily[draw].sum(axis=1);valid=z[:,1]>0
    return dict(name=k,**report[k],evaluation_coverage=round(100*mask.sum()/hold.sum(),2),same_cohort_A=stats(rules[names[0]][0],mask),roi_ci95=np.round(np.quantile(z[valid,0]/(2*z[valid,1]),[.025,.975]),2).tolist(),delta_ci95=np.round(np.quantile(z[valid,2]/(2*z[valid,1]),[.025,.975]),2).tolist(),monthly={a:stats(c,m&np.char.startswith(d,a)) for a in sorted(set(x[:7] for x in d)) if a>='2026-09'},venues={str(j):stats(c,mask&(v==j)) for j in range(1,25)})
out=dict(n=N,fit_n=int(fit.sum()),selection_n=int(dev.sum()),evaluation_n=int(hold.sum()),tested=len(rules),selected_full=detail(selected),selected_filtered=detail(filtered),baseline=detail(names[0]),best_fixed={m:report[m] for m in names},top_selection=[dict(name=k,**report[k]) for k in sorted(eligible,key=lambda k:report[k]['selection_sep']['roi'],reverse=True)[:10]],odds_schema=odds_schema,limitations=['same previously explored historical period; no new prospective evidence','training Jul-Aug, selection Sep, evaluation Oct-Dec6; no current payouts or odds in selectors','estimated conditional winning payout is historical, not a predeadline price','filtered selection requires >=1000 Sep races, evaluation coverage may differ','historical exhibition availability not proven; no production changes; virtual only'])
Path('hierarchical-selector-audit.json').write_text(json.dumps({**out,'all_rules':report,'quantile_edges':[a.tolist() for a in edges]},ensure_ascii=False,indent=2))
print(json.dumps({**out,'selected_full':{k:v for k,v in out['selected_full'].items() if k!='venues'},'selected_filtered':{k:v for k,v in out['selected_filtered'].items() if k!='venues'},'baseline':{k:v for k,v in out['baseline'].items() if k!='venues'},'top_selection':[{ 'name':a['name'],'sep':a['selection_sep']['roi'],'evaluation':a['evaluation_oct_dec']['roi'],'n':a['evaluation_oct_dec']['n']} for a in out['top_selection']]},ensure_ascii=False))
