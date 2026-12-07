"""Independent ordered/unordered probability audit; no live decisions."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from datetime import date
from collections import defaultdict,deque
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from annual_order_audit import data,ORD,fit,GROUP,TRIOS
from annual_form_audit import histories,relative
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0,str(Path(sys.argv[3]).resolve()))
from model.exhibition14_features import shape_and_raw,past_row,extra
dbpath,expath,code,state=sys.argv[1:]
w=json.loads((Path(state)/'weights.json').read_text())
assert w['training_n']==27459 and w['training_end']=='2026-06-30'
W=np.asarray(w['weights'])
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    keys,x,y,p3t,_=data(db)
    hist,matched=histories(db,keys)
    payouts=defaultdict(set)
    for d,v,r,c,p in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-01-01' AND market IN ('3連複','３連複') AND yen>0"):
        a=tuple(sorted(int(i)-1 for i in re.findall('[1-6]',unicodedata.normalize('NFKC',c))))
        if len(a)==len(set(a))==3:payouts[d,v,r].add((a,p))
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    rows=defaultdict(dict)
    for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition ORDER BY day,venue,race,lane'):
        rows[d,v,r][l]=(reg,t)
ix=[i for i,k in enumerate(keys) if matched[i] and set(rows[k])==set(range(1,7)) and len(payouts[k])==1 and next(iter(payouts[k]))[0]==tuple(sorted(y[i]))]
keys=[keys[i] for i in ix];x=x[ix];hist=hist[ix];y=y[ix];p3t=p3t[ix];p3f=np.array([next(iter(payouts[k]))[1] for k in keys])
dd=np.array([k[0] for k in keys]);vv=np.array([k[1] for k in keys])
times=np.array([[rows[k][l][1] for l in range(1,7)] for k in keys]);shape,raw=shape_and_raw(times)
past=np.zeros((len(keys),6,5));requests=defaultdict(list);byday=defaultdict(list)
for i,k in enumerate(keys):requests[k[0]].append(i)
for k,b in rows.items():
    if set(b)==set(range(1,7)):byday[k[0]].append((k,b))
rider=defaultdict(deque);local=defaultdict(deque)
def sums(q,day):
    while q and q[0][0]<day-14:q.popleft()
    return sum(z[1] for z in q),len(q)
for d in sorted(set(requests)|set(byday)):
    day=date.fromisoformat(d).toordinal()
    for i in requests[d]:
        k=keys[i]
        for l in range(1,7):
            reg=rows[k][l][0];a,n=sums(rider[reg],day);b,m=sums(local[reg,k[1]],day)
            past[i,l-1]=past_row(raw[i,l-1],a,n,b,m)
    for k,b in byday[d]:
        tm=sum(z[1] for z in b.values())/6
        for l,(reg,t) in b.items():
            z=(day,(tm-t)/.1);rider[reg].append(z);local[reg,k[1]].append(z)
x=np.concatenate([x,extra(times,past)],axis=2);assert x.shape[2]==173

# Independent feature families. All models use the same complete race cohort.
# Course-specific rider form from previous dates only, never same-day results.
short=np.zeros((len(keys),6,12));rq=defaultdict(list);history=defaultdict(deque);course=defaultdict(deque)
for i,k in enumerate(keys):rq[k[0]].append(i)
def form(q,t,span):
    while q and q[0][0]<t-90:q.popleft()
    a=[z for z in q if z[0]>=t-span];n=len(a)
    return [sum(z[1]-1/6 for z in a)/(n+12),sum(z[2]-.5 for z in a)/(n+12),np.log1p(n)/5]
for d in sorted(rq):
    t=date.fromisoformat(d).toordinal()
    for i in rq[d]:
        k=keys[i]
        for l in range(1,7):
            reg=rows[k][l][0]
            short[i,l-1]=form(history[reg],t,7)+form(history[reg],t,30)+form(history[reg],t,90)+form(course[reg,l],t,90)
    for i in rq[d]:
        k=keys[i]
        for l in range(1,7):
            reg=rows[k][l][0];z=(t,int(y[i,0]==l-1),int(l-1 in y[i]))
            history[reg].append(z);course[reg,l].append(z)
train=dd<='2026-06-30';dev=(dd>='2026-07-01')&(dd<'2026-10-01');hold=dd>='2026-10-01';test=~train
assert min(int(train.sum()),int(dev.sum()),int(hold.sum()))>5000
# Only evaluate on July onward, no in-sample returns presented as evidence.
yall=y; y=y[test];p3t=p3t[test];p3f=p3f[test];dd=dd[test];vv=vv[test];dev=dev[test];hold=hold[test]
def probs(z):
    z=np.exp(np.clip(z,-30,30));i,j,k=ORD.T
    q=z[:,0,i]/z[:,0].sum(axis=1)[:,None]
    q*=z[:,1,j]/(z[:,1].sum(axis=1)[:,None]-z[:,1,i])
    q*=z[:,2,k]/(z[:,2].sum(axis=1)[:,None]-z[:,2,i]-z[:,2,j])
    assert np.allclose(q.sum(axis=1),1)
    return q
qs={'A_current14':probs(np.stack([x[test]@a for a in W],axis=1))}
weights={}
def linear(name,z):
    z=np.ascontiguousarray(z);w=[fit(z[train],yall[train],j) for j in range(3)]
    qs[name]=probs(np.stack([z[test]@a for a in w],axis=1))
    weights[name]=np.asarray(w).tolist()
def rel(a):return np.concatenate([a,a-a.mean(axis=1,keepdims=True)],axis=2)
lane=x[:,:,:6];venue=x[:,:,13:157];rates=x[:,:,9:13]
# B rider skill/grade and historical course-specific form; C timing alone with lane;
# D equipment alone with lane; E venue/lane context; F prior-day performance form.
linear('B_skill_course',np.concatenate([lane,x[:,:,6:11],rel(short[:,:,9:12])],axis=2))
linear('C_exhibition',np.concatenate([lane,shape,rel(past)],axis=2))
linear('D_equipment',np.concatenate([lane,rel(rates[:,:,2:4]),x[:,:,158:159]],axis=2))
linear('E_venue',np.concatenate([lane,venue],axis=2))
linear('F_recent_form',np.concatenate([lane,rel(hist),rel(short)],axis=2))
# G: distinct nonlinear learner, independently estimates each finishing position,
# then normalizes products across the 120 legal ordered outcomes.
z=np.concatenate([lane,x[:,:,6:13],rel(rates),shape,rel(past),rel(hist),rel(short),np.broadcast_to(np.eye(24)[np.array([k[1]-1 for k in keys])][:,None,:],(len(keys),6,24))],axis=2)
a=z[train].reshape(-1,z.shape[2]);b=z[test].reshape(-1,z.shape[2]);pp=[]
for j in range(3):
    target=(np.arange(6)[None,:]==yall[train,j,None]).astype(int).ravel()
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,l2_regularization=5,min_samples_leaf=100,early_stopping=False,random_state=20261207)
    model.fit(a,target)
    pp.append(model.predict_proba(b)[:,1].reshape(-1,6).clip(1e-8,1))
i,j,k=ORD.T;q=pp[0][:,i]*pp[1][:,j]*pp[2][:,k];q/=q.sum(axis=1,keepdims=True);qs['G_independent_positions']=q
# H: equal-probability ensemble; no tuning to October-December.
qs['H_ensemble']=np.mean(list(qs.values()),axis=0)

# Verify reproduced forecasts against the frozen ledger before comparing markets.
old=json.loads(Path(sys.argv[0]).resolve().parent.parent.joinpath('shadow','independent-shadow-ledger.json').read_text())
oldmap={(r['day'],r['venue'],r['race']):r for r in old}
testkeys=[k for k,t in zip(keys,test) if t]
assert len(testkeys)==len(oldmap)==24078
names=list(qs);n=len(y);ii=np.arange(n)
truth=(ORD[None,:,:]==y[:,None,:]).all(axis=2).argmax(axis=1)
truthf=GROUP[truth];trios=np.asarray(TRIOS)
for m,q in qs.items():
    predicted=ORD[q.argmax(axis=1)]
    assert all(oldmap[k]['pred'][m]=='-'.join(str(int(a)+1) for a in predicted[i]) for i,k in enumerate(testkeys)),('frozen prediction differs',m)
qf={m:np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1) for m,q in qs.items()}
# A separate direct 20-category conditional logit: summed boat features, within-set
# extrema and pairwise spread. Fit only Jan-Jun, independent of ordered likelihood.
z=np.concatenate([lane,x[:,:,6:13],shape,rel(past),rel(hist),rel(short)],axis=2)
def set_features(z):
    # float32 storage limits memory; convert loss accumulations to float64
    a=z[:,trios,:]
    return np.concatenate([a.mean(axis=2),a.max(axis=2)-a.min(axis=2)],axis=2).astype(np.float32)
# Add venue-lane interactions through selected lane indicator x venue. Centered features
# across candidate sets are optional because conditional softmax cancels common terms.
zt=set_features(z[train])
zf=set_features(z[test])
yf_train=(np.sort(yall[train],axis=1)[:,None,:]==trios[None,:,:]).all(axis=2).argmax(axis=1)
idx=np.arange(len(zt));penalty=.008
def set_loss(w):
    logits=zt@w;norm=logsumexp(logits,axis=1);prob=np.exp(logits-norm[:,None])
    prob[idx,yf_train]-=1
    return float(np.mean(norm-logits[idx,yf_train])+penalty*np.dot(w,w)),np.einsum('nl,nld->d',prob,zt,optimize=True)/len(zt)+2*penalty*w
res=minimize(set_loss,np.zeros(zt.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
if not res.success:raise RuntimeError(str(res.message))
zz=zf@res.x;qf['I_direct_trio']=np.exp(zz-logsumexp(zz,axis=1)[:,None])
del zt,zf,z
# Preserve each probability vector as derived research predictions (not raw exhibition).
for a in list(qs.values())+list(qf.values()):
    assert np.isfinite(a).all() and np.allclose(a.sum(axis=1),1)
cal=dd<'2026-09-01';select=(dd>='2026-09-01')&(dd<'2026-10-01');evaluation=hold
assert (cal.sum(),select.sum(),evaluation.sum())==(9730,4553,9795)
periods={'selection_sep':select,'evaluation_oct_dec':evaluation,'jul_dec_all':np.ones(n,bool)}
# Temperature calibration is fit only Jul-Aug; no effect on top prediction order.
from scipy.optimize import minimize_scalar
def calibrated(q,truth):
    log=np.log(q.clip(1e-15))
    def transform(t):
        z=log/t
        return np.exp(z-logsumexp(z,axis=1)[:,None])
    opt=minimize_scalar(lambda t:-np.log(transform(t)[ii[cal],truth[cal]].clip(1e-15)).mean(),bounds=(.5,3),method='bounded')
    return transform(opt.x),float(opt.x)
def reliability(q,truth,mask):
    c=q.argmax(axis=1);conf=q[ii,c];h=c==truth
    edges=np.array([0,.05,.1,.15,.2,.3,.4,.5,.7,1.000001])
    rows=[];ece=0
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=mask&(conf>=lo)&(conf<hi)
        if m.any():
            a=float(conf[m].mean());b=float(h[m].mean());count=int(m.sum());ece+=count*abs(a-b)
            rows.append(dict(n=count,range=[lo,hi],predicted_pct=round(a*100,3),actual_pct=round(b*100,3)))
    trueprob=q[ii,truth]
    return dict(logloss=round(float(-np.log(trueprob[mask].clip(1e-15)).mean()),6),brier=round(float((np.sum(q[mask]**2,axis=1)-2*trueprob[mask]+1).mean()),6),ece_pct=round(100*ece/mask.sum(),3),bins=rows)
def metrics(c,truth,payout,mask):
    h=(c==truth)&mask;count=int(mask.sum());a=int(payout[h].sum())
    return dict(n=count,hits=int(h.sum()),hit_pct=round(100*h.sum()/count,3),stake=100*count,paid=a,profit=a-100*count,roi=round(a/count,3),mean_hit_payout=round(a/h.sum(),2) if h.any() else None)
candidates_t={m:q.argmax(axis=1) for m,q in qs.items()}
candidates_f={m+'_marginal':q.argmax(axis=1) for m,q in qf.items()}
candidates_f.update({m+'_same_order':GROUP[c] for m,c in candidates_t.items()})
# Compare two markets independently, without contemporaneous odds or payout features.
report={};calibrations={}
for market,probs,cand,t,payout in [('3t',qs,candidates_t,truth,p3t),('3f',qf,candidates_f,truthf,p3f)]:
    report[market]={m:{k:metrics(c,t,payout,mask) for k,mask in periods.items()} for m,c in cand.items()}
    calibrations[market]={}
    for m,q in probs.items():
        qc,temp=calibrated(q,t)
        calibrations[market][m]=dict(temperature=round(temp,5),raw_selection=reliability(q,t,select),calibrated_selection=reliability(qc,t,select),raw_evaluation=reliability(q,t,evaluation),calibrated_evaluation=reliability(qc,t,evaluation))
# Preselect separate fixed methods using September only, by probability loss and
# by observed ROI separately. No final-period selection.
select_t_prob=min(qs,key=lambda m:calibrations['3t'][m]['calibrated_selection']['logloss'])
select_f_prob=min(qf,key=lambda m:calibrations['3f'][m]['calibrated_selection']['logloss'])+'_marginal'
select_t_roi=max(candidates_t,key=lambda m:report['3t'][m]['selection_sep']['roi'])
select_f_roi=max(candidates_f,key=lambda m:report['3f'][m]['selection_sep']['roi'])
pairs={'A_same':('A_current14','A_current14_same_order'),'A_independent':('A_current14','A_current14_marginal'),'selected_by_logloss':(select_t_prob,select_f_prob),'selected_by_sep_roi':(select_t_roi,select_f_roi)}
def combined(pair,mask):
    a,b=pair;c=metrics(candidates_t[a],truth,p3t,mask);f=metrics(candidates_f[b],truthf,p3f,mask)
    count=c['n'];p=c['paid']+f['paid']
    return dict(n=count,stake=200*count,paid=p,profit=p-200*count,roi=round(p/(2*count),3),trifecta=c,trio=f,different_trio_pct=round(100*float((GROUP[candidates_t[a]][mask]!=candidates_f[b][mask]).mean()),3))
days=sorted(set(dd[evaluation]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
def paid_pair(pair):
    a,b=pair;return p3t*(candidates_t[a]==truth)+p3f*(candidates_f[b]==truthf)
base=paid_pair(pairs['A_same'])
combo={}
for m,pair in pairs.items():
    delta=paid_pair(pair)-base
    a=np.array([[delta[dd==d].sum(),(dd==d).sum()] for d in days]);b=a[draw].sum(axis=1)
    combo[m]=dict(methods=pair,periods={k:combined(pair,mask) for k,mask in periods.items()},monthly={d:combined(pair,np.char.startswith(dd,d)) for d in ('2026-09','2026-10','2026-11','2026-12')},delta_ci95=np.round(np.quantile(b[:,0]/(2*b[:,1]),[.025,.975]),3).tolist())
# Calibration data also supports fair break-even multiplier estimates, but no current odds.
# Do not interpret them as positive expected returns or place wagers.
odds={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for (tab,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name) LIKE '%odds%'"):
        safe='"'+tab.replace('"','""')+'"';odds[tab]=db.execute('SELECT COUNT(*) FROM '+safe).fetchone()[0]
out=dict(eligible=len(keys),training=int(train.sum()),test_n=n,calibration_n=int(cal.sum()),selection_n=int(select.sum()),evaluation_n=int(evaluation.sum()),models=report,combined=combo,calibration=calibrations,odds_tables=odds,limitations=['same historical cohort; no new prospective evidence','Jan-Jun training, Jul-Aug calibration, September selection, Oct-Dec6 evaluation','direct trio is independent 20-class set model, marginal trio sums six ordered permutations','no current odds; actual predeadline odds comparison not possible on this database','historical exhibition predeadline availability not proven','no production change; virtual evaluation only'])
Path('independent-markets-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('independent-market-probabilities.npz',keys=np.asarray(testkeys,str),truth3t=truth,truth3f=truthf,**{'t_'+m:q.astype(np.float32) for m,q in qs.items()},**{'f_'+m:q.astype(np.float32) for m,q in qf.items()})
compact={**out,'calibration':{k:{m:{'temperature':a['temperature'],'raw_evaluation':{z:v for z,v in a['raw_evaluation'].items() if z!='bins'},'calibrated_evaluation':{z:v for z,v in a['calibrated_evaluation'].items() if z!='bins'}} for m,a in b.items()} for k,b in calibrations.items()},'models':{k:{m:{z:v for z,v in a.items() if z!='jul_dec_all'} for m,a in b.items()} for k,b in report.items()}}
print(json.dumps(compact,ensure_ascii=False))
