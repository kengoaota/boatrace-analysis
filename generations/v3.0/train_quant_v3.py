import numpy as np,json
from pathlib import Path
from scipy.optimize import minimize
from venue_opt import fit as fit_base,probs,VENUES,C
from datetime import date,timedelta
A=dict(np.load('venue_features.npz'));D=dict(np.load('deep_data.npz'));Q=dict(np.load('v03_predictions.npz'))
lookup={(a,int(b),int(c)):i for i,(a,b,c) in enumerate(zip(A['d'],A['v'],A['r']))};ix=np.array([lookup.get((a,int(b),int(c)),-1) for a,b,c in zip(D['dates'],D['venue'],D['race'])]);m=(ix>=0)&(D['gap']>=540)&(D['gap']<=720)&(D['skew']==0)&np.isfinite(D['od']).all(1)&(D['od']>0).all(1)&np.isfinite(D['p3']).all(1)
ix=ix[m];d,v,r,y,pay,od,p3=[D[k][m] for k in ['dates','venue','race','y','pay','od','p3']];assert np.array_equal(A['y'][ix],y) and np.array_equal(A['pay'][ix],pay);assert len(set(zip(d,v,r)))==len(d)
assert np.array_equal(D['keys'],C+1)
order=np.lexsort((r,v,d));ix,d,v,r,y,pay,od,p3=[x[order] for x in (ix,d,v,r,y,pay,od,p3)];n=len(d);row=np.arange(n)
tr=A['d']<'20260719';cal=d<'20260808';sel=(d>='20260808')&(d<'20260818');te=d>='20260818'
# New model refits the fixed architecture, with no archived exhibition / weather inputs.
wg=fit_base(A['X'][tr],A['Y'][tr],.005);base=probs(A['X'][ix],wg);local=base.copy();localweights={}
for vv in range(1,25):
 z=tr&(A['v']==vv);h=v==vv;w=fit_base(A['X'][z],A['Y'][z],.015);local[h]=probs(A['X'][ix[h]],w);localweights[str(vv)]=w.tolist()
market=1/od;market/=market.sum(1,keepdims=True)
F=np.log(np.maximum(np.stack([base,local,market,p3],2),1e-12))
def soft(x):
 x=x-x.max(1,keepdims=True);x=np.exp(x);return x/x.sum(1,keepdims=True)
def fit_blend(mask,prior,penalty):
 f=F[mask];yy=y[mask];ii=np.arange(len(yy))
 def fun(w):
  p=soft(f@w); loss=-np.log(np.maximum(p[ii,yy],1e-15)).sum()+penalty*np.sum((w-prior)**2);p[ii,yy]-=1;return loss,np.einsum('ij,ijk->k',p,f)+2*penalty*(w-prior)
 return minimize(fun,prior,jac=True,bounds=[(0,3)]*4,method='L-BFGS-B').x
w=fit_blend(cal,np.array([.5,.1,.3,.1]),10);qglobal=soft(F@w);qlocal=qglobal.copy();blends={}
for vv in range(1,25):
 z=cal&(v==vv);h=v==vv;ww=fit_blend(z,w,60) if z.sum()>=15 else w;qlocal[h]=soft(F[h]@ww);blends[str(vv)]=ww.tolist()
# Probability model selected by pre-test log loss, not by holdout payout.
qs={'base':base,'global':qglobal,'venue_shrink':qlocal}; ll=lambda q,mask:float(-np.log(np.maximum(q[mask,y[mask]],1e-15)).mean())
selected=min(qs,key=lambda k:ll(qs[k],sel));q=qs[selected]
# Historical realized payout-to-quote ratio learned only from calibration winners.
# No final odds in any prediction feature; winner payout is training target only.
x=np.stack([np.ones_like(od),np.log(od),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],2);xx=x[row,y];target=np.clip(pay/100/od[row,y],.1,3)
beta=np.linalg.solve(xx[cal].T@xx[cal]+np.eye(3)*10,xx[cal].T@target[cal]);ratio=np.clip(x@beta,.35,1.5)
def pick(q,cap,ev):
 z=np.where((od>=1.1)&(od<=cap)&(q>=.06),q*od*ratio,-1);j=z.argmax(1);return np.where(z[row,j]>=ev,j,-1)
def stat(k,mask):
 k=k[mask];yy=y[mask];pp=pay[mask];dd=d[mask];used=k>=0;hit=used&(k==yy);ret=pp*hit;stake=100*int(used.sum());paid=int(ret.sum());net=np.array([ret[dd==day].sum()-100*used[dd==day].sum() for day in sorted(set(dd))]);cum=np.r_[0,np.cumsum(net)];return {'races':int(used.sum()),'hits':int(hit.sum()),'hit_rate':float(hit.sum()/used.sum()*100) if used.any() else None,'stake':stake,'return':paid,'profit':paid-stake,'roi':100*paid/stake if stake else None,'trimmed_roi':100*(paid-ret.max(initial=0))/stake if stake else None,'daily_drawdown':int((np.maximum.accumulate(cum)-cum).max())}
# Predeclared finite rule universe. Select by prior returns after subtracting the largest winning payout and shrinking toward 75%.
rulekeys=[(cap,ev) for cap in (8,15,30) for ev in (.9,1.,1.1,1.2)]
P={f'{name}:{cap}:{ev}':pick(qq,cap,ev) for name,qq in qs.items() for cap,ev in rulekeys}
def choose(mask,minimum,prior_n,require_positive=False):
 options=[]
 for key,k in P.items():
  z=stat(k,mask)
  if z['races']<minimum:continue
  score=(z['trimmed_roi']*z['races']+75*prior_n)/(z['races']+prior_n)
  options.append((score,key,z['races']))
 best=max(options,default=None)
 return best if best and (not require_positive or best[0]>=100) else None
# Global rule fixed after 8/17; local weekly rule is evaluated with strictly prior completed days.
# Restrict global rule choice to probability model selected by log loss.
allP=P;P={k:x for k,x in allP.items() if k.startswith(selected+':')};g=choose(sel,50,100);P=allP
fixed=P[g[1]] if g else np.full(n,-1)
weekly=np.full(n,-1);reviews=[];start=date(2026,8,18);stop=date(2026,9,17)
while start<=stop:
 a=start.strftime('%Y%m%d');b=(start+timedelta(days=7)).strftime('%Y%m%d');lo=max('20260808',(start-timedelta(days=28)).strftime('%Y%m%d'));past=(d>=lo)&(d<a);future=(d>=a)&(d<b)
 for vv in range(1,25):
  c=choose(past&(v==vv),25,35,True)
  if c:
   z=future&(v==vv);weekly[z]=P[c[1]][z];reviews.append({'date':a,'venue':vv,'rule':c[1],'prior_score':c[0],'prior_bets':c[2]})
 start+=timedelta(days=7)
# Original v0.3 fixed production-rule reproduction on identical archive race subset.
# For 'full' rules archived exhibition/weather not independently timestamped; report separately.
cf=json.load(open('v03_odds_coeff.json'));rules=json.load(open('v03_odds_results.json'));old=np.full(n,-1);old_base=np.full(n,-1);old_valid=np.zeros(n,bool)
for vv in range(1,25):
 rule=rules[vv-1].get('mixed');z=v==vv
 if not rule:continue
 typ=rule['type'];bb=Q['odds_'+typ][ix[z]];good=bb.sum(1)>.99
 L=np.log(np.maximum(np.stack([bb,market[z],p3[z]],2),1e-12));ww=cf['global_weights'][typ] if rule['kind']=='global' else cf['venue'][str(vv)][typ];qq=soft(L@np.array(ww))
 F0=np.stack([np.ones_like(od[z]),np.log(od[z]),np.broadcast_to(D['gap'][m][order][z,None]/600,od[z].shape),np.log(np.maximum(market[z],1e-12)/np.maximum(p3[z],1e-12))],2)
 coef=cf['global_payout'] if rule['adj']=='global' else cf['venue'][str(vv)]['payout'];rat=np.clip(F0@np.array(coef),.25,1.5);e=np.where((od[z]<=rule['cap'])&(od[z]>=1.1)&(qq>=.06),qq*od[z]*rat,-1);j=e.argmax(1);k=np.where((e.max(1)>=rule['cutoff'])&good,j,-1);old[z]=k;old_valid[z]=good
 if typ=='base':old_base[z]=k
modes={'base_top1':base.argmax(1),'quant_top1':q.argmax(1),'quant_fixed_rule':fixed,'quant_weekly_venue':weekly,'v03_fixed_archived_reference':old,'v03_base_only_rule_reference':old_base}
report={'periods':{'base_fit':['20260501','20260718'],'calibration':['20260719','20260807'],'selection':['20260808','20260817'],'test':['20260818','20260917']},'counts':{'base_fit':int(tr.sum()),'calibration':int(cal.sum()),'selection':int(sel.sum()),'test':int(te.sum())},'selected_probability':selected,'selection_logloss':{k:ll(qq,sel) for k,qq in qs.items()},'test_logloss':{k:ll(qq,te) for k,qq in qs.items()},'global_rule':g,'weights':{'base':wg.tolist(),'local_base':localweights,'global_blend':w.tolist(),'local_blends':blends,'payout':beta.tolist()},'test':{k:stat(x,te) for k,x in modes.items()},'selection':{k:stat(x,sel) for k,x in modes.items() if k!='quant_weekly_venue'},'monthly':{mo:{k:stat(x,te&np.char.startswith(d,mo)) for k,x in modes.items()} for mo in ['202608','202609']},'venue':{str(vv):{'name':VENUES[vv-1],'eligible_races':int((te&(v==vv)).sum()),**{k:stat(x,te&(v==vv)) for k,x in modes.items()}} for vv in range(1,25)},'reviews':reviews,'limitations':['Research archive already used in previous investigations; not independent prospective validation','Time gap and synchronization taken from saved cache, not re-audited original HTTP timestamps','Full v0.3 reference uses historical exhibition/weather without independent publication timestamps; not strictly equivalent','Only available synchronized 9–12 min historical subset; all races or dates not represented','Virtual 100 yen per race; no actual wagering; no automatic production promotion']}
Path('quant_v3_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps({k:report[k] for k in ['counts','selected_probability','selection_logloss','test_logloss','global_rule','test','monthly','reviews']},ensure_ascii=False,indent=2))
