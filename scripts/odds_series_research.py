"""Read-only odds-history replay; no source odds requests. Research, not production."""
import datetime as dt, gzip, hashlib, json, re, subprocess
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations
import numpy as np
from scipy.optimize import minimize
from model.archives import text,program,results,validate,VENUES
DATES=[dt.date(2026,9,1)+dt.timedelta(days=i) for i in range(93)]
C=list(combinations(range(1,7),3)); KEY=['-'.join(map(str,c)) for c in C]
ORDERS=np.array(list(permutations(range(6),3)))
I,J,K=ORDERS.T
GROUP=np.eye(20)[[C.index(tuple(sorted(x+1))) for x in ORDERS]]
def probabilities(x,weights):
 s=np.exp(np.clip(x@weights.T,-30,30));p=s[:,0]/s[:,0].sum()
 return (p[I]*s[J,1]/(s[:,1].sum()-s[I,1])*s[K,2]/(s[:,2].sum()-s[I,2]-s[J,2]))@GROUP
W=dict(np.load('model/v03_weights.npz'))
ROOT=Path('official_replay');ROOT.mkdir(exist_ok=True)
def fetch(job):
 d,k=job; name=f'{k}{d:%y%m%d}.lzh';p=ROOT/name
 if not p.exists():
  url=f'https://www1.mbrace.or.jp/od2/{k}/{d:%Y%m}/{name.lower()}'
  subprocess.run(['curl','-fsSL','--max-time','35','-o',str(p),url],check=True)
 return p
# The official B/K archive supplies independent outcomes and advertised cutoff.
# Warm-up uses August, then past-day only histories. No future seed is used.
warm=[dt.date(2026,8,1)+dt.timedelta(days=i) for i in range(31)]
with ThreadPoolExecutor(max_workers=3) as ex:
 list(ex.map(fetch,[(d,k) for d in warm+DATES for k in 'BK']))
def minute(x):
 try:
  h,m=map(int,str(x).strip().split(':'));return h*60+m if 0<=h<24 and 0<=m<60 else None
 except (ValueError,TypeError):return None
def deadlines(s):
 out={};v=None
 for line in s.splitlines():
  m=re.match(r'^(\d{2})BBGN',line)
  if m:v=int(m[1]);continue
  line=line.translate(str.maketrans('０１２３４５６７８９Ｒ：','0123456789R:')).strip()
  m=re.match(r'^(\d{1,2})R\b.*?締切予定\s*(\d{1,2}:\d{2})',line)
  if m and v:out[v,int(m[1])]=minute(m[2])
 return out
def vals(obs):
 o=obs.get('odds',{});a={}
 for k,v in o.items():
  try:
   key=tuple(map(int,re.findall('[1-6]',str(k))))
   if not isinstance(v,(int,float,str)):continue
   f=float(v)
   if np.isfinite(f) and f>=1:a[key]=f
  except (ValueError,TypeError):pass
 return a
def observations(series,k,cut):
 out=[]
 for x in series.get(k,{}).get('observations',[]):
  t=minute(x.get('time'))
  if not x.get('final') and t is not None and 8<=cut-t<=90:
   out.append((t,vals(x)))
 return sorted(out,key=lambda x:x[0])
def three(series,cut):
 obs=observations(series,'trio',cut)
 out=[]
 for t,o in obs:
  a=np.array([o.get(c,np.nan) for c in C])
  if np.isfinite(a).all():out.append((t,a))
 if not out:return None
 t,a=out[-1]
 if cut-t>25:return None
 prev=[(tt,b) for tt,b in out[:-1] if t-tt>=2 and t-tt<=45]
 if not prev:return None
 tt,b=prev[-1]
 return t,a,tt,b
def cross(series,cut,reference):
 # Missing/partial markets excluded, never fill unobserved odds.
 out=[]; count=0
 for k,size,n in [('tanpuku',1,6),('huku',1,6),('wide',2,15),('umaren',2,15),('umatan',2,30)]:
  obs=observations(series,k,cut)
  valid=[(t,o) for t,o in obs if len(o)==n and t<=reference and reference-t<=10]
  if not valid:continue
  t,o=valid[-1]
  earlier=[(u,z) for u,z in obs if len(z)==n and 2<=t-u<=45 and set(z)==set(o)]
  if not earlier:continue
  u,z=earlier[-1]
  def marginal(od):
   m=np.zeros(6);p=np.array([1/x for x in od.values()]);p/=p.sum()
   for w,key in zip(p,od):
    for boat in key:m[boat-1]+=w/len(key)
   return m
  a=marginal(o);b=marginal(z)
  if np.any(a<=0) or np.any(b<=0):continue
  delta=np.log(a/b)*10/(t-u)
  out.append(np.array([delta[np.array(c)-1].mean() for c in C]));count+=1
 return (np.mean(out,axis=0) if out else np.zeros(20)),count
def norm(x):
 a=np.exp(x-np.max(x,axis=-1,keepdims=True));return a/a.sum(axis=-1,keepdims=True)
hist=defaultdict(lambda:deque(maxlen=20)); rows=[];audit=defaultdict(int)
for d in warm+DATES:
 day=d.isoformat();s=day.replace('-','');b=ROOT/f'B{d:%y%m%d}.lzh';k=ROOT/f'K{d:%y%m%d}.lzh'
 bs=text(b);pp=program(bs);res=results(text(k));cutoffs=deadlines(bs);pending=[]
 records={}
 if d in DATES:
  p=Path('odds/historical-odds')/(day+'.json.gz');m=json.loads(p.with_name(day+'.manifest.json').read_text());raw=p.read_bytes()
  assert hashlib.sha256(raw).hexdigest()==m['sha256']
  records={(x['venue'],x['race']):x for x in json.loads(gzip.decompress(raw))['races']}
  audit['stored_races']+=len(records)
 for (v,r),(lanes,pay,_) in sorted(res.items()):
  boats=pp.get((v,r),{})
  if validate(boats,lanes,pay)!='分析対象':continue
  if d in DATES:
   audit['official_valid']+=1
   record=records.get((v,r));cut=cutoffs.get((v,r))
   if record is None or cut is None:audit['missing_join_or_cutoff']+=1
   else:
    x=[]
    for a in range(1,7):
     rid,_,grade,n,l,m,h=boats[a];hh=hist[v,rid];ss=[s for s,_ in hh if s is not None and 0<=s<=.6];ln=len(hh);lane=(a-3.5)/2.5
     x.append([*np.eye(6)[a-1],n-5,np.clip((l or n)-n,-3,3),(m-35)/15 if m else 0,(h-35)/15 if h else 0,(sum(ss)-len(ss)*.17)/(8+len(ss))*10,sum((2.1,3.1,3.25,3.5,4.0,4.55)[aa-1]-fin for _,(aa,fin) in hh)/(8+ln),grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*((m-35)/15 if m else 0),(sum(fin<=3 for _,(_,fin) in hh)-.5*ln)/(8+ln),ln/20])
    x=np.asarray(x)
    q=.5*probabilities(x,W['odds_base_global'])+.5*probabilities(x,W[f'odds_base_{v}'])
    tr=three(record['series'],cut)
    if tr is None:audit['no_two_complete_pre_cutoff_3f']+=1
    else:
     t,a,tt,b=tr;market=1/a;market/=market.sum();old=1/b;old/=old.sum()
     change=np.log(market/old)*10/(t-tt)
     cross_delta,ncross=cross(record['series'],cut,t)
     hit,payout=next(iter(pay['３連複'].items()))
     rows.append((day,v,r,KEY.index('-'.join(map(str,hit))),payout,a,q,market,change,cross_delta,ncross,cut-t))
     audit['matched_two_quotes']+=1
  for a in range(1,7):
   rid=boats[a][0];pending.append(((v,rid),(lanes[a][3],(a,lanes[a][1]))))
 for key,value in pending:hist[key].append(value)
assert rows
day=np.array([x[0] for x in rows]);v=np.array([x[1] for x in rows]);r=np.array([x[2] for x in rows]);y=np.array([x[3] for x in rows]);pay=np.array([x[4] for x in rows]);od,q,market,ch,cross_delta=[np.stack([x[i] for x in rows]) for i in range(5,10)]
ncross=np.array([x[10] for x in rows]);gap=np.array([x[11] for x in rows]);n=len(y);i=np.arange(n)
base=np.log(np.maximum(q,1e-12));lm=np.log(market);ch=np.clip(ch,-2,2);cross_delta=np.clip(cross_delta,-2,2)
train=day<'2026-10-01';select=(day>='2026-10-01')&(day<'2026-11-01');test=(day>='2026-11-01')&(day<'2026-12-01');extra=day>='2026-12-01'
# G1 is an explicitly labeled v0.3 A + complete 3f market proxy, not exact C/D.
F={'G1_level':np.stack([base,lm],2),'G3_change':np.stack([base,lm,ch],2),'G4_cross':np.stack([base,lm,ch,cross_delta],2),'G5_disagreement':np.stack([base,lm,ch,np.clip(base-lm,-.7,.7)],2)}
def fit(L,m,prior=None):
 def loss(w):
  pp=norm(L[m]@w);return -np.log(np.maximum(pp[np.arange(m.sum()),y[m]],1e-12)).sum()+ (0 if prior is None else 100*np.sum((w-prior)**2))
 w=np.array([.5,.5]+[0.]*(L.shape[2]-2)) if prior is None else prior
 return minimize(loss,w,method='L-BFGS-B',bounds=[(0,3),(0,3)]+[(-2,2)]*(len(w)-2)).x
pred={}
for name,L in F.items():
 w=fit(L,train);p=norm(L@w)
 for vv in range(1,25):
  m=train&(v==vv);z=v==vv
  if m.sum()>=40:p[z]=norm(L[z]@fit(L,m,w))
 pred[name]=p
# Calibration of payout given hit, based solely on September.
X=np.stack([np.ones_like(od),np.log(od),np.broadcast_to(gap[:,None]/20,od.shape),ch],2)
fx=X[i,y];target=np.clip(pay/100/od[i,y],.1,4)
def ridge(mask,prior=None):
 z=fx[mask];a=target[mask];reg=10 if prior is None else 100
 return np.linalg.solve(z.T@z+reg*np.eye(4),z.T@a+(0 if prior is None else reg*prior))
w=ridge(train);ratio=np.clip(X@w,.25,1.8)
for vv in range(1,25):
 m=train&(v==vv)
 if m.sum()>=40:ratio[v==vv]=np.clip(X[v==vv]@ridge(m,w),.25,1.8)
# G2 dynamic blend uses only earlier races at the same venue, lag two.
# G7 trailing adaptation uses only previous days. G8 combines the two.
names=list(pred);arr=np.stack([pred[k] for k in names],axis=1)
dyn=np.empty_like(q);trail=np.empty_like(q);combined=np.empty_like(q)
for j in range(n):
 recent=(day==day[j])&(v==v[j])&(r<=r[j]-2)
 prior=(day<day[j])&(day>=str(np.datetime64(day[j])-np.timedelta64(14,'D')))&(v==v[j])
 def weight(m):
  if m.sum()<3:return np.array([1.,0,0,0])
  z=arr[m][np.arange(m.sum()),:,y[m]]
  score=np.log(np.maximum(z,1e-12)).mean(0)
  return .5*np.array([1.,0,0,0])+.5*norm(5*score)
 a=weight(recent);b=weight(prior)
 dyn[j]=a@arr[j];trail[j]=b@arr[j];combined[j]=(.5*a+.5*b)@arr[j]
pred.update(G2_dynamic=dyn,G6_payout=pred['G1_level'],G7_trailing=trail,G8_combined=combined)
def metric(stake,ret,mask):
 s=stake[mask];p=ret[mask];days=day[mask];S=int(s.sum());R=int(p.sum());H=int((p>0).sum());N=int((s>0).sum())
 daily=np.array([(p[days==d]-s[days==d]).sum() for d in sorted(set(days))])
 cum=np.r_[0,np.cumsum(daily)]
 return dict(n=N,hits=H,stake=S,return_yen=R,profit=R-S,roi=100*R/S if S else None,hit_rate=100*H/N if N else None,trimmed5_roi=100*(R-np.sort(p)[-5:].sum())/S if S else None,drawdown=int((np.maximum.accumulate(cum)-cum).max()),positive_days=int((daily>0).sum()))
def ticket(p,rat,cap,threshold):
 ev=np.where((p>=.06)&(od<=cap)&(od>=1.1),p*od*rat,-1);j=ev.argmax(1);s=100*(ev[i,j]>=threshold);return s,(s>0)*(j==y)*pay
# Freeze the rules on October. The 93 days are scanned, September is
# calibration only; October is selection, November/December retrospective holdout.
# This is a reduced-market proxy, NOT the original four-expert C/D replay.
def choose_ticket(p,rat,cap,threshold):
 ev=np.where((p>=.06)&(od<=cap)&(od>=1.1),p*od*rat,-1)
 j=ev.argmax(1)
 return np.where(ev[i,j]>=threshold,j,-1)
def score_ticket(j,mask):
 s=100*(j>=0);ret=(j==y)*pay
 return metric(s,ret,mask)
def mask_agree(a,b):return np.where((a>=0)&(a==b),a,-1)
def fallback(a,b):return np.where(a>=0,a,b)
def votes(a,b,c):
 return np.where((a>=0)&((a==b)|(a==c)),a,np.where((b>=0)&(b==c),b,-1))
out={};tickets={};rules={}
for name,p in pred.items():
 rat=ratio if name in ('G6_payout','G8_combined') else np.ones_like(od)
 candidates=[]
 for cap in (8,15,30):
  for threshold in (1.0,1.1,1.2):
   j=choose_ticket(p,rat,cap,threshold);a=score_ticket(j,select)
   if a['n']>=100:candidates.append((a['trimmed5_roi'],cap,threshold))
 if not candidates:continue
 _,cap,t=max(candidates)
 tickets[name]=choose_ticket(p,rat,cap,t);rules[name]={'cap':cap,'threshold':t}
f=tickets['G1_level'];e=tickets['G2_dynamic'];tr=tickets['G7_trailing'];co=tickets['G8_combined'];cross_t=tickets['G4_cross'];change_t=tickets['G3_change'];payout_t=tickets['G6_payout']
# H labels with _proxy are adaptations of H1-H11 to incomplete historical markets.
H={'H1_proxy_agree':mask_agree(f,e),'H2_proxy_fixed_priority':fallback(f,e),'H3_proxy_vote':votes(e,tr,co),'H4_proxy_fixed_confirmed':np.where((f>=0)&((f==e)|(f==tr)|(f==co)),f,-1),'H5_proxy_dynamic_confirmed':np.where((e>=0)&((e==f)|(e==tr)),e,-1)}
# H6 venue choice: freeze using October, shrink noisy venue scores.
local=f.copy();choices={}
for vv in range(1,25):
 m=select&(v==vv);pool={**tickets,**H}
 scored=[]
 for k,j in pool.items():
  a=score_ticket(j,m);nn=a['n']
  if nn>=15:scored.append(((a['trimmed5_roi']*nn+80*30)/(nn+30),k))
 k=max(scored)[1] if scored else 'G1_level'
 local[v==vv]=pool[k][v==vv];choices[str(vv)]=k
H['H6_proxy_venue']=local
h2=H['H2_proxy_fixed_priority']
H['H7_proxy_change_confirmed']=mask_agree(h2,change_t)
H['H8_proxy_cross_confirmed']=mask_agree(h2,cross_t)
H['H9_proxy_payout_confirmed']=mask_agree(h2,payout_t)
# Local dynamic only where October results favored it, at least 15 purchases.
h10=f.copy()
for vv in range(1,25):
 m=select&(v==vv)
 a,b=score_ticket(f,m),score_ticket(e,m)
 if min(a['n'],b['n'])>=15 and b['trimmed5_roi']>a['trimmed5_roi']:h10[v==vv]=e[v==vv]
H['H10_proxy_venue_dynamic']=h10
H['H11_proxy_probability_agreement']=np.where((h2>=0)&(q.argmax(1)==h2),h2,-1)
tickets.update(H)
tickets['market_favorite']=market.argmax(1)
tickets['fixed123']=np.zeros(n,dtype=int)
# Walk-forward selection from already scored prior dates, frozen candidate rules.
# October is selection, so this applies only after October.
wf=np.full(n,-1,dtype=int);wf_choice={}
pool={k:j for k,j in tickets.items() if k not in ('market_favorite','fixed123')}
for dd in sorted(set(day[test|extra])):
 m=(day<dd)&(day>='2026-10-01')
 z=day==dd;rank=[]
 for k,j in pool.items():
  a=score_ticket(j,m)
  if a['n']>=100:rank.append((a['trimmed5_roi'],k))
 k=max(rank)[1] if rank else 'G1_level'
 wf[z]=pool[k][z];wf_choice[dd]=k
tickets['WF_proxy']=wf
for name,j in tickets.items():
 periods={'sep_calibration_in_sample':train,'oct_selection':select,'nov':test,'dec':extra,'nov_dec':test|extra,'oct_dec_includes_selection':select|test|extra}
 if name=='WF_proxy':periods={k:m for k,m in periods.items() if k in ('nov','dec','nov_dec')}
 out[name]={k:score_ticket(j,m) for k,m in periods.items()}
 out[name]['venues']={VENUES[vv-1]:score_ticket(j,(test|extra)&(v==vv)) for vv in range(1,25)}
 out[name]['weeks']={str(w):score_ticket(j,(test|extra)&(day>=str(w))&(day<str(w+np.timedelta64(7,'D')))) for w in np.arange(np.datetime64('2026-11-01'),np.datetime64('2026-12-03'),np.timedelta64(7,'D'))}
report={'audit':dict(audit),'period_counts':{'sep':int(train.sum()),'oct':int(select.sum()),'nov':int(test.sum()),'dec':int(extra.sum()),'cross_any':int((ncross>0).sum())},'limitations':['93-day scan, no exact C/D or original E_soft_combo due to truncated 3t; H proxy rules not original H1-H11','only races with two complete 3f observations','scheduled cutoff not actual; same-day lag-two outcome availability proxy','September calibration; October selection; November-December retrospective test; previous research already used these dates','no exhibition model in this proxy','WF adapts strategy only using prior dates, not refitting probabilities'], 'rules':rules,'venue_choices':choices,'walkforward_choices':wf_choice,'models':out}
Path('full-period-research-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'audit':report['audit'],'period_counts':report['period_counts'],'models':{k:z['nov_dec'] for k,z in out.items()}},ensure_ascii=False))
