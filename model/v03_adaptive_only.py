import numpy as np,json,pandas as pd
from venue_opt import VENUES,metrics,C
from pathlib import Path
A=dict(np.load('venue_features.npz'));D=dict(np.load('deep_data.npz'));Q=dict(np.load('v03_predictions.npz')); cf=json.load(open('v03_odds_coeff.json'));rules=json.load(open('v03_odds_results.json'))
lookup={(a,int(b),int(c)):i for i,(a,b,c) in enumerate(zip(A['d'],A['v'],A['r']))};ix=np.array([lookup.get((a,int(b),int(c)),-1) for a,b,c in zip(D['dates'],D['venue'],D['race'])]);good=ix>=0;assert np.all(A['y'][ix[good]]==D['y'][good]);assert np.all(A['pay'][ix[good]]==D['pay'][good]);od,y,pay,d,v,r,gap,p3,skew=[D[k][good] for k in ['od','y','pay','dates','venue','race','gap','p3','skew']];base=Q['odds_base'][ix[good]];full=Q['odds_full'][ix[good]];n=len(y);row=np.arange(n);market=1/od;market/=market.sum(1,keepdims=True);match=(skew<=120)&np.isfinite(p3).all(1);sel=(d>='20260808')&(d<'20260818')&match;te=(d>='20260818')&match
assert np.all(base[sel|te].sum(1)>.99) and np.all(full[sel|te].sum(1)>.99)
def norm(x):
 z=np.exp(x-x.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
logs={k:np.log(np.maximum(np.stack([q,market,p3],axis=2),1e-12)) for k,q in [('base',base),('full',full)]};F=np.stack([np.ones_like(od),np.log(od),np.broadcast_to(gap[:,None]/600,od.shape),np.log(np.maximum(market,1e-12)/np.maximum(p3,1e-12))],axis=2)
# E1-E10 here are explicit experimental variants; do not refit the original rules.
names=['fixed','E_soft_weak','E_soft_medium','E_soft_strong','E_hard','E_hard_roi','E_soft_hit','E_soft_combo','E_soft_3','E_soft_5','E_soft_prior7'];bt={k:np.zeros((n,20),bool) for k in names};chosenweights={k:np.full((n,4),np.nan) for k in names};venueout=[];detail=[]
for vv,name in enumerate(VENUES,1):
 z=rules[vv-1]
 if 'mixed' not in z:continue
 rule=z['mixed'];kind,adj,cap,cutoff=[rule[k] for k in ['kind','adj','cap','cutoff']]; default=2 if rule['type']=='base' else 3
 q=np.stack([base,full]+[norm(logs[k]@np.array(cf['global_weights'][k] if kind=='global' else cf['venue'][str(vv)][k])) for k in ['base','full']],axis=1)
 ratio=np.clip(F@np.array(cf['global_payout'] if adj=='global' else cf['venue'][str(vv)]['payout']),.25,1.5)
 def pick(p,i):
  e=np.where((od[i]<=cap)&(od[i]>=1.1)&(p>=.06),p*od[i]*ratio[i],-1);j=e.argmax();return int(j) if e[j]>=cutoff else -1
 rows=np.where(match&(v==vv)&(d>='20260808'))[0];rows=rows[np.lexsort((r[rows],d[rows]))]; log=np.log(np.maximum(q[row,:,y],1e-12));log-=log[:,default,None]; # compare all predictions, not just purchases
 ep=np.where((od[:,None,:]<=cap)&(od[:,None,:]>=1.1)&(q>=.06),q*od[:,None,:]*ratio[:,None,:],-1); js=ep.argmax(2); buys=ep.max(2)>=cutoff; hits=(js==y[:,None])&buys;net=np.where(buys,np.minimum(hits*pay[:,None]/100,5)-1,0);net-=net[:,default,None];hit=(q.argmax(2)==y[:,None]).astype(float);hit-=hit[:,default,None]
 prior=np.eye(4)[default]
 for pos,i in enumerate(rows):
  prev=rows[:pos];intra=prev[(d[prev]==d[i])&(r[prev]<=r[i]-2)];past=prev[(d[prev]<d[i])&(d[prev]>=str((pd.Timestamp(str(d[i]))-pd.Timedelta(days=7)).strftime('%Y%m%d')))];
  def score(a,ids):return a[ids].sum(0)/(len(ids)+4)
  def soft(s,alpha,temp=5):
   # threshold: only move weight when another expert beats default on past data
   if len(intra)<3 or s.max()<=.05:return prior.copy()
   w=np.exp(temp*(s-s.max()));w/=w.sum();return (1-alpha)*prior+alpha*w
  s=score(log,intra); w={'fixed':prior,'E_soft_weak':soft(s,.25),'E_soft_medium':soft(s,.50),'E_soft_strong':soft(s,.85),'E_soft_hit':soft(score(hit,intra),.5),'E_soft_combo':soft(s+score(net,intra)*.25,.5),'E_soft_3':soft(score(log,intra[-3:]),.5),'E_soft_5':soft(score(log,intra[-5:]),.5),'E_soft_prior7':soft(s+.5*score(log,past),.5)}
  for key,sc in [('E_hard',s),('E_hard_roi',score(net,intra))]:w[key]=np.eye(4)[sc.argmax()] if len(intra)>=3 and sc.max()>.15 else prior
  for k,ww in w.items():
   j=pick(ww@q[i],i);chosenweights[k][i]=ww
   if j>=0:bt[k][i,j]=True
  if te[i]:detail.append(dict(venue=name,date=d[i],race=int(r[i]),actual='-'.join(map(str,C[y[i]]+1)),payout=int(pay[i]),**{k:('-'.join(map(str,C[np.flatnonzero(bt[k][i])[0]]+1)) if bt[k][i].any() else '') for k in names}))
 m=te&(v==vv);s=sel&(v==vv);a={k:{'selection':metrics(b,y,pay,s,d),'test':metrics(b,y,pay,m,d),'weight_changed':int(np.sum(m&(np.nan_to_num(chosenweights[k][:,default],nan=1)<.999)))} for k,b in bt.items()};assert a['fixed']['test']==rule['test'],(name,a['fixed']['test'],rule['test']);venueout.append({'venue':name,'id':vv,'rule':{k:rule[k] for k in ['type','kind','adj','cap','cutoff']},'metrics':a})
# all eligible races, original selection unchanged; variant selection only on pre-holdout results, no test retuning
mask=np.isin(v,[z['id'] for z in venueout]);tot={k:{'selection':metrics(b,y,pay,sel&mask,d),'test':metrics(b,y,pay,te&mask,d),'aug':metrics(b,y,pay,te&mask&(d<'20260901'),d),'sep':metrics(b,y,pay,te&mask&(d>='20260901'),d)} for k,b in bt.items()};
# report chosen candidate by pretest trimmed score, including fixed
best=max(names,key=lambda k:tot[k]['selection']['trimmed_roi']);print('selection best',best)
for k,z in tot.items():print(k,round(z['selection']['trimmed_roi'],2),z['test'],round(z['aug']['roi'],2),round(z['sep']['roi'],2))
for z in venueout:
 print(z['venue'],[(k,z['metrics'][k]['test']['races'],round(z['metrics'][k]['test']['roi'],1)) for k in ['fixed','E_soft_medium',best]])
# exact original purchases as a separate diagnostic: apply adjusted ranking but keep baseline race selection, no new race selection
# not used for main results
out={'selection_best':best,'totals':tot,'venues':venueout};Path('v03_adaptive_only_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));pd.DataFrame(detail).to_csv('v03_adaptive_only_ledger.csv',index=False,encoding='utf-8-sig')
