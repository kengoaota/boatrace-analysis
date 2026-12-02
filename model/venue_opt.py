import numpy as np, csv,json
from collections import defaultdict,deque
from pathlib import Path
from itertools import permutations,combinations
from scipy.optimize import minimize
from archives import program,results,validate,text,VENUES
T=np.array(list(permutations(range(6),3))); C=np.array(list(combinations(range(6),3))); keys=[tuple(c+1) for c in C]; groups=np.array([keys.index(tuple(sorted(t+1))) for t in T]); I,J,K=T.T; G=np.eye(20)[groups]
F=['lane1','lane2','lane3','lane4','lane5','lane6','national_win','local_minus_national','motor_2rate','boat_2rate','venue_ST','venue_finish_residual','A1','A2','B1','lane_x_national','lane_x_motor','venue_top3','venue_history_n']
def build():
 hist=defaultdict(lambda:deque(maxlen=20)); rr=[]; excluded=0
 for f in sorted(Path('raw').glob('B*.lzh')):
  d='20'+f.stem[1:]; k=f.with_name('K'+f.name[1:]);
  if not k.exists():continue
  pp=program(text(f)); res=results(text(k)); pending=[]
  for (v,r),(lanes,pay,method) in sorted(res.items()):
   b=pp.get((v,r),{})
   if validate(b,lanes,pay)!='分析対象':excluded+=1;continue
   x=[]
   for a in range(1,7):
    rid,_,grade,n,l,m,h=b[a]; hh=hist[v,rid]; ss=[s for s,_ in hh if s is not None and 0<=s<=.6]; ln=len(hh); lane=(a-3.5)/2.5
    x.append([*np.eye(6)[a-1],n-5,np.clip((l or n)-n,-3,3),(m-35)/15 if m else 0,(h-35)/15 if h else 0,(sum(ss)-len(ss)*.17)/(8+len(ss))*10,sum((2.1,3.1,3.25,3.5,4.0,4.55)[aa-1]-fin for _,(aa,fin) in hh)/(8+ln),grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*((m-35)/15 if m else 0),(sum(fin<=3 for _,(_,fin) in hh)-.5*ln)/(8+ln),ln/20])
    pending.append(((v,rid),(lanes[a][3],(a,lanes[a][1]))))
   order=np.array(sorted(range(6),key=lambda i:lanes[i+1][1])); hit,payment=next(iter(pay['３連複'].items())); rr.append((d,v,r,x,order,keys.index(hit),payment))
  for key,val in pending:hist[key].append(val)
 D=dict(d=np.array([r[0] for r in rr]),v=np.array([r[1] for r in rr]),r=np.array([r[2] for r in rr]),X=np.array([r[3] for r in rr]),Y=np.array([r[4] for r in rr]),y=np.array([r[5] for r in rr]),pay=np.array([r[6] for r in rr]));np.savez_compressed('venue_features.npz',**D);print('data',len(rr),min(D['d']),max(D['d']),'excluded',excluded,flush=True);return D

def fit(X,Y,reg):
 N=len(X);rows=np.arange(N); W=[]
 for stage in range(3):
  mask=np.ones((N,6),bool)
  for k in range(stage):mask[rows,Y[:,k]]=False
  def fn(w):
   a=X@w;a[~mask]=-100;a-=a.max(axis=1,keepdims=True);p=np.exp(a);p/=p.sum(axis=1,keepdims=True); loss=-np.log(p[rows,Y[:,stage]]).mean()+reg*(w@w);p[rows,Y[:,stage]]-=1;return loss,np.einsum('ij,ijk->k',p,X)/N+2*reg*w
  W.append(minimize(fn,np.zeros(X.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':150}).x)
 return np.array(W)
def probs(X,W):
 s=np.exp(np.clip(X@W.T,-30,30));p=s[:,:,0]/s[:,:,0].sum(axis=1,keepdims=True); z=p[:,I]*s[:,J,1]/(s[:,:,1].sum(axis=1)[:,None]-s[:,I,1])*s[:,K,2]/(s[:,:,2].sum(axis=1)[:,None]-s[:,I,2]-s[:,J,2]);return z@G

def bets(q,kind,n,floor):
 N=len(q);rows=np.arange(N); rank=np.argsort(-q,axis=1,kind='stable'); out=np.zeros_like(q,dtype=bool)
 if kind=='top': idx=rank[:,:n]
 else:
  marg=q@np.eye(6)[C].sum(axis=1); pair=np.argsort(-marg,axis=1,kind='stable')[:,:2]; allowed=(C[None,:,:]==pair[:,None,None,0]).any(2)&(C[None,:,:]==pair[:,None,None,1]).any(2); idx=np.argsort(-np.where(allowed,q,-1),axis=1,kind='stable')[:,:n]
 out[rows[:,None],idx]=True;out[q.max(axis=1)<floor]=False;return out

def metrics(b,y,pay,mask,dates):
 b=b[mask];y=y[mask];pay=pay[mask];d=dates[mask];cnt=b.sum(1);hit=b[np.arange(len(y)),y];ret=hit*pay;used=cnt>0;stake=int(cnt.sum()*100);rev=int(ret.sum());N=int(used.sum());H=int(hit.sum()); roi=rev/stake*100 if stake else 0; trimmed=(rev-ret.max(initial=0))/stake*100 if stake else 0; days=np.unique(d[used]); net=np.array([(ret[d==day]-cnt[d==day]*100).sum() for day in days]);cum=np.r_[0,np.cumsum(net)];dd=int((np.maximum.accumulate(cum)-cum).max());return dict(races=N,hits=H,hit_rate=100*H/N if N else 0,stake=stake,return_yen=rev,profit=rev-stake,roi=roi,trimmed_roi=float(trimmed),drawdown=dd,days=len(days),positive_days=int((net>0).sum()))

def run(D):
 result=[];weights={}; choices={}; rows=[]
 for v,name in enumerate(VENUES,1):
  m=D['v']==v;d=D['d'][m];X=D['X'][m];Y=D['Y'][m];y=D['y'][m];pay=D['pay'][m];train=d<'20260818';sel=(d>='20260818')&(d<'20261001');s1=sel&(d<'20260910');s2=sel&~s1;test=d>='20261001';
  specs=[('枠番・選手',np.array(list(range(8))+[12,13,14]),.008),('選手＋機材',np.array(list(range(10))+[12,13,14]),.008),('全特徴・強正則化',np.arange(len(F)),.02),('全特徴・中正則化',np.arange(len(F)),.005),('全特徴・弱正則化',np.arange(len(F)),.001)]
  cand=[];pred={}
  for mid,(label,cols,reg) in enumerate(specs):
   W=fit(X[train][:,:,cols],Y[train],reg);q=probs(X[:,:,cols],W);pred[mid]=q;weights[f'v{v}_m{mid}']=W;weights[f'v{v}_c{mid}']=cols
   if mid==2:base=metrics(bets(q,'top',1,0),y,pay,test,d)
   for kind,n in [('top',1),('top',2),('top',3),('pair',2),('pair',3)]:
    for floor in [0,.20,.25,.30]:
     bt=bets(q,kind,n,floor);a=metrics(bt,y,pay,sel,d);b=metrics(bt,y,pay,s1,d);c=metrics(bt,y,pay,s2,d)
     if a['races']<100 or b['races']<35 or c['races']<35:continue
     score=.5*a['trimmed_roi']+.5*min(b['trimmed_roi'],c['trimmed_roi']);cand.append((score,mid,kind,n,floor,a,b,c))
  if not cand:
   bt=bets(pred[2],'top',1,0);a=metrics(bt,y,pay,sel,d);b=metrics(bt,y,pay,s1,d);c=metrics(bt,y,pay,s2,d);cand=[(-1,2,'top',1,0,a,b,c)]
  score,mid,kind,n,floor,a,b,c=max(cand,key=lambda z:z[0]); bt=bets(pred[mid],kind,n,floor);t=metrics(bt,y,pay,test,d);m10=metrics(bt,y,pay,test&(d<'20261101'),d);m11=metrics(bt,y,pay,test&(d>='20261101')&(d<'20261201'),d);m12=metrics(bt,y,pay,d>='20261201',d);positive=(a['roi']>=100 and b['roi']>=100 and c['roi']>=100 and t['roi']>=100 and t['trimmed_roi']>=100 and m10['roi']>=100 and m11['roi']>=100)
  row=dict(venue_id=v,venue=name,train=int(train.sum()),selection_total=int(sel.sum()),test_total=int(test.sum()),candidates=len(cand),model=specs[mid][0],model_id=mid,rule=kind,points=n,floor=floor,score=float(score),selection=a,selection_first=b,selection_second=c,test=t,oct=m10,nov=m11,dec=m12,baseline=base,stable_positive=bool(positive));result.append(row);choices[str(v)]={k:row[k] for k in ['venue','model','model_id','rule','points','floor','stable_positive']}
  for ii in np.where(test)[0]:rows.append((str(d[ii]),v,int(D['r'][m][ii]),' / '.join('-'.join(map(str,C[j]+1)) for j in np.where(bt[ii])[0]),'-'.join(map(str,C[y[ii]]+1)),int(bt[ii].sum()*100),int(bt[ii,y[ii]]*pay[ii])))
  print(name,'train',train.sum(),'model',mid,kind,n,floor,'sel',round(a['roi'],1),'test',round(t['roi'],1),'N',t['races'],'oct/nov',round(m10['roi'],1),round(m11['roi'],1),'base',round(base['roi'],1),'pass',positive,flush=True)
 np.savez('venue_weights.npz',**weights);Path('venue_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));Path('venue_rules.json').write_text(json.dumps(choices,ensure_ascii=False,indent=2))
 with open('venue_predictions.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['date','venue','race','prediction','actual','stake','return']);w.writerows(sorted(rows))
 with open('venue_summary.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['場','学習数','選定数','方式','点数','確率下限','選定回収率','検証対象数','検証購入数','的中率','投資額','回収額','利益','回収率','10月','11月','最大払戻除外回収率','基準回収率','安定プラス']);
  for z in result:
   a=z['selection'];t=z['test'];w.writerow([z['venue'],z['train'],a['races'],z['model']+' '+z['rule'],z['points'],z['floor'],round(a['roi'],2),z['test_total'],t['races'],round(t['hit_rate'],2),t['stake'],t['return_yen'],t['profit'],round(t['roi'],2),round(z['oct']['roi'],2),round(z['nov']['roi'],2),round(t['trimmed_roi'],2),round(z['baseline']['roi'],2),z['stable_positive']])
if __name__=='__main__':
 D=dict(np.load('venue_features.npz')) if Path('venue_features.npz').exists() else build();run(D)
