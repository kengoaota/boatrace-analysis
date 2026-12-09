"""Research only: raw entry, recent histories, exhibition and direct opponent effects."""
import sys,json,sqlite3
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
# Restore the previous feature builder, without repeating its model fitting.
assert len(sys.argv)==5
frozen,consensus,dbpath,expath=sys.argv[1:]
sys.argv=[sys.argv[0],frozen,consensus]
p=Path(__file__).with_name('direct_second_exclusion_audit.py')
src=p.read_text();anchor='X=np.stack(features,axis=2).astype(np.float32)'
assert src.count(anchor)==1
exec(compile(src.split(anchor)[0],str(p),'exec'),globals())
meta=list(features)
p=Path(__file__).with_name('context_exclusion_audit.py')
src=p.read_text();anchor='def rel(a):'
assert src.count(anchor)==1
src=src.split(anchor)[0]
a='identity=np.zeros(N,bool);exok=np.zeros(N,bool);pairok=np.zeros((N,6),bool)'
b='ph=trim(P[reg,a[j]],t,180)'
assert src.count(a)==1 and src.count(b)==1
src=src.replace(a,a+'\npair_detail=np.zeros((N,6,6,3))')
src=src.replace(b,b+'\n                pair_detail[i,l-1,j-1]=[avg(ph,lambda x:x[1],6),avg(ph,lambda x:x[2],6),np.log1p(len(ph))/4]')
sys.argv=[sys.argv[0],dbpath,expath,frozen]
ctx={'__name__':'__main__','__file__':str(p)}
exec(compile(src,str(p),'exec'),ctx)
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
assert keys==ctx['keys'] and np.array_equal(ctx['actual'],o[truth])
index={k:i for i,k in enumerate(keys)}
raw=np.zeros((N,6,11),np.float32);seen=np.zeros((N,6),bool);bad=set()
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for d,v,r,l,g,n,local,m,b in db.execute("SELECT DISTINCT day,venue,race,lane,grade,national,local,motor_rate,boat_rate FROM entries WHERE day BETWEEN '2026-07-01' AND '2026-12-05'"):
        i=index.get((d,v,r))
        if i is None or l not in range(1,7):continue
        vals=np.array([n,local,m,b],dtype=float);valid=np.isfinite(vals)
        val=np.r_[np.where(valid,vals,0),valid,[g==x for x in ('A1','A2','B1')]]
        if seen[i,l-1] and not np.array_equal(raw[i,l-1],val.astype(np.float32)):bad.add(i)
        raw[i,l-1]=val;seen[i,l-1]=True
for i in bad:raw[i]=0;seen[i]=False
coverage={'entry_complete':int(seen[test].all(1).sum()),'identity':int(ctx['identity'][test].sum()),'exhibition':int(ctx['exok'][test].sum()),'direct_pair_history':int((ctx['pair_detail'][ix,candidate,fi,2]>0)[test].sum())}
# Missing values remain neutral with explicit coverage flags. No row filtering.
features=[]
def boat_features(a):
    a=np.asarray(a,dtype=float)
    for k in range(a.shape[2]):
        x=a[:,:,k];cand=x[ix,candidate];head=broadcast(x[ids,first])
        append(cand);append(head);append(cand-head);append(cand-x.mean(1,keepdims=True))
        append((x[:,:,None]>x[:,None,:]).sum(2)[ix,candidate]/5)
for a in (raw,ctx['R'],ctx['O'],ctx['E']):boat_features(a)
for k in range(3):append(ctx['pair_detail'][ix,candidate,fi,k])
for a in (ctx['identity'],ctx['exok'],seen.all(1)):append(broadcast(a))
for a in (candidate/5,broadcast(first/5),np.abs(candidate-fi)/5,broadcast(venues/23)):
    append(a)
for lane in range(6):append(candidate==lane);append(broadcast(first==lane))
for v in range(24):append(broadcast(venues==v))
rawX=np.stack(features,axis=2).astype(np.float32)
combined=np.stack(meta+features,axis=2).astype(np.float32)
assert np.isfinite(rawX).all() and np.isfinite(combined).all()
target=actual_lane[ix,candidate].astype(int);first_hit=actual_lane[ids,first].astype(bool)
# Weekly retraining. Raw-only and combined signals tested on same race keys.
# No same-day history, no payouts, no outcome-informed filtering.
variants=[('raw_joint_30',rawX,30,False),('combined_joint_30',combined,30,False),
          ('combined_joint_60',combined,60,False),('combined_conditional_30',combined,30,True)]
preds={name:np.full((N,5),np.nan) for name,*_ in variants}
week=((dates-np.min(dates[test])).astype(int)//7)
for w in np.unique(week[test]):
    dest=np.flatnonzero(test&(week==w));d=dates[dest].min()
    for name,X,window,conditional in variants:
        hist=(dates<d)&(dates>=d-np.timedelta64(window,'D'))&(days>='2026-09-01')
        tr=np.flatnonzero(hist&first_hit if conditional else hist)
        assert len(tr)>100 and np.all(dates[tr]<d)
        y=target[tr] if conditional else target[tr]*first_hit[tr,None]
        model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=20261209)
        model.fit(X[tr].reshape(-1,X.shape[-1]),y.ravel())
        pp=model.predict_proba(X[dest].reshape(-1,X.shape[-1]))[:,1].reshape(-1,5)
        if not conditional:pp=np.clip(pp/np.maximum((marg@lane_map)[dest,first[dest],None],1e-6),0,1)
        preds[name][dest]=pp
for name,pp in preds.items():
    assert np.isfinite(pp[test]).all()
    for weight in (.5,1.0):
        s=baseline_cond.copy();s[test]=(1-weight)*s[test]+weight*pp[test]
        models[f'{name}_blend{weight}']=np.column_stack([first,candidate[ids,s.argmax(1)]])
def stats(pick,mask):
    h=actual_lane[ids[:,None],pick].astype(bool)[mask]
    return {'n':len(h),'first_n':int(h[:,0].sum()),'second_n':int(h[:,1].sum()),'both_n':int(h.all(1).sum()),'first_pct':float(100*h[:,0].mean()),'second_pct':float(100*h[:,1].mean()),'both_pct':float(100*h.all(1).mean())}
base=actual_lane[ids[:,None],models['current_marginal']].all(1)
dd=np.unique(dates[test]);dm=[test&(dates==d) for d in dd];dn=np.array([m.sum() for m in dm])
draw=np.random.default_rng(20261209).integers(0,len(dd),(4000,len(dd)))
report={'research_only':True,'production_eligible':False,'n':int(test.sum()),'period':[str(dd.min()),str(dd.max())],'coverage':coverage,'raw_features':rawX.shape[-1],'combined_features':combined.shape[-1],
'limitations':['Historical exhibition publication times not individually verified','Same repeatedly studied historical cohort; no independent prospective evidence','All 9795 common-cohort rows retained, including missing feature values','Weekly training uses only earlier dates','No odds, payout analysis or production changes'],'models':{}}
for name,pick in models.items():
    h=actual_lane[ids[:,None],pick].all(1)
    ds=np.array([(h[m].astype(int)-base[m].astype(int)).sum() for m in dm])
    report['models'][name]={'all':stats(pick,test),'delta_pp':float(100*(h[test].mean()-base[test].mean())),'ci95_pp':(100*np.quantile(ds[draw].sum(1)/dn[draw].sum(1),[.025,.975])).tolist(),
      'monthly':{m:stats(pick,test&np.char.startswith(days,m)) for m in sorted(set(x[:7] for x in days[test]))},
      'venue':{str(v+1):stats(pick,test&(venues==v)) for v in sorted(set(venues[test]))}}
Path('raw-second-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{k:{x:y for x,y in v.items() if x!='venue'} for k,v in report['models'].items()}}
Path('raw-second-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
np.savez_compressed('raw-second-exclusion-picks.npz',keys=np.asarray(keys,str)[test],**{k:v[test] for k,v in models.items()})
print(json.dumps(summary,ensure_ascii=False))
