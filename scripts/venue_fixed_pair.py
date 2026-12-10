"""Chronological conditional race-context research, independent of production.
All fitted parameters use earlier dates only. Historical not prospective.
No production writes or external collection. Explicitly distinguish refitted variants.
"""
import argparse,sys,json,sqlite3,re,unicodedata,itertools,hashlib,datetime,gzip
from pathlib import Path
from datetime import date
from collections import defaultdict,deque
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

def main(args):
    sys.path.insert(0,str(args.adapter.resolve()/'analysis'))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import annual_order_audit as order_audit
    order_audit.END=args.end
    from annual_order_audit import data,ORD,fit,GROUP,TRIOS
    from annual_form_audit import histories
    from model.exhibition14_features import shape_and_raw,past_row,extra
    import ast
    main_node=next(n for n in ast.parse(Path(__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    assert not any(isinstance(n,ast.Name) and n.id=='args' and isinstance(n.ctx,ast.Store) for n in ast.walk(main_node)), 'CLI arguments overwritten'
    dbpath=str(args.db);expath=str(args.side)
    args.out.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
        keys,x,y,p3t,_=data(db)
        hist,matched=histories(db,keys)
        payouts=defaultdict(set)
        for d,v,r,c,p in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-01-01' AND market IN ('3連複','３連複') AND yen>0"):
            a=tuple(sorted(int(i)-1 for i in re.findall('[1-6]',unicodedata.normalize('NFKC',c))))
            if len(a)==len(set(a))==3:payouts[d,v,r].add((a,p))
    with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
        rows=defaultdict(dict)
        for d,v,r,l,reg,t in db.execute('SELECT day,venue,race,lane,registration,time FROM preview WHERE time IS NOT NULL ORDER BY day,venue,race,lane'):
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
    
    N=len(keys)
    # Use independently saved official refund evidence. Absence of a row is not zero refund.
    ckpath=args.checkpoint/'targeted-evidence.jsonl';meta=json.loads((args.checkpoint/'checkpoint.json').read_text())
    assert hashlib.sha256(ckpath.read_bytes()).hexdigest()==meta['sha256']
    checkpoint={tuple(z['key']):z for z in map(json.loads,ckpath.read_text().splitlines())}
    assert len(checkpoint)==meta['done']
    with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
        universe={tuple(k) for k in db.execute("SELECT day,venue,race FROM races WHERE day BETWEEN ? AND ?",(args.start,args.end))}
        normal=defaultdict(set)
        for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN ? AND ?",(args.start,args.end)):
            normal[d,v,r].add((l,f))
    def refund(k,truth,yt,yf):
        f=normal[k]
        if len(f)==6 and {l for l,p in f}==set(range(1,7)) and {p for l,p in f}==set(range(1,7)):return []
        q=checkpoint.get(k,{}).get('official_settlement')
        if q and (q.get('actual'),q.get('payout3t'),q.get('payout3f'))==([int(z)+1 for z in truth],int(yt),int(yf)):
            rr=q.get('refund_lanes')
            if isinstance(rr,list) and all(type(z)==int and z in range(1,7) for z in rr) and not set(rr).intersection(q['actual']):return rr
        return None
    trios=np.asarray(TRIOS);mapping=np.eye(20)[GROUP]
    absent=~(ORD[:,:,None]==np.arange(6)).any(1)
    pairs=np.array(list(itertools.combinations(range(6),2)))
    pairmap=absent[:,pairs].all(2).astype(float)
    truth=(ORD[None,:,:]==y[:,None,:]).all(2).argmax(1);truthf=GROUP[truth]
    resultrows=[];periods=[]
    lanes0=np.arange(6)[None,:]
    # Predict absence events directly on the same complete race cohort.
    # No odds or post-race fields enter the feature tensor.
    xx=np.ascontiguousarray(np.concatenate([x[:,:,:13],x[:,:,157:]],axis=2),dtype=np.float32)
    pair_idx={tuple(p):i for i,p in enumerate(pairs)}
    def order_probs(z,w):
        z=np.exp(np.clip(np.stack([z@v for v in w],axis=1),-30,30));i,j,k=ORD.T
        q=z[:,0,i]/z[:,0].sum(1)[:,None]
        q*=z[:,1,j]/(z[:,1].sum(1)[:,None]-z[:,1,i])
        q*=z[:,2,k]/(z[:,2].sum(1)[:,None]-z[:,2,i]-z[:,2,j])
        assert np.allclose(q.sum(1),1,atol=1e-8)
        return q
    def pair_features(z):
        a=z[:,pairs[:,0],:];b=z[:,pairs[:,1],:]
        return np.concatenate([(a+b)/2,np.abs(a-b),a*b],axis=2).astype(np.float32)
    def learner():
        return HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=15,learning_rate=.08,
                    l2_regularization=5,min_samples_leaf=100,early_stopping=False,random_state=20261210)
    # All methods predict two boats that both finish in the first three.
    presence=(ORD[:,:,None]==np.arange(6)).any(1)
    positive_map=presence[:,pairs].all(2).astype(float)
    for m in sorted(set(dd.astype('U7'))):
        if m<args.start[:7]:continue
        train=dd<m+'-01';ix=np.flatnonzero((dd.astype('U7')==m)&(dd>=args.start)&(dd<=args.end))
        if not len(ix) or train.sum()<1000:continue
        assert max(dd[train])<min(dd[ix])
        w=[fit(x[train],y[train],stage) for stage in range(3)]
        q=order_probs(x[ix],w);joint=q@positive_map;marg=q@presence.astype(float)
        top2=np.sort(ORD[q.argmax(1),:2],axis=1)
        ind=np.sort(np.argsort(-marg,axis=1,kind='stable')[:,:2],axis=1)
        fixed=pairs[joint.argmax(1)]
        wc=[fit(xx[train],y[train],stage) for stage in range(3)]
        qc=order_probs(xx[ix],wc);jc=qc@positive_map
        compact=pairs[jc.argmax(1)]
        target=(y[train,:,None]==np.arange(6)).any(1)
        ft=pair_features(xx[train]);labels=target[:,pairs].all(2)
        pm=learner();pm.fit(ft.reshape(-1,ft.shape[-1]),labels.ravel().astype(int));del ft
        ft=pair_features(xx[ix]);pp=pm.predict_proba(ft.reshape(-1,ft.shape[-1]))[:,1].reshape(-1,15);del ft
        direct=pairs[pp.argmax(1)]
        methods={'ordered_top2':(top2,joint),'marginal_top2':(ind,joint),'joint_pair_A':(fixed,joint),
                 'joint_pair_compact':(compact,jc),'direct_pair_compact':(direct,pp)}
        for j,i in enumerate(ix):
            k=keys[i];actual=set(int(t) for t in y[i]);rr=refund(k,y[i],p3t[i],p3f[i])
            for name,(pick,probs) in methods.items():
                pair=tuple(map(int,pick[j]));pidx=pair_idx[pair];hit=set(pair).issubset(actual)
                resultrows.append({'key':k,'model':name,'pair':[v+1 for v in pair],'actual':sorted(v+1 for v in actual),
                    'pair_hit':hit,'confidence':float(probs[j,pidx]),'settlement_verified':rr is not None})
        periods.append(dict(month=m,training_n=int(train.sum()),training_through=str(max(dd[train])),test_n=len(ix)))
        print(json.dumps(periods[-1]),flush=True)
    from collections import Counter
    data=defaultdict(dict)
    for r in resultrows:data[tuple(r['key'])][r['model']]=r
    names=sorted({r['model'] for r in resultrows})
    assert all(set(rs)==set(names) for rs in data.values())
    base='joint_pair_A';byday=defaultdict(list)
    for k,rs in sorted(data.items()):byday[k[0]].append((k,rs))
    # Fixed 60-day history; shrink venue estimates toward no advantage.
    # Every model prediction is preserved; no selective removal of races.
    history=deque();counts=defaultdict(lambda:[0,0]);decisions=Counter()
    rows=defaultdict(list)
    def update(k,rs,sign):
        for n in names:
            if n==base:continue
            for group in ('national',k[1]):
                z=counts[group,n];z[0]+=sign;z[1]+=sign*(int(rs[n]['pair_hit'])-int(rs[base]['pair_hit']))
    for d,group in sorted(byday.items()):
        day=date.fromisoformat(d)
        while history and (day-history[0][0]).days>60:
            _,k,rs=history.popleft();update(k,rs,-1)
        for k,rs in group:
            for n in names:rows[n].append(rs[n])
            for label,g in [('adaptive_national','national'),('adaptive_venue',k[1])]:
                best=base;score=.005
                for n in names:
                    if n==base:continue
                    count,delta=counts[g,n];v=delta/(count+200)
                    if count>=100 and v>score:best=n;score=v
                rows[label].append(rs[best]);decisions[label,best]+=1
        for k,rs in group:history.append((day,k,rs));update(k,rs,1)
    assert all(len(r)==len(data) for r in rows.values())
    def metrics(rs):
        n=len(rs)
        if not n:return {'n':0}
        h=np.array([r['pair_hit'] for r in rs],float);p=np.array([r['confidence'] for r in rs])
        idx=np.minimum((p*10).astype(int),9)
        return {'n':n,'verified_settlement_n':sum(r['settlement_verified'] for r in rs),'hits':int(h.sum()),
          'hit_pct':100*float(h.mean()),'mean_confidence_pct':100*float(p.mean()),'brier':float(np.mean((p-h)**2)),
          'ece':float(sum(abs((p[idx==j]-h[idx==j]).sum()) for j in range(10))/n)}
    def ci(rs):
        by=defaultdict(lambda:[0,0])
        for a,b in zip(rows[base],rs):
            assert a['key']==b['key'];v=by[a['key'][0]];v[0]+=int(b['pair_hit'])-int(a['pair_hit']);v[1]+=1
        z=np.array(list(by.values()));rng=np.random.default_rng(20261210);samples=[]
        for _ in range(1000):
            v=z[rng.integers(0,len(z),len(z))].sum(0);samples.append(100*v[0]/v[1])
        return list(map(float,np.quantile(samples,[.025,.975])))
    models={}
    for n,rs in rows.items():
        venues={}
        for v in range(1,25):
            sub=[r for r in rs if r['key'][1]==v]
            venues[str(v)]={'all':metrics(sub),'monthly':{m:metrics([r for r in sub if r['key'][0].startswith(m)]) for m in sorted(set(r['key'][0][:7] for r in sub))}}
        models[n]={'all':metrics(rs),'oct_dec':metrics([r for r in rs if r['key'][0]>='2026-10-01']),
            'monthly':{m:metrics([r for r in rs if r['key'][0].startswith(m)]) for m in sorted(set(r['key'][0][:7] for r in rs))},
            'venue':venues,'paired_day_ci95_pp':ci(rs),'selections':{n2:int(c) for (n1,n2),c in decisions.items() if n1==n}}
    target_keys={k for k in universe if args.start<=k[0]<=args.end}
    report={'research_only':True,'requested_period':[args.start,args.end],'actual_last_input':str(max(dd)),
       'target_n':len(target_keys),'common_feature_predicted_n':len(data),'uncovered_target_n':len(target_keys-set(data)),
       'unsettled_n':sum(not rs[base]['settlement_verified'] for rs in data.values()),
       'periods':periods,'models':models,'limitations':['Previously studied retrospective cohort; no independent prospective proof.',
       'Pair accuracy uses all covered races with known finishing order, regardless of payout settlement verification.',
       'Compact direct classifier is compared with matched compact order model as well as full A.',
       'No odds features, no payout evaluation for this pair diagnostic, no actual wagering or production promotion.',
       'Historical exhibition cutoff timing not established for all rows; adaptive history uses earlier dates only.',
       'Day bootstrap intervals are descriptive and not corrected for multiple comparisons.']}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
    with gzip.open(args.out/'race-rows.json.gz','wt',encoding='utf8') as f:
        for n,rs in rows.items():
            for r in rs:f.write(json.dumps({**r,'model':n},ensure_ascii=False,separators=(',',':'),default=lambda x:x.item())+'\n')
    print(json.dumps({**report,'models':{m:v['all'] for m,v in models.items()}},ensure_ascii=False,default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','db','side','checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',default='2026-03-01');p.add_argument('--end',default='2026-12-09')
    main(p.parse_args())
