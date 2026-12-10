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
    def add(name,ix,first,second,prob=None):
        for j,i in enumerate(ix):
            k=keys[i];truth_set=set(int(t)+1 for t in y[i]);ex=[int(first[j])+1,int(second[j])+1]
            assert len(set(ex))==2
            f1=ex[0] not in truth_set;f2=ex[1] not in truth_set
            rr=refund(k,y[i],p3t[i],p3f[i]);scored=rr is not None
            left=set(range(1,7))-set(ex)
            hit=f1 and f2
            r={'key':k,'model':name,'excluded':ex,'actual':sorted(truth_set),'first_ok':f1,'second_ok':f2,
               'both_ok':hit,'settlement_verified':scored,'confidence':None if prob is None else float(prob[j])}
            if scored:
                r['paid3t']=int(p3t[i])*int(hit)+100*sum(bool(set(rr)&set(t)) for t in itertools.permutations(left,3))
                r['paid3f']=int(p3f[i])*int(hit)+100*sum(bool(set(rr)&set(t)) for t in itertools.combinations(left,3))
            resultrows.append(r)
    for m in sorted(set(dd.astype('U7'))):
        if m<args.start[:7]:continue
        train=dd<m+'-01';ix=np.flatnonzero((dd.astype('U7')==m)&(dd>=args.start)&(dd<=args.end))
        if not len(ix) or train.sum()<1000:continue
        assert max(dd[train])<min(dd[ix])
        w=[fit(x[train],y[train],stage) for stage in range(3)]
        q=order_probs(x[ix],w);marg=q@absent.astype(float);joint=q@pairmap
        rank=np.argsort(-marg,axis=1,kind='stable')
        def jointprob(score,p1,p2):
            return np.array([score[j,pair_idx[tuple(sorted((int(a),int(b))))]] for j,(a,b) in enumerate(zip(p1,p2))])
        add('baseline_A_marginal',ix,rank[:,0],rank[:,1],jointprob(joint,rank[:,0],rank[:,1]))
        jj=pairs[joint.argmax(1)];p1=np.where(marg[np.arange(len(ix)),jj[:,0]]>=marg[np.arange(len(ix)),jj[:,1]],jj[:,0],jj[:,1])
        p2=jj.sum(1)-p1;add('baseline_A_joint',ix,p1,p2,jointprob(joint,p1,p2))
        # Direct binary absence at the individual and pair levels. Fixed settings.
        target=~(y[train,:,None]==np.arange(6)).any(1)
        indiv=learner();indiv.fit(xx[train].reshape(-1,xx.shape[-1]),target.ravel().astype(int))
        ip=indiv.predict_proba(xx[ix].reshape(-1,xx.shape[-1]))[:,1].reshape(-1,6)
        ir=np.argsort(-ip,axis=1,kind='stable')
        add('direct_individual',ix,ir[:,0],ir[:,1])
        ft=pair_features(xx[train]);labels=target[:,pairs].all(2)
        pm=learner();pm.fit(ft.reshape(-1,ft.shape[-1]),labels.ravel().astype(int));del ft
        ft=pair_features(xx[ix]);pp=pm.predict_proba(ft.reshape(-1,ft.shape[-1]))[:,1].reshape(-1,15);del ft
        jj=pairs[pp.argmax(1)];p1=np.where(ip[np.arange(len(ix)),jj[:,0]]>=ip[np.arange(len(ix)),jj[:,1]],jj[:,0],jj[:,1])
        p2=jj.sum(1)-p1;add('direct_pair',ix,p1,p2,pp.max(1))
        # Keep the baseline's first excluded lane fixed to isolate the second decision.
        p1=rank[:,0];eligible=(pairs[None,:,:]==p1[:,None,None]).any(2)
        chosen=np.where(eligible,pp,-1).argmax(1);p2=pairs[chosen].sum(1)-p1
        add('direct_second_fixed_first',ix,p1,p2,pp[np.arange(len(ix)),chosen])
        periods.append(dict(month=m,training_n=int(train.sum()),training_through=str(max(dd[train])),test_n=len(ix)))
        print(json.dumps(periods[-1]),flush=True)
    def metrics(rows):
        n=len(rows);sc=[r for r in rows if r['settlement_verified']];ns=len(sc)
        if not n:return None
        first=sum(r['first_ok'] for r in sc);second=sum(r['second_ok'] for r in sc);both=sum(r['both_ok'] for r in sc)
        out={'predicted_n':n,'settled_n':ns,'unsettled_n':n-ns,
             'first_hit_pct':100*first/ns if ns else None,'second_hit_pct':100*second/ns if ns else None,
             'both_hit_pct':100*both/ns if ns else None,'conditional_second_pct':100*both/first if first else None}
        for m,stake in [('3t',2400),('3f',400)]:
            paid=sum(r['paid'+m] for r in sc)
            out[m]={'stake':stake*ns,'paid':paid,'profit':paid-stake*ns,'roi':100*paid/(stake*ns) if ns else None}
        if rows[0]['confidence'] is not None:
            p=np.array([r['confidence'] for r in rows]);t=np.array([r['both_ok'] for r in rows],dtype=float)
            out['pair_brier']=float(np.mean((p-t)**2))
        return out
    names=sorted({r['model'] for r in resultrows});models={}
    for name in names:
        rr=[r for r in resultrows if r['model']==name]
        models[name]={'all':metrics(rr),'oct_dec':metrics([r for r in rr if r['key'][0]>='2026-10-01']),
          'monthly':{m:metrics([r for r in rr if r['key'][0].startswith(m)]) for m in sorted(set(r['key'][0][:7] for r in rr))},
          'venue':{str(v):metrics([r for r in rr if r['key'][1]==v]) for v in range(1,25)}}
    assert len({v['all']['predicted_n'] for v in models.values()})==1
    assert len({v['all']['settled_n'] for v in models.values()})==1
    target_keys={k for k in universe if args.start<=k[0]<=args.end};covered={tuple(r['key']) for r in resultrows}
    report={'research_only':True,'requested_period':[args.start,args.end],'actual_last_input':str(max(dd)),
     'target_n':len(target_keys),'common_feature_predicted_n':len(covered),'uncovered_target_n':len(target_keys-covered),
     'feature_n':int(xx.shape[-1]),'periods':periods,'models':models,
     'limitations':['Historical monthly refits on previously studied cohort, not prospective proof.',
      'Direct classifiers use compact 29-feature basis; baseline A uses full 173-feature basis.',
      'Individual and pair probabilities fit independently; pair probabilities are not a coherent joint distribution over all finish orders.',
      'Historical exhibition timestamps not established for all records. No odds features. Retrospective payout evaluation only.',
      'Uncovered and unverified races are counted; no production changes.']}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
    with gzip.open(args.out/'race-rows.json.gz','wt',encoding='utf8') as f:
        for row in resultrows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item())+'\n')
    print(json.dumps({**report,'models':{m:v['all'] for m,v in models.items()}},ensure_ascii=False,default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','db','side','checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',default='2026-03-01');p.add_argument('--end',default='2026-12-09')
    main(p.parse_args())
