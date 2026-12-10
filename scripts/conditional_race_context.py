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
    # Candidate contexts use only pre-race fields. Prior finish positions are enumerated
    # at inference, not observed. Training sees only outcomes from preceding months.
    def pair_features(z,prev,full):
        prev=np.broadcast_to(prev,(len(z),))
        delta=lanes0-prev[:,None]
        features=[delta/5,abs(delta)/5,(delta==1)*1.,(delta==-1)*1.,
                  (delta>0)*1.,(prev[:,None]==0)*(lanes0/5)]
        if full:
            ref=z[np.arange(len(z)),prev,:]
            # Differences in stage scores and exhibition times; interactions vary by lane.
            for c in (0,1,2,3):
                v=np.clip(z[:,:,c],-8,8);u=np.clip(ref[:,c,None],-8,8)
                features.extend([v*u/8,(v-u)*np.sign(delta)/4])
            features.extend([z[:,:,0]*(prev[:,None]==0)/4,z[:,:,3]*(abs(delta)==1)/4])
        return np.stack([np.broadcast_to(f,(len(z),6)) for f in features],axis=2)
    def context(z,prior,full):
        return np.concatenate([pair_features(z,p,full) for p in prior],axis=2)
    def normalized(score,prior):
        a=score.copy()
        for p in prior:a[np.arange(len(a)),p]=-np.inf
        return a-logsumexp(a,axis=1,keepdims=True)
    def train_context(z,base,yy,stage,full):
        prior=[yy[:,j] for j in range(stage)];f=context(z,prior,full);rr=np.arange(len(yy));target=yy[:,stage]
        def loss(w):
            lp=normalized(base+f@w,prior);p=np.exp(lp);p[rr,target]-=1
            return float(-lp[rr,target].mean()+.02*(w@w)),np.einsum('nl,nld->d',p,f,optimize=True)/len(f)+.04*w
        opt=minimize(loss,np.zeros(f.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-9})
        if not opt.success:raise RuntimeError(str(opt.message))
        return opt.x
    def probabilities(z,base,ws=None,full=False):
        # Conditional probability factorization over all 120 valid ordered outcomes.
        n=len(z);q=np.zeros((n,120));first=np.exp(normalized(base[:,0],[]))
        for i in range(6):
            p1=np.full(n,i,dtype=int)
            a=base[:,1] if ws is None else base[:,1]+context(z,[p1],full)@ws[0]
            second=np.exp(normalized(a,[p1]))
            for j in range(6):
                if j==i:continue
                p2=np.full(n,j,dtype=int)
                a=base[:,2] if ws is None else base[:,2]+context(z,[p1,p2],full)@ws[1]
                third=np.exp(normalized(a,[p1,p2]))
                select=np.flatnonzero((ORD[:,0]==i)&(ORD[:,1]==j))
                q[:,select]=first[:,i,None]*second[:,j,None]*third[:,ORD[select,2]]
        assert np.allclose(q.sum(1),1,atol=1e-8)
        return q
    def record(name,ix,q=None,fq=None):
        if fq is None:fq=q@mapping
        if q is not None:
            best=q.argmax(1);marg=q@absent.astype(float);joint=q@pairmap
        tr=fq.argmax(1)
        for j,i in enumerate(ix):
            k=keys[i]
            if k[0]<args.start:continue
            rr=refund(k,y[i],p3t[i],p3f[i]);scored=rr is not None
            row={'key':k,'model':name,'trio':[int(z)+1 for z in trios[tr[j]]],'actual':[int(z)+1 for z in y[i]],'settlement_verified':scored}
            actual=set(row['actual'])
            row['trio_hit']=tr[j]==truthf[i]
            row['trio_paid']=int(p3f[i])*int(row['trio_hit'])+100*int(bool(set(rr or [])&set(row['trio']))) if scored else None
            row['trio_loss']=float(-np.log(max(float(fq[j,truthf[i]]),1e-15)))
            row['trio_confidence']=float(fq[j,tr[j]])
            if q is not None:
                pick=[int(z)+1 for z in ORD[best[j]]];rank=sorted(range(6),key=lambda l:(-marg[j,l],l))
                exs={'marginal':rank[:2],'joint':pairs[joint[j].argmax()],'conditional': [rank[0],max((l for l in range(6) if l!=rank[0]),key=lambda l:(float(joint[j,np.flatnonzero((pairs==rank[0]).any(1)&(pairs==l).any(1))[0]]),-l))]}
                row.update(trifecta=pick,trifecta_hit=best[j]==truth[i],trifecta_paid=(int(p3t[i])*int(best[j]==truth[i])+100*int(bool(set(rr or [])&set(pick)))) if scored else None,loss=float(-np.log(max(float(q[j,truth[i]]),1e-15))),first_correct=pick[0]==row['actual'][0],first_lane1=pick[0]==1,overlap=len(actual&set(pick)),exclusion={})
                row.update(confidence=float(q[j,best[j]]),second_correct=pick[1]==row['actual'][1],third_correct=pick[2]==row['actual'][2])
                for label,p in exs.items():
                    ex={int(l)+1 for l in p};left=set(range(1,7))-ex;h=not ex&actual
                    n3=sum(bool(set(rr or [])&set(z)) for z in itertools.permutations(left,3));nf=sum(bool(set(rr or [])&set(z)) for z in itertools.combinations(left,3))
                    row['exclusion'][label]=dict(excluded=sorted(ex),hit=h,paid3t=int(p3t[i])*int(h)+100*n3 if scored else None,paid3f=int(p3f[i])*int(h)+100*nf if scored else None)
            resultrows.append(row)
    # Same monthly training boundary and underlying A-family inputs in all arms.
    for m in sorted(set(dd.astype('U7'))):
        if m<args.start[:7]:continue
        train=dd<m+'-01';ix=np.flatnonzero(dd.astype('U7')==m)
        if not len(ix) or train.sum()<1000:continue
        assert max(dd[train])<min(dd[ix])
        w=[fit(x[train],y[train],stage) for stage in range(3)]
        def scores(ids):
            b=np.stack([x[ids]@w0 for w0 in w],axis=1)
            z=np.concatenate([b.transpose(0,2,1),((times[ids]-times[ids].mean(1,keepdims=True))/.1)[:,:,None]],axis=2)
            return b,z
        old,zo=scores(train);cur,zc=scores(ix)
        record('baseline_A',ix,probabilities(zc,cur))
        for label,full in [('conditional_course',False),('conditional_course_score_exhibition',True)]:
            ws=[train_context(zo,old[:,stage],y[train],stage,full) for stage in (1,2)]
            record(label,ix,probabilities(zc,cur,ws,full))
        periods.append(dict(month=m,training_n=int(train.sum()),training_through=str(max(dd[train])),test_n=len(ix)))
        print(json.dumps(periods[-1]),flush=True)
    def metrics(rows):
        n=len(rows);sc=[r for r in rows if r['settlement_verified']];s=len(sc)
        out={'predicted_n':n,'settled_n':s,'unsettled_n':n-s}
        def market(paid,hit,stake):
            if not s:return None
            p=sum(paid(r) for r in sc);h=sum(hit(r) for r in sc)
            return {'n':s,'hits':h,'hit_pct':100*h/s,'stake':stake*s,'paid':p,'profit':p-stake*s,'roi':100*p/(stake*s)}
        def ece(conf,hit):
            if not n:return None
            p=np.array([r[conf] for r in rows]);h=np.array([r[hit] for r in rows]);idx=np.minimum((10*p).astype(int),9)
            return float(sum(abs(p[idx==i].sum()-h[idx==i].sum()) for i in range(10))/n)
        out['3f_ece']=ece('trio_confidence','trio_hit')
        out['3f_logloss']=sum(r['trio_loss'] for r in rows)/n if n else None
        out['3f']=market(lambda r:r['trio_paid'],lambda r:r['trio_hit'],100)
        if rows and 'trifecta' in rows[0]:
            out['3t']=market(lambda r:r['trifecta_paid'],lambda r:r['trifecta_hit'],100)
            out['first_accuracy_pct']=100*sum(r['first_correct'] for r in rows)/n
            out['first_lane1_pct']=100*sum(r['first_lane1'] for r in rows)/n
            out['two_plus_pct']=100*sum(r['overlap']>=2 for r in rows)/n
            out['second_accuracy_pct']=100*sum(r['second_correct'] for r in rows)/n
            out['third_accuracy_pct']=100*sum(r['third_correct'] for r in rows)/n
            out['3t_ece']=ece('confidence','trifecta_hit')
            out['logloss']=sum(r['loss'] for r in rows)/n
            out['exclusions']={label:{m:market(lambda r:r['exclusion'][label]['paid'+m],lambda r:r['exclusion'][label]['hit'],stake) for m,stake in [('3t',2400),('3f',400)]} for label in ('marginal','joint','conditional')}
        return out
    names=sorted({r['model'] for r in resultrows})
    models={}
    for name in names:
        rr=[r for r in resultrows if r['model']==name]
        models[name]={'all':metrics(rr),'monthly':{m:metrics([r for r in rr if r['key'][0].startswith(m)]) for m in sorted(set(r['key'][0][:7] for r in rr))},'venue':{str(v):metrics([r for r in rr if r['key'][1]==v]) for v in range(1,25)}}
    assert len({v['all']['predicted_n'] for v in models.values()})==1
    assert len({v['all']['settled_n'] for v in models.values()})==1
    target_keys={k for k in universe if args.start<=k[0]<=args.end}
    covered={tuple(r['key']) for r in resultrows}
    report={'research_only':True,'retrospective':True,'requested_period':[args.start,args.end],'actual_last_input':str(max(dd)),'target_n':len(target_keys),'common_feature_predicted_n':len(covered),'uncovered_target_n':len(target_keys-covered),'periods':periods,'models':models,'limitations':['Historical monthly refits; not independent prospective proof.','Same A-family features and monthly cutoff; conditional inference enumerates preceding finishers.','Historical exhibition timestamps not established for all records.','No odds as features; settlement is retrospective only.','No production activation.']}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
    with gzip.open(args.out/'race-rows.json.gz','wt',encoding='utf8') as f:
        for row in resultrows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item())+'\n')
    print(json.dumps({**report,'models':{m:x['all'] for m,x in models.items()}},ensure_ascii=False,default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','db','side','checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',default='2026-03-01');p.add_argument('--end',default='2026-12-09')
    main(p.parse_args())
