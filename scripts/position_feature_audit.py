"""Position-specific chronological feature ablation, derived from pinned annual model definitions.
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
    
    N=len(keys)
    lanes=set(range(1,7))
    entries=defaultdict(dict);fin=defaultdict(dict);ex=defaultdict(dict)
    bad=set();badf=set();bade=set()
    def put(rows,bad,k,l,v):
        if l in rows[k] and rows[k][l]!=v:bad.add(k)
        rows[k][l]=v
    def num(v):
        try:
            v=float(v);return v if np.isfinite(v) else None
        except (TypeError,ValueError):return None
    with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
        for d,v,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-09'"):
            put(entries,bad,(d,v,r),l,reg)
        for d,v,r,l,reg,f,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,start FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-09'"):
            try:f=int(f)
            except (TypeError,ValueError):continue
            if f in lanes:put(fin,badf,(d,v,r),l,(reg,f,num(st)))
    with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
        for d,v,r,l,reg,t,st in db.execute("SELECT day,venue,race,lane,registration,time,st FROM preview"):
            t=num(t)
            if t is not None and 5<t<9:put(ex,bade,(d,v,r),l,(reg,t,num(st)))
    def valid(k):
        a=entries.get(k,{})
        return k not in bad and set(a)==lanes and all(a.values()) and len(set(a.values()))==6
    byday=defaultdict(list);requests=defaultdict(list)
    for k,a in fin.items():
        if valid(k) and k not in badf and set(a)==lanes and {v[1] for v in a.values()}==lanes and all(a[l][0]==entries[k][l] for l in lanes):byday[k[0]].append(k)
    for i,k in enumerate(keys):requests[k[0]].append(i)
    H=defaultdict(deque);P=defaultdict(deque)
    R=np.zeros((N,6,15));O=np.zeros((N,6,8));E=np.zeros((N,6,9))
    identity=np.zeros(N,bool);exok=np.zeros(N,bool);pairok=np.zeros((N,6),bool)
    def trim(h,t,w):
        while h and h[0][0]<t-w:h.popleft()
        return list(h)
    def avg(a,fn,prior):return sum(fn(x) for x in a)/(len(a)+prior)
    for d in sorted(set(byday)|set(requests)):
        t=date.fromisoformat(d).toordinal()
        for i in requests[d]:
            k=keys[i]
            if not valid(k):continue
            identity[i]=True;a=entries[k]
            for l in range(1,7):
                reg=a[l];h=trim(H[reg],t,90);v=[]
                for w in (14,30,90):
                    s=[x for x in h if x[0]>=t-w];sl=[x for x in s if x[1]==l];ss=[x for x in s if x[3] is not None and 0<=x[3]<=.5]
                    v += [np.log1p(len(s))/5,avg(s,lambda x:float(x[2]>3)-.5,12),avg(sl,lambda x:float(x[2]>3)-.5,8),avg(ss,lambda x:(x[3]-.17)*10,12),avg(s,lambda x:(x[2]-3.5)/3,12)]
                R[i,l-1]=v
                p=[];cnt=[];joint=[]
                for j in range(1,7):
                    if j==l:continue
                    ph=trim(P[reg,a[j]],t,180)
                    p.append(avg(ph,lambda x:x[1],6));cnt.append(np.log1p(len(ph))/4)
                    joint.append(avg(ph,lambda x:x[2],6))
                pairok[i,l-1]=any(cnt)
                O[i,l-1]=[np.mean(p),min(p),max(p),np.mean(cnt),max(cnt),np.mean(joint),min(joint),max(joint)]
            b=ex.get(k,{})
            if k not in bade and set(b)==lanes and all(b[l][0]==a[l] for l in lanes):
                exok[i]=True
                et=np.array([b[l][1] for l in range(1,7)])
                st=np.array([b[l][2] if b[l][2] is not None else np.nan for l in range(1,7)])
                ok=np.isfinite(st)&(st>=0)&(st<=.5)
                for l in range(6):
                    E[i,l]=[(et[l]-et.mean())/.1,(et[l]-et.min())/.1,(et<et[l]).sum()/5,(st[l]-.17)*10 if ok[l] else 0,float(ok[l]),float(np.isfinite(st[l]) and st[l]<0),1,(et[l]-et[l-1])/.1 if l else 0,(et[l]-et[l+1])/.1 if l<5 else 0]
        # Strict date boundary: update only after every feature for this date was built.
        for k in byday[d]:
            a=fin[k]
            for l,(reg,f,st) in a.items():
                H[reg].append((t,l,f,st))
                for j,(other,fo,_) in a.items():
                    if l!=j:P[reg,other].append((t,float(f>fo)-.5,float(f>3 and fo>3)-.2))
    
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
    def rel(a):return np.concatenate([a,a-a.mean(axis=1,keepdims=True)],axis=2)
    def probs(z):
        z=np.exp(np.clip(z,-30,30));i,j,k=ORD.T
        q=z[:,0,i]/z[:,0].sum(1)[:,None]
        q*=z[:,1,j]/(z[:,1].sum(1)[:,None]-z[:,1,i])
        q*=z[:,2,k]/(z[:,2].sum(1)[:,None]-z[:,2,i]-z[:,2,j])
        assert np.allclose(q.sum(1),1)
        return q
    lane=x[:,:,:6];venue=x[:,:,13:157];rates=x[:,:,9:13]
    families={
       'A_refit_current14':x,
       'B_refit_skill_course':np.concatenate([lane,x[:,:,6:11],rel(short[:,:,9:12])],axis=2),
       'C_refit_exhibition':np.concatenate([lane,shape,rel(past)],axis=2),
       'D_refit_equipment':np.concatenate([lane,rel(rates[:,:,2:4]),x[:,:,158:159]],axis=2),
       'E_refit_venue':np.concatenate([lane,venue],axis=2),
       'F_refit_recent_form':np.concatenate([lane,rel(hist),rel(short)],axis=2)}
    gfeat=np.concatenate([lane,x[:,:,6:13],rel(rates),shape,rel(past),rel(hist),rel(short),np.broadcast_to(np.eye(24)[vv-1][:,None,:],(N,6,24))],axis=2)
    trios=np.asarray(TRIOS);mapping=np.eye(20)[GROUP]
    absent=~(ORD[:,:,None]==np.arange(6)).any(1)
    pairs=np.array(list(itertools.combinations(range(6),2)))
    pairmap=absent[:,pairs].all(2).astype(float)
    truth=(ORD[None,:,:]==y[:,None,:]).all(2).argmax(1);truthf=GROUP[truth]
    from x_frozen_feature_adapter import MAP as XMAP,INC as XINC,GROUP as XGROUP,GIDX as XGIDX,FEAT as XFEAT
    xtruth=XGROUP[truth];context_families={'recent':R,'opponents':O,'exhibition':E,'combined':np.concatenate([R,O,E],axis=2)}
    sf=np.concatenate([lane,x[:,:,6:13],shape,rel(past),rel(hist),rel(short)],axis=2).astype(np.float32)
    def set_features(z):
        v=z[:,trios,:];return np.concatenate([v.mean(2),v.max(2)-v.min(2)],axis=2).astype(np.float32)
    def direct_trio(train,ix):
        z=set_features(sf[train]);t=truthf[train];rr=np.arange(len(z))
        def loss(w):
            a=z@w;lp=a-logsumexp(a,axis=1,keepdims=True);p=np.exp(lp);p[rr,t]-=1
            return float(-lp[rr,t].mean()+.008*(w@w)),np.einsum('nl,nld->d',p,z,optimize=True)/len(z)+.016*w
        opt=minimize(loss,np.zeros(z.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-9})
        if not opt.success:raise RuntimeError(str(opt.message))
        a=set_features(sf[ix])@opt.x;return np.exp(a-logsumexp(a,axis=1,keepdims=True))
    def context_fit_apply(g,ix,prior):
        # G is out-of-fold: generated during Feb warm-up and subsequent months.
        # All context and calibration inputs must be strictly earlier dates.
        old=np.flatnonzero(prior);base=g[old]@XMAP;cur=g[ix]@XMAP
        if len(old)<100:return None
        parts=[cur]
        for name,f in context_families.items():
            f=rel(f);scale=np.maximum(np.sqrt(np.mean(f[old]**2,axis=(0,1))),.05)
            z=np.clip(f/scale,-8,8);a=z[old];tt=xtruth[old];lp=np.log(base.clip(1e-15));rr=np.arange(len(old))
            def loss(w):
                p=lp+(a@w)@XINC.T;p-=logsumexp(p,axis=1,keepdims=True)
                q=np.exp(p);q[rr,tt]-=1
                return float(-p[rr,tt].mean()+.01*(w@w)),np.einsum('nl,nld->d',q@XINC,a,optimize=True)/len(a)+.02*w
            opt=minimize(loss,np.zeros(f.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':200})
            if not opt.success:raise RuntimeError(str(opt.message))
            a=np.log(cur.clip(1e-15))+(z[ix]@opt.x)@XINC.T
            parts.append(np.exp(a-logsumexp(a,axis=1,keepdims=True)))
        # This is a March-start context consensus refit, not the exact frozen X20.
        marg=np.mean(parts,axis=0)
        q=g[ix]*(marg/cur)[:,XGROUP]
        assert np.allclose(q.sum(1),1)
        return q
    resultrows=[];periods=[];g=np.full((N,120),np.nan,dtype=np.float32)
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
            if q is not None:
                pick=[int(z)+1 for z in ORD[best[j]]];rank=sorted(range(6),key=lambda l:(-marg[j,l],l))
                exs={'marginal':rank[:2],'joint':pairs[joint[j].argmax()],'conditional': [rank[0],max((l for l in range(6) if l!=rank[0]),key=lambda l:(float(joint[j,np.flatnonzero((pairs==rank[0]).any(1)&(pairs==l).any(1))[0]]),-l))]}
                row.update(trifecta=pick,trifecta_hit=best[j]==truth[i],trifecta_paid=(int(p3t[i])*int(best[j]==truth[i])+100*int(bool(set(rr or [])&set(pick)))) if scored else None,loss=float(-np.log(max(float(q[j,truth[i]]),1e-15))),first_correct=pick[0]==row['actual'][0],first_lane1=pick[0]==1,overlap=len(actual&set(pick)),exclusion={})
                for label,p in exs.items():
                    ex={int(l)+1 for l in p};left=set(range(1,7))-ex;h=not ex&actual
                    n3=sum(bool(set(rr or [])&set(z)) for z in itertools.permutations(left,3));nf=sum(bool(set(rr or [])&set(z)) for z in itertools.combinations(left,3))
                    row['exclusion'][label]=dict(excluded=sorted(ex),hit=h,paid3t=int(p3t[i])*int(h)+100*n3 if scored else None,paid3f=int(p3f[i])*int(h)+100*nf if scored else None)
            resultrows.append(row)
    # Hold first/second scores fixed; only third-stage features change.
    feature_sets={
        'baseline_A':x,
        'third_skill_course':families['B_refit_skill_course'],
        'third_exhibition':families['C_refit_exhibition'],
        'third_equipment':families['D_refit_equipment'],
        'third_venue':families['E_refit_venue'],
        'third_recent_form':families['F_refit_recent_form'],
        'third_A_plus_recent':np.concatenate([x,rel(R),rel(short)],axis=2),
        'third_A_plus_opponents':np.concatenate([x,rel(O)],axis=2),
        'third_A_plus_exhibition':np.concatenate([x,rel(E)],axis=2),
        'third_A_plus_all':np.concatenate([x,rel(R),rel(short),rel(O),rel(E)],axis=2)}
    for m in sorted(set(dd.astype('U7'))):
        if m<args.start[:7] or m>args.end[:7]:continue
        train=dd<m+'-01';ix=np.flatnonzero((dd.astype('U7')==m)&(dd>=args.start)&(dd<=args.end))
        if not len(ix) or train.sum()<1000:continue
        assert max(dd[train])<min(dd[ix])
        first_second=np.stack([x[ix]@fit(x[train],y[train],stage) for stage in (0,1)],axis=1)
        for name,z in feature_sets.items():
            third=z[ix]@fit(z[train],y[train],2)
            q=probs(np.concatenate([first_second,third[:,None,:]],axis=1))
            before=len(resultrows)
            record(name,ix,q)
            # True first/second are used only for an explicitly labelled diagnostic,
            # never for a forecast, a candidate selection or the main accuracy score.
            oracle=third.copy()
            oracle[np.arange(len(ix)),y[ix,0]]=-np.inf
            oracle[np.arange(len(ix)),y[ix,1]]=-np.inf
            oracle_pick=oracle.argmax(1)
            for row,j in zip(resultrows[before:],range(len(ix))):
                row['oracle_third_correct']=bool(oracle_pick[j]==y[ix[j],2])
                row['second_correct']=row['trifecta'][1]==row['actual'][1]
                row['third_correct']=row['trifecta'][2]==row['actual'][2]
                row['trio_overlap']=len(set(row['trio'])&set(row['actual']))
        periods.append(dict(month=m,training_n=int(train.sum()),training_through=str(max(dd[train])),test_n=len(ix)))
        print(json.dumps(periods[-1]),flush=True)
    def metrics(rows):
        n=len(rows);sc=[r for r in rows if r['settlement_verified']];s=len(sc)
        out={'predicted_n':n,'settled_n':s,'unsettled_n':n-s}
        def market(paid,hit,stake):
            if not s:return None
            p=sum(paid(r) for r in sc);h=sum(hit(r) for r in sc)
            return {'n':s,'hits':h,'hit_pct':100*h/s,'stake':stake*s,'paid':p,'profit':p-stake*s,'roi':100*p/(stake*s)}
        out['3f']=market(lambda r:r['trio_paid'],lambda r:r['trio_hit'],100)
        if rows and 'trifecta' in rows[0]:
            out['3t']=market(lambda r:r['trifecta_paid'],lambda r:r['trifecta_hit'],100)
            out['first_accuracy_pct']=100*sum(r['first_correct'] for r in rows)/n
            for field in ('second_correct','third_correct','oracle_third_correct'):
                out[field+'_pct']=100*sum(r[field] for r in rows)/n
            out['trio_two_plus_pct']=100*sum(r['trio_overlap']>=2 for r in rows)/n
            out['settled_third_correct_pct']=100*sum(r['third_correct'] for r in sc)/s if s else None
            out['first_lane1_pct']=100*sum(r['first_lane1'] for r in rows)/n
            out['two_plus_pct']=100*sum(r['overlap']>=2 for r in rows)/n
            out['logloss']=sum(r['loss'] for r in rows)/n
            out['exclusions']={label:{m:market(lambda r:r['exclusion'][label]['paid'+m],lambda r:r['exclusion'][label]['hit'],stake) for m,stake in [('3t',2400),('3f',400)]} for label in ('marginal','joint','conditional')}
        return out
    names=sorted({r['model'] for r in resultrows})
    models={}
    for name in names:
        rr=[r for r in resultrows if r['model']==name]
        models[name]={'all':metrics(rr),'monthly':{m:metrics([r for r in rr if r['key'][0].startswith(m)]) for m in sorted(set(r['key'][0][:7] for r in rr))},'venue':{str(v):metrics([r for r in rr if r['key'][1]==v]) for v in range(1,25)}}
    target_keys={k for k in universe if args.start<=k[0]<=args.end}
    covered={tuple(r['key']) for r in resultrows}
    report={'research_only':True,'retrospective':True,'requested_period':[args.start,args.end],'actual_last_input':str(max(dd)),'target_n':len(target_keys),'common_feature_predicted_n':len(covered),'uncovered_target_n':len(target_keys-covered),'periods':periods,'models':models,'limitations':['First and second stage score functions fixed across variants; the joint MAP order may still differ.','True first and second are used only for oracle diagnostic, never as prediction inputs.','Same complete-feature cohort; uncovered races remain counted, not silently discarded.','Historical exhibition observation times not established for all records.','No odds as features; returns shown only as retrospective settlement metrics, not a selection target.','No production activation.']}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item())+'\n')
    with gzip.open(args.out/'race-rows.json.gz','wt',encoding='utf8') as f:
        for row in resultrows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),default=lambda x:x.item())+'\n')
    print(json.dumps({**report,'models':{m:x['all'] for m,x in models.items()}},ensure_ascii=False,default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','db','side','checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',default='2026-03-01');p.add_argument('--end',default='2026-12-09')
    main(p.parse_args())
