"""Annual chronological feature-family audit; no live predictions or purchases."""
import argparse,collections,datetime,itertools,json,math,re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from annual_chronological_benchmark import table,key,norm,num,ORD
LANES=set(range(1,7))
O=np.array(ORD)-1
TRIOS=list(itertools.combinations(range(1,7),3))
GROUP=np.array([TRIOS.index(tuple(sorted(o))) for o in ORD])
AGG=np.eye(20)[GROUP]
def parse_number(s):
    try:
        x=float(norm(s).replace("%","").replace(",",""))
        return (x,0.) if math.isfinite(x) and x>=0 else (0.,1.)
    except (ValueError,TypeError):return (0.,1.)
def read_archive(p):
    keys={key(r) for r in table(p/"races.csv")}
    assert len(keys)==53796
    finish=collections.defaultdict(lambda:collections.defaultdict(set))
    entries=collections.defaultdict(lambda:collections.defaultdict(set))
    payouts=collections.defaultdict(set)
    for r in table(p/"finishes.csv"):
        l=num(r["lane"])
        if l in LANES:finish[key(r)][l].add(num(r["finish"]))
    for r in table(p/"entries.csv"):
        l=num(r["lane"])
        if l in LANES:entries[key(r)][l].add(tuple(r[f] for f in ("registration","grade","national","local","motor_rate","boat_rate")))
    for r in table(p/"payouts.csv"):
        market=norm(r["market"])
        if market not in ("3連単","3連複"):continue
        s=norm(r["combination"])
        if not re.fullmatch(r"[1-6](?:[-–－]?[1-6]){2}",s):continue
        o=tuple(map(int,re.findall("[1-6]",s)))
        y=num(r["yen"].replace(",",""))
        if len(set(o))==3 and y and y>0:payouts[key(r),market].add((o if market=="3連単" else tuple(sorted(o)),y))
    valid={};bad=collections.Counter()
    for k in sorted(keys):
        f=finish[k]
        if set(f)!=LANES or any(len(x)!=1 for x in f.values()) or {next(iter(x)) for x in f.values()}!=LANES:
            bad["nonstandard_or_missing_finish"]+=1;continue
        order=tuple(sorted(f,key=lambda l:next(iter(f[l]))))[:3]
        p3=payouts[k,"3連単"]
        if len(p3)!=1 or next(iter(p3))[0]!=order:
            bad["missing_or_conflicting_trifecta_payout"]+=1;continue
        p2=payouts[k,"3連複"]
        trio=next(iter(p2))[1] if len(p2)==1 and next(iter(p2))[0]==tuple(sorted(order)) else 0
        es=entries[k]
        e=None
        if set(es)==LANES and all(len(x)==1 for x in es.values()):
            es=[next(iter(es[l])) for l in range(1,7)]
            ids=[norm(x[0]) for x in es]
            if all(x.isdigit() and int(x)>0 for x in ids) and len(set(ids))==6:e=es
        valid[k]=(order,next(iter(p3))[1],trio,e)
    assert len(valid)>30000 and len(valid)+sum(bad.values())==len(keys)
    return keys,valid,bad
def rates(c):
    n,w,t=c
    return [(w+2)/(n+12),(t+6)/(n+12),math.log1p(n)]
def feature_rows(valid):
    nat=np.zeros(120);local=np.zeros((24,120))
    allr=collections.defaultdict(lambda:np.zeros(3))
    lane=collections.defaultdict(lambda:np.zeros(3))
    windows=(7,14,30,60,90)
    recent={w:collections.defaultdict(lambda:np.zeros(3)) for w in windows}
    queues={w:collections.deque() for w in windows}
    pair=collections.defaultdict(lambda:[0,0])
    pair_coverage=collections.Counter()
    byday=collections.defaultdict(list)
    for k,v in valid.items():byday[k[0]].append((k,v))
    rows=[];coverage=collections.Counter()
    for d,rs in sorted(byday.items()):
        day=datetime.date.fromisoformat(d).toordinal()
        for w in windows:
            q=queues[w]
            while q and q[0][0]<day-w:
                _,reg,delta=q.popleft();recent[w][reg]-=delta
        for k,(o,p3,p2,e) in rs:
            coverage["verified_normal"]+=1
            if e is None:coverage["entry_incomplete"]+=1;continue
            coverage["complete_entry"]+=1
            v=k[1]-1
            prior=(nat+1)/(nat.sum()+120)
            prior=(local[v]+120*prior)/(local[v].sum()+120)
            feats=[];labels=[]
            ids=[norm(x[0]) for x in e]
            for i,(reg,grade,nat_rate,loc_rate,motor,boat) in enumerate(e):
                reg=norm(reg);grade=norm(grade)
                course=np.eye(6)[i].tolist()
                skill=[float(grade==g) for g in ("A1","A2","B1","B2")]+list(parse_number(nat_rate))+list(parse_number(loc_rate))
                gear=list(parse_number(motor))+list(parse_number(boat))
                hist=rates(allr[reg])+rates(lane[reg,i])
                rolling=[z for w in windows for z in rates(recent[w][reg])]
                match=[pair.get((reg,other),(0,0)) for other in ids if other!=reg]
                n=sum(x[0] for x in match);wins=sum(x[1] for x in match)
                seen=sum(x[0]>0 for x in match)
                match_features=[(wins+10)/(n+20),math.log1p(n),seen/5]
                pair_coverage["rider_rows"]+=1
                pair_coverage["with_any_comparable_pair"]+=int(n>0)
                feats.append(course+skill+gear+hist+rolling+match_features)
                labels.append(o.index(i+1) if i+1 in o else 3)
            rows.append((k,ORD.index(o),GROUP[ORD.index(o)],p3,p2,prior,np.array(feats),labels))
        for k,(o,_,__,e) in rs:
            j=ORD.index(o);nat[j]+=1;local[k[1]-1,j]+=1
            if e is None:continue
            for i,x in enumerate(e):
                reg=norm(x[0]);delta=np.array([1,int(i+1==o[0]),int(i+1 in o)])
                allr[reg]+=delta;lane[reg,i]+=delta
                for w in windows:
                    recent[w][reg]+=delta;queues[w].append((day,reg,delta))
            ids=[norm(x[0]) for x in e]
            ranks={l:i for i,l in enumerate(o)}
            # Only compare pairs whose order is known from verified top-three results.
            for i,j in itertools.combinations(range(6),2):
                ri=ranks.get(i+1,3);rj=ranks.get(j+1,3)
                if ri==rj:continue
                for u,v,win in ((i,j,ri<rj),(j,i,rj<ri)):
                    h=pair[ids[u],ids[v]];h[0]+=1;h[1]+=int(win)
    assert len(rows)==coverage["complete_entry"]
    return rows,dict(coverage)|{"pair_coverage":dict(pair_coverage)}
def measure(q,y,p,mask):
    n=int(mask.sum())
    if not n:return {"n":0}
    q=q[mask];y=y[mask];p=p[mask];i=np.arange(n)
    hit=q.argmax(1)==y;paid=p*hit;total=int(paid.sum())
    return {"n":n,"hits":int(hit.sum()),"hit_pct":100*float(hit.mean()),"log_loss":float(-np.log(q[i,y].clip(1e-15)).mean()),"brier":float((1-2*q[i,y]+(q*q).sum(1)).mean()),"roi":total/n,"profit":total-100*n,"max_payout_share_pct":100*int(paid.max())/total if total else None}
def main(a):
    keys,valid,bad=read_archive(a.annual)
    rows,coverage=feature_rows(valid)
    assert len(rows)>20000,(coverage,len(rows))
    d=np.array([x[0][0] for x in rows]);v=np.array([x[0][1] for x in rows])
    yt=np.array([x[1] for x in rows]);yf=np.array([x[2] for x in rows])
    pt=np.array([x[3] for x in rows]);pf=np.array([x[4] for x in rows])
    base=np.stack([x[5] for x in rows]);X=np.stack([x[6] for x in rows]);Y=np.array([x[7] for x in rows])
    assert X.shape[2]==42 and np.isfinite(X).all()
    common=list(range(24))
    windows=(7,14,30,60,90)
    groups={"combined_"+str(w)+"d":common+list(range(24+3*i,27+3*i)) for i,w in enumerate(windows)}
    groups["combined_30d_pair"]=groups["combined_30d"]+list(range(39,42))
    groups["combined_all_windows"]=list(range(39))
    groups["combined_all_windows_pair"]=list(range(42))
    pred={"venue_frequency":base}
    evalmask=d>="2026-02-01"
    months=sorted(set(x[:7] for x in d[evalmask]))
    for name,cols in groups.items():
        q=base.copy()
        for m in months:
            train=d<m+"-01";test=np.char.startswith(d,m)
            assert train.sum()>500
            xtr=X[train][:,:,cols].reshape(-1,len(cols));xte=X[test][:,:,cols].reshape(-1,len(cols))
            scaler=StandardScaler().fit(xtr)
            model=LogisticRegression(C=.3,max_iter=120,solver="lbfgs",random_state=20261213)
            model.fit(scaler.transform(xtr),Y[train].ravel())
            assert np.array_equal(model.classes_,np.arange(4))
            p=model.predict_proba(scaler.transform(xte)).reshape(-1,6,4)
            z=p[:,O[:,0],0]*p[:,O[:,1],1]*p[:,O[:,2],2]
            q[test]=z/z.sum(1,keepdims=True)
        pred[name]=q
        print(json.dumps({"model_done":name,"n":int(evalmask.sum())}),flush=True)
    report={"research_only":True,"annual_n":len(keys),"verified_normal":len(valid),"coverage":coverage,"invalid":dict(bad),"evaluation_range":["2026-02-01","2026-12-12"],"evaluation_n":int(evalmask.sum()),"warmup_complete_entry":int((~evalmask).sum()),"models":{}}
    for name,q in pred.items():
        assert np.isfinite(q).all() and np.allclose(q.sum(1),1)
        f=q@AGG
        marg=np.stack([q@np.eye(6)[O[:,j]] for j in range(3)],axis=1)
        truth=O[yt]
        def compare(mask):
            n=int(mask.sum())
            pos={}
            if n:
                for j in range(3):
                    p=marg[mask,j,:];y=truth[mask,j]
                    pos[str(j+1)]={"n":n,"hit_pct":100*float((p.argmax(1)==y).mean()),"log_loss":float(-np.log(p[np.arange(n),y].clip(1e-15)).mean())}
            return {"trifecta":measure(q,yt,pt,mask),"trio":measure(f,yf,pf,mask&(pf>0)),"position_marginals":pos}
        report["models"][name]={"overall":compare(evalmask),"monthly":{m:compare(evalmask&np.char.startswith(d,m)) for m in months},"venue":{str(i):compare(evalmask&(v==i)) for i in range(1,25)}}
    report["limitations"]=["Historical reconstruction, not production predictions. Jan warmup, every later month trained on earlier months only. Rider histories updated after each date; no same-day outcomes used.","Common normal-result and complete-entry cohort; incomplete inputs and nonstandard settlement disclosed. Historical entry snapshot availability before deadline is not independently verified.","Eight predeclared logistic feature sets plus venue-frequency benchmark. Thirty-day combined baseline reconstructed on the same rows; five rolling windows, pairwise known-order history, and rank marginals. Earlier annual outcomes were inspected, so retrospective comparisons are exploratory; no model or hyperparameter chosen using this run's test outcomes. Actual payouts used only in evaluation; one-point virtual settlement with no odds or real purchases. No claims of future profitability or automatic production changes."]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="models"}|{"models":{k:v["overall"] for k,v in report["models"].items()}},ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("annual","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
