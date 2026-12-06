"""Research only: chronological rank-conditional probabilities and error diagnosis.
No market odds, payout-based training, quota, or live decision.
"""
import argparse, gzip, hashlib, io, json
from collections import Counter, defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from model.archives import program, results, text, validate
from model.runtime import features, GROUP, KEYS, ORDERS
from scripts.replay_five_bias_calibration import rank, metric, normalize, FIRST, INCLUDED, ORDER_KEYS

POLICY="rank-conditional-interactions-v1"
O=np.array(ORDERS)-1
LANE=np.arange(6)
PAIRS=np.array([(a,b) for a in range(6) for b in range(6) if a!=b])
PAIR_INDEX={(int(a),int(b)):i for i,(a,b) in enumerate(PAIRS)}
OI=np.array([PAIR_INDEX[tuple(x[:2])] for x in O])
MODES=("global_interactions","venue_interactions","pooled_interactions")
def design(X):
    # Base features use only official program and already completed days.
    # X columns 6,8,10,11,16 respectively: win rate, motor, ST, past finish, top3.
    vals=X[:,[6,7,8,9,10,11,16]]
    relative=vals-vals.mean(0)
    inner=(LANE==0).astype(float)[:,None]
    lane=(LANE-2.5)[:,None]/2.5
    # A boat's rating relative to the field, including the inside boat.
    # Explicit lane/rating and lane/motor interactions.
    return np.column_stack((X,relative,vals-vals[0],
        relative[:,[0,2,4,5]]*lane,
        relative[:,[0,2,4,5]]*inner,
        np.eye(6)*relative[:,0,None],np.eye(6)*relative[:,2,None],
        np.eye(6)*relative[:,4,None],
        np.full(6,X[0,6])*lane[:,0],
        np.full(6,X[0,8])*lane[:,0]))
def conditional(D,X,previous):
    cols=[D]
    for j in previous:
        distance=(LANE-j)/5.
        relative=X[:,[6,8,10,11]]-X[j,[6,8,10,11]]
        # What changes if a particular boat is already ahead?
        cols.append(np.column_stack((distance,np.abs(distance),LANE<j,np.abs(LANE-j)==1,
           np.eye(6)*((j-2.5)/2.5),relative,relative*distance[:,None],
           np.eye(6)*(j==0))))
    return np.column_stack(cols)
def training_row(X,Y):
    D=design(X)
    return tuple(conditional(D,X,Y[:k]) for k in range(3))
def masked_soft(z,mask):
    z=np.where(mask,z,-1e9); p=np.exp(z-z.max(axis=-1,keepdims=True));p=np.where(mask,p,0.)
    return p/p.sum(axis=-1,keepdims=True)
def fit(A,Y,k,center=None,penalty=.005):
    n,_,f=A.shape
    mask=np.ones((n,6),bool);ii=np.arange(n)
    for j in range(k):mask[ii,Y[:,j]]=False
    y=Y[:,k]
    if center is None:center=np.zeros(f)
    def fun(w):
        z=A@w;p=masked_soft(z,mask)
        delta=w-center
        loss=-np.log(np.maximum(p[ii,y],1e-15)).mean()+penalty*np.dot(delta,delta)
        p[ii,y]-=1
        grad=np.einsum("nl,nlf->f",p,A)/n+2*penalty*delta
        return loss,grad
    res=minimize(fun,center,jac=True,method="L-BFGS-B",options={"maxiter":60,"ftol":1e-8})
    if not np.isfinite(res.x).all():raise ValueError("nonfinite fitted model")
    return res.x
def train(rows,d):
    assert all(r[0]<d for r in rows)
    Y=np.array([r[2] for r in rows]);V=np.array([r[1] for r in rows])
    global_w=[];local={v:[] for v in range(1,25)}
    for k in range(3):
        A=np.array([r[3][k] for r in rows])
        w=fit(A,Y,k);global_w.append(w)
        for v in local:
            m=V==v
            # A local model is regularized toward the pooled model.
            local[v].append(fit(A[m],Y[m],k,w,.05) if m.sum()>=150 else w.copy())
    return global_w,local
def race_design(X):
    D=design(X)
    A1=np.array([conditional(D,X,[a]) for a in LANE])
    A2=np.array([conditional(D,X,[a,b]) for a,b in PAIRS])
    m1=~np.eye(6,dtype=bool)
    m2=np.ones((30,6),bool)
    m2[np.arange(30)[:,None],PAIRS]=False
    return D,A1,A2,m1,m2
def predict(Z,W):
    D,A1,A2,m1,m2=Z
    p0=masked_soft(D@W[0],np.ones(6,bool))
    p1=masked_soft(A1@W[1],m1)
    p2=masked_soft(A2@W[2],m2)
    q=p0[O[:,0]]*p1[O[:,0],O[:,1]]*p2[OI,O[:,2]]
    assert abs(q.sum()-1)<1e-10
    return q
def get_baseline(path):
    rows={}
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line);k=r["date"],r["venue"],r["race"]
            assert k not in rows and r["odds_used"] is False
            rows[k]=r
    return rows
def quality(q,truth,z):
    t,y=truth;p=q@GROUP
    z["n"]+=1
    z["logloss3f"]-=float(np.log(max(p[y],1e-15)))
    z["logloss3t"]-=float(np.log(max(q[t],1e-15)))
    z["brier3f"]+=float(p@p-2*p[y]+1)
    z["brier3t"]+=float(q@q-2*q[t]+1)
    z["first_expected"]+=q@FIRST;z["first_actual"]+=FIRST[t]
    z["trio_expected"]+=q@INCLUDED;z["trio_actual"]+=INCLUDED[t]
def blank():
    return dict(n=0,logloss3f=0.,logloss3t=0.,brier3f=0.,brier3t=0.,
        first_expected=np.zeros(6),first_actual=np.zeros(6),
        trio_expected=np.zeros(6),trio_actual=np.zeros(6),selected_first=np.zeros(6),selected_trio=np.zeros(6),
        first_marginal_hits=0,first_marginal_non1_picks=0,first_marginal_non1_hits=0)
def bins(X,v):
    gap=float(X[0,6]-max(X[1:,6]));motor=float(X[0,8]-max(X[1:,8]))
    # fixed, predeclared bins; not a search for profitable segments
    def binval(x,cuts):return str(int(np.searchsorted(cuts,x,side="right")))
    return ["all","venue:"+str(v),
        "one_winrate_gap:"+binval(gap,[-1.,0.,1.]),
        "one_motor_gap:"+binval(motor,[-1.,-.5,0.]),
        "one_grade:"+("A1" if X[0,12] else "A2" if X[0,13] else "B"),
        "one_ST_relative:"+binval(float(X[0,10]-np.mean(X[1:,10])),[-.1,0.,.1])]
def run(a):
    base=get_baseline(a.baseline);bdoc=json.loads(a.base_report.read_text())
    assert len(base)==bdoc["coverage"]["predicted"]
    weights=json.loads(a.weights.read_text())["models"];dates={x["effective"] for x in weights}
    hist=defaultdict(lambda:deque(maxlen=20));train_days=deque();bank=[];seen=set()
    model=None;metrics=defaultdict(lambda:[0,0,0,0]);scores=defaultdict(blank)
    diagnosis=defaultdict(lambda:dict(n=0,one_loss=0,base_one_picks=0,base_one_pick_losses=0,
         new_one_picks=0,new_one_pick_losses=0,base_first_hits=0,new_first_hits=0,
         new_one_expected=0.,winner_counts=np.zeros(6)))
    generations=[];coverage=Counter();missing=[]
    def add(mode,market,scope,hit,pay):
        z=metrics[mode,market,scope];z[0]+=1;z[1]+=hit;z[2]+=pay*hit;z[3]=max(z[3],pay*hit)
    start=date(2026,1,1)
    with a.ledger.open("wb") as target,gzip.GzipFile(filename="",fileobj=target,mode="wb",mtime=0) as gz,io.TextIOWrapper(gz,encoding="utf-8",newline="\n") as out:
        for i in range((a.end-start).days+1):
            d=start+timedelta(days=i);day=str(d)
            if day in dates:
                while train_days and train_days[0][0]<d-timedelta(days=90):train_days.popleft()
                rr=[r for _,rows in train_days for r in rows];assert len(rr)>=1000
                model=train(rr,d)
                generations.append(dict(effective=day,trained_from=str(rr[0][0]),trained_through=str(rr[-1][0]),samples=len(rr),
                    global_weights=[x.tolist() for x in model[0]],venue_weights={str(v):[x.tolist() for x in w] for v,w in model[1].items()}))
                print("fitted",day,len(rr),flush=True)
            bp=a.raw/day/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(day);continue
            pp=program(text(bp));actual=results(text(kp));pending=[]
            for (v,r),b in sorted(pp.items()):
                if set(b)!=set(range(1,7)):continue
                coverage["complete_entries"]+=1
                b0={k:(x[0],*x[2:]) for k,x in b.items()}
                X=features(b0,v,hist)[0];key=(day,v,r)
                lanes,pay,_=actual.get((v,r),({}, {}, ""))
                valid=validate(b,lanes,pay)=="分析対象"
                if model is None:coverage["warmup"]+=1
                else:
                    old=base[key];seen.add(key);coverage["predicted"]+=1
                    Z=race_design(X);g,l=model
                    qg=predict(Z,g);ql=predict(Z,l[v]);qq=(qg+ql)/2
                    dist=dict(zip(MODES,(qg,ql,qq)));pred={m:rank(q) for m,q in dist.items()}
                    row=dict(date=day,venue=v,race=r,odds_used=False,policy=POLICY,
                       training_through=generations[-1]["trained_through"],predictions=pred,settlement=old["settlement"])
                    assert (old["settlement"]=="settled")==valid
                    if valid:
                        coverage["settled"]+=1
                        win,p3=next(iter(pay["３連複"].items()));order,pt=next(iter(pay["３連単"].items()))
                        k3="-".join(map(str,win));kt="-".join(map(str,order));y=KEYS.index(k3);t=ORDER_KEYS.index(kt)
                        assert (k3,kt,p3,pt)==tuple(old[x] for x in ("result_3f","result_3t","payout_3f","payout_3t"))
                        row.update(result_3f=k3,result_3t=kt,payout_3f=p3,payout_3t=pt)
                        for m,q in dist.items():
                            p=pred[m];first=int(p["trifecta"][0])-1;marg=q@FIRST;pick=int(marg.argmax())
                            for scope in ("all",day[:7],"venue:"+str(v)):
                                z=scores[m,scope];quality(q,(t,y),z)
                                z["selected_first"][first]+=1
                                for lane in p["trio"].split("-"):z["selected_trio"][int(lane)-1]+=1
                                z["first_marginal_hits"]+=pick==order[0]-1
                                z["first_marginal_non1_picks"]+=pick!=0
                                z["first_marginal_non1_hits"]+=pick!=0 and pick==order[0]-1
                                add(m,"3f",scope,p["trio"]==k3,p3)
                                add(m,"3t",scope,p["trifecta"]==kt,pt)
                                # Unconstrained 3t argmax is diagnostic only, separately counted.
                                add(m,"3t_independent",scope,int(q.argmax())==t,pt)
                        bpick=int(old["predictions"]["cal_current"]["trifecta"][0])
                        npick=int(pred["pooled_interactions"]["trifecta"][0])
                        for k in bins(X,v):
                            z=diagnosis[k];z["n"]+=1;z["one_loss"]+=order[0]!=1
                            z["base_one_picks"]+=bpick==1;z["base_one_pick_losses"]+=bpick==1 and order[0]!=1
                            z["new_one_picks"]+=npick==1;z["new_one_pick_losses"]+=npick==1 and order[0]!=1
                            z["base_first_hits"]+=bpick==order[0];z["new_first_hits"]+=npick==order[0]
                            z["new_one_expected"]+=float((qq@FIRST)[0]);z["winner_counts"][order[0]-1]+=1
                    out.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                if valid:
                    Y=np.array(sorted(lanes,key=lambda k:lanes[k][1])[:3])-1
                    pending.append((d,v,Y,training_row(X,Y)))
            # Outcomes update only after all races of the day.
            train_days.append((d,pending))
            while train_days and train_days[0][0]<d-timedelta(days=90):train_days.popleft()
            for (v,r),(lanes,pay,_) in sorted(actual.items()):
                if validate(pp.get((v,r),{}),lanes,pay)!="分析対象":continue
                for lane,(rid,finish,course,st) in sorted(lanes.items()):hist[v,rid].append((lane,finish,course,st))
    assert seen==set(base) and dict(coverage)==bdoc["coverage"]
    def quality_json(z):
        n=z["n"];return {k:(v/n).tolist() if isinstance(v,np.ndarray) else v/n if k!="n" else v for k,v in z.items()}
    def diag(z):
        return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in z.items()}
    report=dict(policy=POLICY,research_only=True,odds_used=False,first=str(start),last=str(a.end),
       coverage=dict(coverage),missing_days=missing,baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
       models=generations,results={"|".join(k):metric(z) for k,z in metrics.items()},
       quality={"|".join(k):quality_json(z) for k,z in scores.items()},one_boat_diagnostics={k:diag(z) for k,z in diagnosis.items()},
       baseline_results={k:v for k,v in bdoc["results"].items() if k.endswith("|all")},
       baseline_quality={k:v for k,v in bdoc["quality"].items() if k.endswith("|all")},
       limits=["Three research challengers compared with the same five calibrated baselines; no replacement of production.",
       "Three conditional stages use preceding finishes only as training labels, and enumerate every possible preceding finish in inference.",
       "Prior 90-day learning, monthly updates, regularized venue models; no odds, payouts or current-day results as inputs.",
       "First-boat loss bins are descriptive associations, not causal proof.",
       "No independent future holdout; no live purchase signals."])
    a.output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(json.dumps(report["coverage"]))
def selftest():
    X=np.zeros((6,18));X[:,:6]=np.eye(6)
    Z=race_design(X);W=[np.zeros(x.shape[-1]) for x in Z[:3]]
    q=predict(Z,W)
    assert np.allclose(q,1/120) and np.allclose(q@FIRST,1/6)
    assert np.allclose(q@GROUP,1/20)
    X[0,6]=2.;assert not np.allclose(design(X),design(np.zeros_like(X)))
    assert all(np.isfinite(x).all() for x in Z[:3])
    print("PASS: conditional order enumeration and probability normalization")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","weights","baseline","base-report","ledger","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=date.fromisoformat,required=True);selftest();run(p.parse_args())
