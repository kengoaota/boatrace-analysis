"""Five odds-free research variants, with common chronology and settlement.
No odds or payouts enter the prediction or model-selection functions.
These are new model versions, not the original odds-based families.
"""
import argparse,gzip,io,json,hashlib
from collections import Counter,defaultdict,deque
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from model.archives import program,results,text,validate
from model.runtime import features,KEYS,ORDERS,GROUP
from model.venue_research import Research
from scripts.replay_rolling_quant_annual import soft
MODES=("previous","current","new","quant_fixed","quant_weekly")
POLICY="five-odds-free-rolling-v1"
OI=np.array(ORDERS)-1
ORDER_KEYS=["-".join(map(str,x)) for x in ORDERS]
GROUP_INDEX=GROUP.argmax(1)
EXPERTS=("global","local","balanced","local70")
def ordered(X,W):
    s=np.exp(np.clip(X@W.T,-30,30));a,b,c=OI.T
    p=s[a,0]/s[:,0].sum()*s[b,1]/(s[:,1].sum()-s[a,1])*s[c,2]/(s[:,2].sum()-s[a,2]-s[b,2])
    return p/p.sum()
def distributions(X,w,local):
    g=ordered(X,w);l=ordered(X,local)
    return np.stack([g,l,(g+l)/2,.3*g+.7*l])
def rank(q,trio=None):
    q=np.asarray(q);p=q@GROUP
    j=int(p.argmax()) if trio is None else int(trio)
    order=np.flatnonzero(GROUP_INDEX==j)
    k=int(order[np.argmax(q[order])])
    return dict(trio=KEYS[j],trifecta=ORDER_KEYS[k],trio_probability=float(p[j]),order_probability=float(q[k]))
def select(hist,day,v,days,names,minimum):
    # Selection is based on prior log loss only; no market price or payout.
    rr=[x for x in hist[v] if day-timedelta(days=days)<=x[0]<day]
    if len(rr)<minimum:return None
    loss=np.sum([x[1] for x in rr],axis=0)
    return names[int(loss.argmin())]
def forecasts(X,w,local,new_probs,prior_weights,new_index,weekly_index):
    q=distributions(X,w,local)
    trio=new_probs[new_index]
    j=int(trio.argmax())
    new=rank(q[0],j)
    conditional=new["order_probability"]/max(new["trio_probability"],1e-15)
    new.update(trio_probability=float(trio[j]),order_probability=float(trio[j]*conditional))
    return {
        "previous":rank(prior_weights@q),
        "current":rank(q[0]),
        "new":new,
        "quant_fixed":rank(q[2]),
        "quant_weekly":rank(q[weekly_index]),
    },q
def metric(z):
    n,h,p,m=z
    return dict(n=n,hits=h,hit_rate=100*h/n if n else None,stake=100*n,paid=p,profit=p-100*n,roi=p/n if n else None,roi_without_max=(p-m)/n if n else None)
def run(a):
    wdoc=json.loads(a.weights.read_text());generations=wdoc["models"]
    for g in generations:assert g["trained_through"]<g["effective"]
    hist=defaultdict(lambda:deque(maxlen=20)); loss=defaultdict(deque); newloss=defaultdict(deque)
    state=Research();coverage=Counter();metrics=defaultdict(lambda:[0,0,0,0]);missing=[];weekly={};week=None
    def add(mode,market,d,v,hit,paid):
        for scope in ("all",str(d)[:7],"venue:"+str(v)):
            z=metrics[mode,market,scope];z[0]+=1;z[1]+=hit;z[2]+=paid;z[3]=max(z[3],paid)
    start=date(2026,1,1)
    with a.ledger.open("wb") as target,gzip.GzipFile(filename="",fileobj=target,mode="wb",mtime=0) as gz,io.TextIOWrapper(gz,encoding="utf-8",newline="\n") as out:
        for i in range((a.end-start).days+1):
            d=start+timedelta(days=i);day=str(d)
            bp=a.raw/day/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(day);continue
            eligible=[g for g in generations if g["effective"]<=day and g["trained_through"]<day]
            g=eligible[-1] if eligible else None
            if g:
                w=np.array(g["global_weights"]);local={int(v):np.array(x) for v,x in g["local_weights"].items()}
            pp=program(text(bp));actual=results(text(kp))
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
            if not entries:continue
            fc=state.predict(entries,d,details=True);newQ=fc[2]
            wk=d-timedelta(days=d.weekday())
            if wk!=week:
                weekly={v:select(loss,wk,v,28,EXPERTS,25) or "balanced" for v in range(1,25)};week=wk
            plans={}
            for v in range(1,25):
                rr=[x[1] for x in loss[v] if d-timedelta(days=7)<=x[0]<d]
                z=np.mean(rr,axis=0) if rr else np.zeros(4)
                plans[v]=(soft(-5*z),select(newloss,d,v,28,tuple(range(4)),25),EXPERTS.index(weekly[v]))
            pending=[];hp=[]
            for ix,(v,r,b) in enumerate(entries):
                coverage["complete_entries"]+=1
                if g is None:coverage["warmup"]+=1;continue
                X=features(b,v,hist)[0]
                pw,ni,wi=plans[v];ni=2 if ni is None else ni
                pred,qs=forecasts(X,w,local[v],newQ[ix],pw,ni,wi)
                # Freeze predictions before reading the outcome.
                lanes,pay,_=actual.get((v,r),({}, {}, ""))
                row=dict(date=day,venue=v,race=r,policy=POLICY,odds_used=False,training_through=g["trained_through"],
                         weekly_expert=weekly[v],new_expert=int(ni),predictions=pred,settlement="unavailable")
                coverage["predicted"]+=1
                if validate(pp[v,r],lanes,pay)=="分析対象":
                    win,p3=next(iter(pay["３連複"].items()));order,pt=next(iter(pay["３連単"].items()))
                    k3="-".join(map(str,win));kt="-".join(map(str,order));y=KEYS.index(k3)
                    row.update(settlement="settled",result_3f=k3,result_3t=kt,payout_3f=p3,payout_3t=pt)
                    coverage["settled"]+=1
                    for mode,p in pred.items():
                        for market,key,paid in (("3f","trio",p3),("3t","trifecta",pt)):
                            hit=int(p[key]==row["result_"+market]);add(mode,market,d,v,hit,paid*hit)
                    pending.append((v,-np.log(np.maximum((qs@GROUP)[:,y],1e-15)),-np.log(np.maximum(newQ[ix,:,y],1e-15))))
                out.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
            # Same-day settlement never updates any same-day prediction.
            for v,x,y in pending:loss[v].append((d,x));newloss[v].append((d,y))
            for v in range(1,25):
                for bank in (loss,newloss):
                    while bank[v] and bank[v][0][0]<d-timedelta(days=28):bank[v].popleft()
            for (v,r),(lanes,pay,_) in sorted(actual.items()):
                if validate(pp.get((v,r),{}),lanes,pay)!="分析対象":continue
                for lane,(rid,finish,course,st) in sorted(lanes.items()):hist[v,rid].append((lane,finish,course,st))
            state.learn(d,entries,fc,actual,quotes={})
    report=dict(policy=POLICY,odds_used=False,research_only=True,first=str(start),last=str(a.end),coverage=dict(coverage),missing_days=missing,
                weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                results={"|".join(k):metric(z) for k,z in metrics.items()},
                definitions={"previous":"7-day predictive log-loss weighted global/local blend","current":"rolling global base","new":"existing A/B/C/D research distribution chosen by prior 28-day predictive log loss; rank order from global model","quant_fixed":"equal global/local blend","quant_weekly":"weekly venue-specific selection by prior 28-day predictive log loss, balanced warmup fallback"},
                limits=["New odds-free family variants, not exact original five models.","No contemporaneous or final odds in predictions. Historical official payouts used only in virtual settlement for these outputs; legacy Research internally tracks unused payout-based experts.","3t chosen within predicted trio using native rank probabilities, not market order.","Rolling coefficient source starts Jan 29; no invented earlier predictions.","Historical evaluation is not independent prospective validation. No live purchase signals."])
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["coverage"]))
def selftest():
    X=np.zeros((6,18));w=np.zeros((3,18));p=np.full((4,20),.05)
    f,q=forecasts(X,w,w,p,np.full(4,.25),2,2)
    assert set(f)==set(MODES) and np.allclose(q.sum(1),1)
    assert all(set(x["trio"].split("-"))==set(x["trifecta"].split("-")) for x in f.values())
    h=defaultdict(deque);d=date(2026,2,1)
    h[1].append((d,np.array([0,10,10,10])))
    assert select(h,d,1,28,EXPERTS,1) is None
    print("PASS: normalized, consistent trio/order, same-day exclusion")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","weights","ledger","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=date.fromisoformat,required=True);selftest();run(p.parse_args())
