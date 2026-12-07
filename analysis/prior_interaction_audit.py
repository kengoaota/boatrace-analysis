"""Prior-day rider interaction and schedule feature audit, odds-free."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict,deque,Counter
from datetime import date
from scipy.optimize import minimize
from scipy.special import logsumexp
import numpy as np
from annual_order_audit import ORD,TRIOS,GROUP
dbpath,probpath,reportpath=sys.argv[1:]
z=np.load(probpath,allow_pickle=False);report=json.loads(Path(reportpath).read_text())
keys=[(d,int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
d=np.array([k[0] for k in keys]);v=np.array([k[1] for k in keys]);n=len(d);idx=np.arange(n)
cal=d<'2026-09-01';dev=(d>='2026-09-01')&(d<'2026-10-01');hold=d>='2026-10-01'
assert (cal.sum(),dev.sum(),hold.sum())==(9730,4553,9795)
truth={'3t':z['truth3t'],'3f':z['truth3f']}
markets={'3t':('3連単','３連単'),'3f':('3連複','３連複')}
settled={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for m,aliases in markets.items():
        a=defaultdict(set)
        for day,venue,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[day,venue,r].add((nums if m=='3t' else tuple(sorted(nums)),int(yen)))
        orders=ORD if m=='3t' else np.array(TRIOS)
        assert all(len(a[k])==1 and next(iter(a[k]))[0]==tuple(orders[truth[m][i]]) for i,k in enumerate(keys))
        settled[m]=np.array([next(iter(a[k]))[1] for k in keys])
    odds={}
    for (tab,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name) LIKE '%odds%'"):
        safe='"'+tab.replace('"','""')+'"';odds[tab]=db.execute('SELECT COUNT(*) FROM '+safe).fetchone()[0]

# Entry identity must agree across stored versions. No same-day results in features.
ids=defaultdict(dict);bad=set();fin=defaultdict(dict);badfin=set()
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for day,vv,r,l,reg,motor,boat in db.execute("SELECT DISTINCT day,venue,race,lane,registration,motor_rate,boat_rate FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        k=(day,vv,r);a=(reg,motor,boat)
        if l in ids[k] and ids[k][l]!=a:bad.add(k)
        ids[k][l]=a
    for day,vv,r,l,reg,f,course,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,course,start FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        try:
            f=int(f);reg=int(reg);course=int(course) if course is not None else None
            if f not in range(1,7) or reg<=0:continue
            st=float(st) if st is not None and 0<=float(st)<=.5 else None
        except (ValueError,TypeError):continue
        k=(day,vv,r);a=(reg,f,course,st)
        if l in fin[k] and fin[k][l]!=a:badfin.add(k)
        fin[k][l]=a
def valid_entries(k):
    row=ids.get(k,{})
    return k not in bad and set(row)==set(range(1,7)) and all(a[0] for a in row.values()) and len({a[0] for a in row.values()})==6
byday=defaultdict(list);request=defaultdict(list)
for k,row in fin.items():
    if k in badfin or set(row)!=set(range(1,7)) or len({a[1] for a in row.values()})!=6 or not valid_entries(k):continue
    if any(row[l][0]!=ids[k][l][0] for l in row):continue
    byday[k[0]].append(k)
for i,k in enumerate(keys):request[k[0]].append(i)
H=defaultdict(deque);HV=defaultdict(deque);PAIR=defaultdict(deque)
counts=Counter()
# pair features: directed head-to-head, venue/lane-order conditioned, start-time differences,
# counts; lane history: prior-day workload proxy, prior venue run, course tendency and ST.
P=np.zeros((n,6,6,5),np.float32)
S=np.zeros((n,6,11),np.float32)
C=np.zeros((n,6,8),np.float32)
M=np.zeros((n,6,4),np.float32)
identity=np.zeros(n,bool)
def trim(q,t,span=90):
    while q and q[0][0]<t-span:q.popleft()
    return q
def avg(a,fn,prior=12):
    return sum(fn(x) for x in a)/(len(a)+prior)
for day in sorted(set(byday)|set(request)):
    t=date.fromisoformat(day).toordinal()
    for i in request[day]:
        k=keys[i];vv=k[1]
        if not valid_entries(k):continue
        identity[i]=True
        row=ids[k];regs=[row[l][0] for l in range(1,7)]
        for a,reg in enumerate(regs):
            h=list(trim(H[reg],t));hv=list(trim(HV[reg,vv],t))
            h7=[x for x in h if x[0]>=t-7];h3=[x for x in h if x[0]>=t-3]
            # Prior venue appearances on consecutive dates, not verified meeting/day number.
            dates={x[0] for x in hv};streak=0
            while t-streak-1 in dates:streak+=1
            hmeet=[x for x in hv if x[0]>=t-streak] if streak else []
            lastgap=min(30,t-h[-1][0]) if h else 30
            S[i,a]=[np.log1p(len(h7)),np.log1p(len(h3)),lastgap/30,min(streak,7)/7,
                    np.log1p(len(hmeet)),avg(hmeet,lambda x:3.5-x[1]),avg(hmeet,lambda x:(x[1]<=3)-.5),
                    avg(h7,lambda x:3.5-x[1]),avg(h3,lambda x:3.5-x[1]),float(bool(h)),float(bool(hmeet))]
            valid=[x for x in h if x[3] is not None];hc=[x for x in h if x[2]==a+1];stc=[x for x in hc if x[3] is not None]
            cv=[x for x in h if x[4] is not None]
            C[i,a,:6]=[avg(valid,lambda x:(.17-x[3])*10),avg(valid,lambda x:abs(x[3]-.17)*10),avg(stc,lambda x:(.17-x[3])*10),avg(hc,lambda x:(x[1]==1)-1/6),avg(cv,lambda x:(x[2]-x[4])/3),np.log1p(len(stc))/5]
            # Current racecard equipment rates + prior venue appearance rates; no motor ID.
            mr,br=row[a+1][1:];m0=float(mr or 0);b0=float(br or 0)
            prevm=[x for x in hmeet if x[5] is not None and x[6] is not None]
            M[i,a]=[(m0-35)/20 if m0 else 0,(b0-35)/20 if b0 else 0,avg(prevm,lambda x:(m0-x[5])/20) if m0 else 0,avg(prevm,lambda x:(b0-x[6])/20) if b0 else 0]
            if h:counts['prior_rider_boats']+=1
            if hmeet:counts['prior_venue_streak_boats']+=1
            if stc:counts['prior_lane_st_boats']+=1
            for b,opp in enumerate(regs):
                if a==b:continue
                pq=trim(PAIR[tuple(sorted((reg,opp)))],t)
                sign=1 if reg<opp else -1
                x=list(pq);lv=[u for u in x if u[3]==vv];lo=[u for u in x if u[2]*sign==(1 if a<b else -1)]
                st=[u for u in x if u[4] is not None]
                P[i,a,b]=[avg(x,lambda u:u[1]*sign),avg(lv,lambda u:u[1]*sign),avg(lo,lambda u:u[1]*sign),avg(st,lambda u:u[4]*sign*10),np.log1p(len(x))/5]
                if x:counts['prior_pair_boats']+=1
                if lv:counts['prior_pair_same_venue_boats']+=1
        # Adjacent ST pressure from prior-date start histories only.
        for a in range(6):
            C[i,a,6]=C[i,a,0]-C[i,a-1,0] if a>0 else 0
            C[i,a,7]=C[i,a,0]-C[i,a+1,0] if a<5 else 0
    # Only after all forecasts for this date: insert results.
    for k in byday[day]:
        row=fin[k]
        for l,(reg,f,c,st) in row.items():
            mr,br=ids[k][l][1:];x=(t,f,l,st,c,mr,br)
            H[reg].append(x);HV[reg,k[1]].append(x)
        for l in range(1,7):
            for j in range(l+1,7):
                a,b=row[l],row[j]
                if a[0]>b[0]:a,b=b,a;sign=-1
                else:sign=1
                diff=(b[3]-a[3]) if a[3] is not None and b[3] is not None else None
                PAIR[a[0],b[0]].append((t,1 if a[1]<b[1] else -1,sign,k[1],diff))
assert identity.sum()>n*.95
# Missing identities get zero corrections; keep the same cohort for fair comparison.
def feats(m,family):
    o=ORD if m=='3t' else np.asarray(TRIOS)
    a,b,c=o.T
    blocks=[]
    if 'pair' in family:
        p=np.stack([P[:,a,b,:],P[:,a,c,:],P[:,b,c,:]],axis=2)
        if m=='3t':blocks.append(p.reshape(n,len(o),-1))
        else:blocks.append(np.abs(p[:,:,:,:4]).mean(axis=2));blocks.append(p[:,:,:,4].mean(axis=2)[:,:,None])
    for name,X in [('schedule',S),('start',C),('equipment',M)]:
        if name not in family:continue
        q=X[:,o,:]
        if m=='3t':blocks.append(q.reshape(n,len(o),-1))
        else:blocks.append(q.mean(axis=2));blocks.append(q.max(axis=2)-q.min(axis=2))
    return np.concatenate(blocks,axis=2).astype(np.float32)
def softmax(q):
    return np.exp(q-logsumexp(q,axis=1,keepdims=True))
def residual(Q,F,t,pen):
    # Conditional residual logit: frozen baseline q, correct using only prior-day features.
    F=F-F.mean(axis=1,keepdims=True)
    scale=np.maximum(np.sqrt(np.mean(F[cal]**2,axis=(0,1))),.05)
    F=np.clip(F/scale,-8,8)
    X=F[cal];L=np.log(Q.clip(1e-15));L0=L[cal];y=t[cal];ix=np.arange(len(y))
    def loss(w):
        z=L0+X@w;norm=logsumexp(z,axis=1);p=np.exp(z-norm[:,None]);p[ix,y]-=1
        return float(np.mean(norm-z[ix,y])+pen*np.dot(w,w)),np.einsum('nc,ncd->d',p,X,optimize=True)/len(y)+2*pen*w
    res=minimize(loss,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-9})
    if not res.success:raise RuntimeError(str(res.message))
    return softmax(L+F@res.x),dict(weights=res.x.tolist(),scale=scale.tolist())
def stats(q,t,pay,mask):
    ix=np.flatnonzero(mask);p=q[ix];y=t[ix];h=p.argmax(axis=1)==y;paid=int(pay[ix][h].sum())
    return dict(n=len(ix),hits=int(h.sum()),hit_pct=round(100*float(h.mean()),3),roi=round(paid/len(ix),3),stake=100*len(ix),paid=paid,profit=paid-100*len(ix),logloss=round(float(-np.log(p[np.arange(len(ix)),y].clip(1e-15)).mean()),6))
periods={'selection_sep':dev,'evaluation_oct_dec':hold,'all_jul_dec':np.ones(n,bool)}
result={};params={};saved={}
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
for m,prefix in [('3t','t_'),('3f','f_')]:
    t=truth[m];pay=settled[m]
    Q=z[prefix+'A_current14'].astype(float);temp=report['calibration'][m]['A_current14']['temperature']
    Q=softmax(np.log(Q.clip(1e-15))/temp)
    candidates={'A_current14':Q};par={}
    for tag,family in [('pair',('pair',)),('schedule',('schedule',)),('start',('start',)),('equipment',('equipment',)),('all',('pair','schedule','start','equipment'))]:
        F=feats(m,family)
        for pen in (.01,.05):
            name=f'{tag}_{pen}';q,w=residual(Q,F,t,pen)
            candidates[name]=q;par[name]=w
        del F
    metrics={k:{label:stats(q,t,pay,mask) for label,mask in periods.items()} for k,q in candidates.items()}
    best=min(candidates,key=lambda k:metrics[k]['selection_sep']['logloss'])
    q=candidates[best];saved[m]=q.astype(np.float32);params[m]=par
    delta=-np.log(q[idx,t].clip(1e-15))+np.log(Q[idx,t].clip(1e-15))
    money=pay*((q.argmax(axis=1)==t).astype(int)-(Q.argmax(axis=1)==t).astype(int))
    rows=np.array([[delta[d==day].sum(),money[d==day].sum(),(d==day).sum()] for day in days]);boot=rows[draw].sum(axis=1)
    result[m]=dict(selected=best,methods=metrics,monthly={month:{'selected':stats(q,t,pay,np.char.startswith(d,month)),'baseline':stats(Q,t,pay,np.char.startswith(d,month))} for month in ('2026-09','2026-10','2026-11','2026-12')},venue={str(j):{'selected':stats(q,t,pay,hold&(v==j)),'baseline':stats(Q,t,pay,hold&(v==j))} for j in range(1,25) if (hold&(v==j)).any()},paired_ci95={'logloss_delta':np.round(np.quantile(boot[:,0]/boot[:,2],[.025,.975]),6).tolist(),'roi_delta_pp':np.round(np.quantile(boot[:,1]/boot[:,2],[.025,.975]),3).tolist()})
a=result['3t']['methods'][result['3t']['selected']]['evaluation_oct_dec'];b=result['3f']['methods'][result['3f']['selected']]['evaluation_oct_dec']
out=dict(n=n,identity_matched=int(identity.sum()),coverage=dict(counts),history_races=sum(map(len,byday.values())),fit_n=int(cal.sum()),selection_n=int(dev.sum()),evaluation_n=int(hold.sum()),models=result,combined=dict(stake=a['stake']+b['stake'],paid=a['paid']+b['paid'],profit=a['profit']+b['profit'],roi=round((a['paid']+b['paid'])/(2*hold.sum()),3)),limitations=['no same-day result, odds or payout features; payout only for evaluation','prior rider-venue consecutive dates proxy, not confirmed meeting day; workload proxy not physical fatigue','equipment rate history not actual motor identity; no motor ID, race class or winning technique in normalized entries/finishes','same previously explored historical cohort; no prospective evidence','frozen baseline probability forecasts; residual fit July-Aug, select Sep, evaluate Oct-Dec6','no production changes'])
Path('prior-interaction-audit.json').write_text(json.dumps({**out,'parameters':params},ensure_ascii=False,indent=2))
np.savez_compressed('prior-interaction-probabilities.npz',keys=z['keys'],truth3t=truth['3t'],truth3f=truth['3f'],**saved)
print(json.dumps({**out,'models':{m:{k:v for k,v in a.items() if k!='venue'} for m,a in result.items()}},ensure_ascii=False))
