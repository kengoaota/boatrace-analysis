"""Historical opponent, course migration and meeting progression probability audit."""
import sys,json,sqlite3
from pathlib import Path
from collections import defaultdict,deque
from datetime import date
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD
dbpath,expath,frozenpath,priorpath=sys.argv[1:]
z=np.load(frozenpath,allow_pickle=False);c=np.load(priorpath,allow_pickle=False)
assert np.array_equal(z['keys'],c['keys'])
keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
n=len(keys);assert n==len(set(keys))==24078
days=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys])
train=days<'2026-09-01';dev=(days>='2026-09-01')&(days<'2026-10-01');test=days>='2026-10-01'
assert (train.sum(),dev.sum(),test.sum())==(9730,4553,9795)
y=ORD[z['truth3t'],0];truth=z['truth3t'];a=ORD[:,0];ii=np.arange(n)
q=c['q3t'].astype(float);q/=q.sum(axis=1,keepdims=True)
prior=np.stack([q[:,a==l].sum(axis=1) for l in range(6)],axis=1)
entries=defaultdict(dict);finishes=defaultdict(dict);ex=defaultdict(dict)
bad=set();badf=set();bade=set()
def insert(rows,bad,k,l,val):
    if l in rows[k] and rows[k][l]!=val:bad.add(k)
    rows[k][l]=val
def num(x):
    try:
        f=float(x)
        return f if np.isfinite(f) else None
    except (TypeError,ValueError):return None
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg,nat,loc,m,b in db.execute("SELECT DISTINCT day,venue,race,lane,registration,national,local,motor_rate,boat_rate FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        insert(entries,bad,(d,v,r),l,(reg,num(nat),num(loc),num(m),num(b)))
    for d,v,r,l,reg,f,course,st in db.execute("SELECT DISTINCT day,venue,race,lane,registration,finish,course,start FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        try:f=int(f);course=int(course)
        except (TypeError,ValueError):continue
        if f not in range(1,7) or course not in range(1,7):continue
        st=num(st)
        if st is not None and not 0<=st<=.5:st=None
        insert(finishes,badf,(d,v,r),l,(reg,f,course,st))
with sqlite3.connect('file:'+expath+'?mode=ro',uri=True) as db:
    for d,v,r,l,reg,t in db.execute("SELECT day,venue,race,lane,registration,exhibition_time FROM exhibition"):
        t=num(t)
        if t is not None and 5<t<9:insert(ex,bade,(d,v,r),l,(reg,t))
lanes=set(range(1,7))
def valid(k):
    row=entries.get(k,{})
    return k not in bad and set(row)==lanes and all(x[0] for x in row.values()) and len({x[0] for x in row.values()})==6
def verified(k):
    f=finishes[k]
    return valid(k) and k not in badf and set(f)==lanes and {x[1] for x in f.values()}==lanes and all(f[l][0]==entries[k][l][0] for l in lanes)
def exhibition(k):
    row=ex.get(k,{})
    return valid(k) and k not in bade and set(row)==lanes and all(row[l][0]==entries[k][l][0] for l in lanes)
byday=defaultdict(list);request=defaultdict(list)
for k in finishes:
    if verified(k):byday[k[0]].append(k)
for i,k in enumerate(keys):request[k[0]].append(i)
H=defaultdict(deque);L=defaultdict(deque)
PAIR=defaultdict(deque);MEET=defaultdict(deque)
Vcourse=np.zeros((n,6,12));Vpair=np.zeros((n,6,14));Vmeet=np.zeros((n,6,14));coverage=np.zeros(3,int)
G=defaultdict(deque);GV=defaultdict(deque);GN=defaultdict(deque)
guard_count=0;guard_st_count=0
# features are candidate-specific; historic actual starts are never current inputs.
S=np.zeros((n,6,12));E=np.zeros((n,6,8));M=np.zeros((n,6,8));R=np.zeros((n,6,8));D=np.zeros((n,6,49));G0=np.zeros((n,6,8))
identity=np.zeros(n,bool);exok=np.zeros(n,bool)
WINDOWS=(14,30,60,90)
W={w:np.zeros((n,6,12),np.float32) for w in WINDOWS}
def trim(h,t,span=90):
    while h and h[0][0]<t-span:h.popleft()
    return list(h)
def avg(h,f,prior=12):return sum(f(x) for x in h)/(len(h)+prior)
for day in sorted(set(byday)|set(request)):
    t=date.fromisoformat(day).toordinal()
    for i in request[day]:
        k=keys[i]
        if not valid(k):continue
        identity[i]=True
        row=entries[k];hlist=[]
        for l in range(1,7):
            reg,nat,loc,m,b=row[l];h=trim(H[reg],t);hlist.append(h);hl=[x for x in h if x[1]==l]
            for window in WINDOWS:
                w=[x for x in h if x[0]>=t-window];wl=[x for x in w if x[1]==l];ws=[x for x in w if x[4] is not None];wls=[x for x in wl if x[4] is not None]
                W[window][i,l-1]=[np.log1p(len(w)),np.log1p(len(wl)),avg(w,lambda x:float(x[2]==1)),avg(w,lambda x:float(x[2]<=3)),avg(w,lambda x:(3.5-x[2])/3),avg(wl,lambda x:float(x[2]==1)),avg(wl,lambda x:float(x[2]<=3)),avg(wl,lambda x:(3.5-x[2])/3),avg(ws,lambda x:(.17-x[4])*10),avg(wls,lambda x:(.17-x[4])*10),avg(ws,lambda x:abs(x[4]-.17)*10),np.log1p(len(ws))]
            # Frame-to-course transitions from past actual entries only.
            shift=[x[1]-x[3] for x in hl]
            allshift=[x[1]-x[3] for x in h]
            hist30=[x for x in hl if x[0]>=t-30]
            Vcourse[i,l-1]=[
                sum(shift)/(len(shift)+12),
                sum(x>0 for x in shift)/(len(shift)+12),
                sum(x<0 for x in shift)/(len(shift)+12),
                sum(x!=0 for x in shift)/(len(shift)+12),
                sum(allshift)/(len(allshift)+12),
                np.log1p(len(hl))/5,
                np.log1p(len(h))/5,
                sum(x[1]!=x[3] for x in hist30)/(len(hist30)+8),
                avg([x for x in h if x[3]==l],lambda x:(3.5-x[2])/3),
                avg([x for x in hl if x[3]!=l],lambda x:(3.5-x[2])/3),
                avg([x for x in hl if x[3]==l],lambda x:(3.5-x[2])/3),
                avg([x for x in hl if x[3]!=l and x[4] is not None],lambda x:(.17-x[4])*10)]
            coverage[0]+=bool(hl)
            # Pair records ordered by rider, comparing previous finishes, not this race.
            pv=[];pc=[];pl=[];pst=[]
            for j in range(1,7):
                if j==l:continue
                other=row[j][0]
                ph=trim(PAIR[reg,other],t,180)
                pv.append(avg(ph,lambda x:x[1],6));pc.append(np.log1p(len(ph))/4)
                same=[x for x in ph if x[2]==l and x[3]==j]
                pl.append(avg(same,lambda x:x[1],4))
                pst.append(avg([x for x in ph if x[4] is not None],lambda x:x[4],6))
            Vpair[i,l-1]=[np.mean(pv),min(pv),max(pv),np.mean(pc),max(pc),np.mean(pl),np.mean(pst)]+pv+[pv[0] if l!=1 else 0,float(sum(x>0 for x in pc))/5]
            coverage[1]+=bool(max(pc)>0)
            # A meeting is approximated by a rider's contiguous venue appearances.
            # No current-day results, actual meeting IDs, or motor IDs available.
            mh=trim(MEET[reg,k[1]],t,14)
            md=sorted(set(x[0] for x in mh),reverse=True)
            consecutive=[]
            for day0 in md:
                if day0==t-len(consecutive)-1:consecutive.append(day0)
                else:break
            ms=[x for x in mh if x[0] in consecutive]
            recent=[x for x in ms if x[0]==t-1]
            earlier=[x for x in ms if x[0]<t-1]
            mstart=[x for x in ms if x[3] is not None]
            exhist=[x for x in ms if x[4] is not None]
            last=[x for x in recent if x[4] is not None]
            old=[x for x in earlier if x[4] is not None]
            Vmeet[i,l-1]=[len(consecutive)/7,np.log1p(len(ms))/3,
                avg(ms,lambda x:(3.5-x[2])/3,4),avg(ms,lambda x:float(x[2]<=3),4),
                avg(recent,lambda x:(3.5-x[2])/3,4),avg(earlier,lambda x:(3.5-x[2])/3,4),
                avg(recent,lambda x:(3.5-x[2])/3,4)-avg(earlier,lambda x:(3.5-x[2])/3,4),
                avg(mstart,lambda x:(.17-x[3])*10,4),avg(exhist,lambda x:x[4],4),
                avg(last,lambda x:x[4],4)-avg(old,lambda x:x[4],4),
                np.log1p(len(exhist))/3,avg(ms,lambda x:float(x[2]==1),4),
                float(bool(recent)),float(bool(earlier))]
            coverage[2]+=bool(ms)
            hs=[x for x in h if x[4] is not None];hls=[x for x in hl if x[4] is not None]
            short=[x for x in hs if x[0]>=t-14]
            local=trim(L[reg,k[1]],t)
            S[i,l-1,:6]=[avg(hs,lambda x:(.17-x[4])*10),avg(hls,lambda x:(.17-x[4])*10),avg(short,lambda x:(.17-x[4])*10),avg(hs,lambda x:abs(.17-x[4])*10),np.log1p(len(hs))/5,np.log1p(len(hls))/5]
            R[i,l-1,:5]=[avg(hl,lambda x:float(x[2]==1)-(0.55 if l==1 else .12)),avg(local,lambda x:(3.5-x[2])/3),avg(h,lambda x:(3.5-x[2])/3),avg(hl,lambda x:(3.5-x[2])/3),np.log1p(len(hl))/5]
            M[i,l-1,:4]=[(nat-5)/2 if nat is not None else 0,(loc-5)/2 if loc is not None else 0,(m-35)/20 if m is not None else 0,(b-35)/20 if b is not None else 0]
        # Prior actual-course histories, queried by CURRENT scheduled lane only.
        # A guard proxy is the frequency that a boat in an outer actual course won
        # when this rider occupied a given course; it is not causal defense ability.
        for l in range(1,7):
            reg=row[l][0]
            hist=trim(G[reg,l],t);loc_hist=trim(GV[k[1],l],t);nat_hist=trim(GN[l],t)
            # course-specific national and venue reference, shrunk to national.
            natp=(sum(x[1] for x in nat_hist)+10*(6-l)/6)/(len(nat_hist)+10)
            locp=(sum(x[1] for x in loc_hist)+40*natp)/(len(loc_hist)+40)
            gap=(sum(x[1] for x in hist)+16*locp)/(len(hist)+16)-locp
            lane1p=(sum(x[2] for x in loc_hist)+20*.55)/(len(loc_hist)+20)
            lane1gap=(sum(x[2] for x in hist)+16*lane1p)/(len(hist)+16)-lane1p
            known=[x for x in hist if x[3] is not None]
            ahead=[x for x in known if x[3]>=0];behind=[x for x in known if x[3]<0]
            ap=(sum(x[1] for x in ahead)+12*locp)/(len(ahead)+12)-locp
            bp=(sum(x[1] for x in behind)+12*locp)/(len(behind)+12)-locp
            G0[i,l-1]=[gap,lane1gap,avg(known,lambda x:x[3]*10),ap,bp,np.log1p(len(hist))/5,np.log1p(len(known))/5,locp]
            guard_count+=bool(hist);guard_st_count+=bool(known)
        # history of lane-1 rider losing when starting from lane 1; all before date.
        inner=[x for x in hlist[0] if x[1]==1]
        loss=[x for x in inner if x[2]!=1 and x[4] is not None]
        win=[x for x in inner if x[2]==1 and x[4] is not None]
        r0=avg(inner,lambda x:float(x[2]!=1)-.45)
        lossst=avg(loss,lambda x:(x[4]-.17)*10);winst=avg(win,lambda x:(x[4]-.17)*10)
        for l in range(6):
            s=S[i,l,0];s0=S[i,0,0]
            S[i,l,6:]=[s-s0,s-S[i,l-1,0] if l else 0,s-S[i,l+1,0] if l<5 else 0,s-S[i,:,0].mean(),(s-s0)*R[i,0,0],(s-s0)*float(l>0)]
            R[i,l,5:]=[r0*float(l==0),lossst*float(l==0),winst*float(l==0)]
        M[i,:,4:]=M[i,:,:4]-M[i,0,:4]
        if exhibition(k):
            exok[i]=True
            et=np.array([ex[k][l][1] for l in range(1,7)])
            speed=(et.mean()-et)/.1
            for l in range(6):
                E[i,l]=[speed[l],speed[l]-speed[0],speed[l]-speed[l-1] if l else 0,speed[l]-speed[l+1] if l<5 else 0,(et>et[l]).sum()/5,speed[l]*S[i,l,0],speed[l]*M[i,l,2],1]
        # Candidate-relative context: nearest inside/outside boat, all inner boats,
        # and the historical course-2/3 proxies with present relative start strength.
        for l in range(6):
            g=G0[i];s=S[i,:,0];e=E[i,:,0]
            inside=g[:l].mean(axis=0) if l else np.zeros(8)
            outside=g[l+1:].mean(axis=0) if l<5 else np.zeros(8)
            prev=g[l-1] if l else np.zeros(8)
            nxt=g[l+1] if l<5 else np.zeros(8)
            pressure=np.array([(s[l]-s[j])*g[j,0] for j in range(6) if j!=l])
            gate2=g[1];gate3=g[2]
            # Course 2/3 proxy interacts with candidate being inside/outside and
            # the difference in its known prior ST and historical exhibition speed.
            x=[g[l,0],g[l,1],g[l,2],g[l,3],g[l,4],g[l,5],g[l,6],g[l,7]]
            x+=list(inside)+list(outside)+list(prev)+list(nxt)
            x += [float(l>1)*gate2[0],float(l>2)*gate3[0],
                  (s[l]-s[1])*gate2[0],(s[l]-s[2])*gate3[0],
                  (e[l]-e[1])*gate2[0],(e[l]-e[2])*gate3[0],
                  pressure.mean(),float(l>1)*gate2[3],float(l>2)*gate3[3]]
            D[i,l]=x
    # only update histories once all current-date feature rows are complete.
    for k in byday[day]:
        row=finishes[k]
        # Unique actual course mapping is required for historical proxy labels.
        actual={x[2]:x for x in row.values()}
        if set(actual)==lanes and len(actual)==6:
            wc=next(x[2] for x in row.values() if x[1]==1)
            for course,x in actual.items():
                reg,f,_,st=x
                outer=actual.get(course+1)
                gap=outer[3]-st if outer is not None and outer[3] is not None and st is not None else None
                # Observed results are never used before all requests of their date.
                event=(t,float(wc>course),float(wc==1),gap)
                G[reg,course].append(event);GV[k[1],course].append(event);GN[course].append(event)
        et=None
        if exhibition(k):
            et=np.array([ex[k][l][1] for l in range(1,7)])
        for l,(reg,f,course,st) in row.items():
            for j,(other,fo,co,so) in row.items():
                if l==j:continue
                gap=(so-st)*10 if so is not None and st is not None else None
                PAIR[reg,other].append((t,float(f<fo)-.5,l,j,gap))
            es=(float(et.mean()-et[l-1])/.1) if et is not None else None
            MEET[reg,k[1]].append((t,l,f,st,es))
            h=(t,l,f,course,st)
            H[reg].append(h);L[reg,k[1]].append(h)
assert identity.sum()>.95*n and exok.sum()>.90*n
def soft(x):return np.exp(x-logsumexp(x,axis=1,keepdims=True))


aa,bb,cc=ORD.T
# Use frozen T3 probabilities as the reference. Evaluate distinct added feature families.
def augment(X):
    return np.concatenate([X,X-X.mean(axis=1,keepdims=True),X-X[:,:1]],axis=2)
families={'course_migration':augment(Vcourse),'opponent_history':augment(Vpair),'meeting_proxy':augment(Vmeet)}
families['combined']=np.concatenate(list(families.values()),axis=2)
# Train conditional multinomial first-stage offsets; other finishing probabilities unchanged.
def fit(F,pen):
    X=F-F.mean(axis=1,keepdims=True)
    scale=np.maximum(np.sqrt(np.mean(X[train]**2,axis=(0,1))),.05)
    X=np.clip(X/scale,-8,8)
    j=ii[train];xx=X[j];lp=np.log(prior[j].clip(1e-15));rr=np.arange(len(j))
    def objective(w):
        logits=lp+xx@w;norm=logsumexp(logits,axis=1)
        prob=np.exp(logits-norm[:,None]);prob[rr,y[j]]-=1
        return float(np.mean(norm-logits[rr,y[j]])+pen*np.dot(w,w)),np.einsum('nl,nld->d',prob,xx,optimize=True)/len(j)+2*pen*w
    res=minimize(objective,np.zeros(X.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':220,'ftol':1e-9})
    assert res.success,res.message
    p=soft(np.log(prior.clip(1e-15))+X@res.x)
    ans=q*p[:,aa]/prior[:,aa]
    assert np.isfinite(ans).all() and np.allclose(ans.sum(axis=1),1)
    return ans
def stats(p,mask):
    j=ii[mask];a=p[j];true=a[np.arange(len(j)),truth[j]];pick=a.argmax(axis=1);first=np.stack([a[:,aa==l].sum(axis=1) for l in range(6)],axis=1)
    pred=ORD[pick];actual=ORD[truth[j]]
    win=pred[:,0]==actual[:,0];pair=(pred[:,:2]==actual[:,:2]).all(axis=1);hit=pick==truth[j]
    swap=win&(pred[:,1]==actual[:,2])&(pred[:,2]==actual[:,1])
    return dict(n=len(j),order_logloss=float(-np.log(true.clip(1e-15)).mean()),first_logloss=float(-np.log(first[np.arange(len(j)),y[j]].clip(1e-15)).mean()),first_accuracy_pct=100*float((first.argmax(axis=1)==y[j]).mean()),order_accuracy_pct=100*float(hit.mean()),lane1_joint_pct=100*float((pred[:,0]==0).mean()),hits=int(hit.sum()),errors={'winner_wrong':int((~win).sum()),'winner_correct_second_wrong':int((win&~pair).sum()),'first_two_correct_third_wrong':int((pair&~hit).sum()),'second_third_swap_subset':int(swap.sum())})
models={'T3_frozen':q}
for name,F in families.items():
    for pen in (.01,.05):models[f'{name}_{pen}']=fit(F,pen)
scores={k:{'selection':stats(p,dev),'evaluation':stats(p,test)} for k,p in models.items()}
chosen=min(models,key=lambda k:scores[k]['selection']['order_logloss']);best=models[chosen]
j=ii[test];delta=np.log(q[j,truth[j]].clip(1e-15))-np.log(best[j,truth[j]].clip(1e-15))
dates=sorted(set(days[j]));blocks=np.array([[delta[days[j]==d].sum(),(days[j]==d).sum()] for d in dates]);rng=np.random.default_rng(20261208);boot=blocks[rng.integers(0,len(dates),(2000,len(dates)))].sum(axis=1)
out=dict(n=n,coverage={'course_history_boats':int(coverage[0]),'opponent_history_boats':int(coverage[1]),'meeting_proxy_boats':int(coverage[2]),'total_boats':n*6},selected=chosen,models=scores,strata={label:{k:stats(p,test&mask) for k,p in [('T3_frozen',q),('selected',best)]} for label,mask in [('lane1',y==0),('lanes2_3',(y>=1)&(y<=2)),('lanes4_6',y>=3)]},paired_selected_vs_t3_logloss_delta_ci95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),limitations=['course transitions from past outcomes, never current actual course','opponent histories up to 180 days, sparse and observational','meeting day approximated from consecutive prior-day rider venue appearances, not verified event IDs or final-day labels','meeting exhibition relative speed is not direct motor performance; no actual motor ID','historical exhibition timestamp unverified','same historical cohort, not new prospective data','no odds/payouts or production changes'])
Path('opponent-meeting-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('opponent-meeting-probabilities.npz',keys=z['keys'],q3t=best.astype(np.float32))
print(json.dumps(out,ensure_ascii=False))
