"""Chronological winning-technique probability classification, no betting decisions."""
import sys,json,sqlite3,re,unicodedata,tempfile,hashlib
from pathlib import Path
from collections import defaultdict,deque,Counter
from datetime import date
from scipy.optimize import minimize
from scipy.special import logsumexp
import numpy as np
from annual_order_audit import ORD,TRIOS,GROUP
dbpath,probpath,reportpath,conditionalpath=sys.argv[1:]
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



sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.archives import text as archive_text,results as archive_results
tech=['逃げ','差し','まくり','まくり差し','抜き','恵まれ']
alias={'捲り':'まくり','捲り差し':'まくり差し'}
techindex={x:i for i,x in enumerate(tech)}
counts=Counter();raw=defaultdict(set);entries=defaultdict(dict);bad=set();win=defaultdict(set)
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for day,vv,r,l,reg in db.execute("SELECT DISTINCT day,venue,race,lane,registration FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'"):
        key=(day,vv,r)
        if l in entries[key] and entries[key][l]!=reg:bad.add(key)
        entries[key][l]=reg
    for day,vv,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-01-01' AND '2026-12-06' AND market IN ('3連単','３連単') AND yen>0"):
        o=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
        if len(o)==len(set(o))==3:win[day,vv,r].add((o,int(yen)))
    # Read only original official K archive blobs retained in immutable database.
    files=db.execute("SELECT DISTINCT i.path,i.sha,o.payload FROM inputs i JOIN objects o ON o.sha=i.sha WHERE lower(i.path) LIKE 'k%.lzh' OR lower(i.path) LIKE '%/k%.lzh' ORDER BY i.path,i.sha")
    for path,sha,payload in files:
        m=re.search(r'(?:^|/)K(\d{6})\.lzh$',path,re.I)
        if not m:continue
        stamp=m.group(1);day=f'20{stamp[:2]}-{stamp[2:4]}-{stamp[4:]}'
        if not '2026-01-01'<=day<='2026-12-06':continue
        if hashlib.sha256(payload).hexdigest()!=sha:raise ValueError('archive hash mismatch')
        counts['archive_files']+=1
        with tempfile.NamedTemporaryFile() as f:
            f.write(payload);f.flush();races=archive_results(archive_text(f.name))
        for (vv,r),(lanes,pay,method) in races.items():
            key=day,vv,r;counts['raw_race_versions']+=1
            method=alias.get(method,method)
            if method not in techindex:counts['unknown_method_versions']+=1;continue
            if key in bad or set(entries[key])!=set(range(1,7)) or set(lanes)!=set(range(1,7)):continue
            if any(lanes[l][0]!=entries[key][l] for l in lanes):counts['registration_mismatch']+=1;continue
            if {x[1] for x in lanes.values()}!=set(range(1,7)):continue
            order=tuple(l-1 for l in sorted(lanes,key=lambda l:lanes[l][1])[:3])
            p=pay.get('３連単',{})
            if len(p)!=1 or len(win[key])!=1:continue
            combo,yen=next(iter(p.items()))
            if (tuple(t-1 for t in combo),yen)!=(order,next(iter(win[key]))[1]) or next(iter(win[key]))[0]!=order:continue
            b=tuple((lanes[l][0],lanes[l][1],lanes[l][2],lanes[l][3]) for l in range(1,7))
            raw[key].add((techindex[method],order,b))
verified={key:next(iter(a)) for key,a in raw.items() if len(a)==1}
counts['conflicting_races']=sum(len(a)>1 for a in raw.values());counts['verified_method_races']=len(verified)
assert len(verified)>30000,dict(counts)
assert all(verified[key][1]==tuple(ORD[truth['3t'][ix]]) for ix,key in enumerate(keys) if key in verified)
byday=defaultdict(list);req=defaultdict(list)
for key in verified:byday[key[0]].append(key)
for ix,key in enumerate(keys):req[key[0]].append(ix)
# Rider records: prior starts, wins by actual method, lane, venue, start time.
R=defaultdict(deque)
# Historical conditional counts, accumulated through previous day only.
# [venue (0=national), winner starting lane, technique, second lane, third lane]
C=np.zeros((25,6,6,6,6),np.int64)
# Each proposed order gets a predicted mix of techniques and historical pattern.
F=np.zeros((n,120,19),np.float32);matched=np.zeros(n,bool);actual_tech=np.full(n,-1,int)
i,j,k=ORD.T
for day in sorted(set(byday)|set(req)):
    t=date.fromisoformat(day).toordinal()
    jointcache={}
    for ix in req[day]:
        key=keys[ix];vv=key[1];row=entries.get(key,{})
        if key in verified:actual_tech[ix]=verified[key][0]
        if key in bad or set(row)!=set(range(1,7)) or any(not row[l] for l in row):continue
        matched[ix]=True
        # Venue method prior shrunk toward national lane-specific distribution.
        nat=C[0].sum(axis=(2,3));loc=C[vv].sum(axis=(2,3))
        nat=(nat+.5)/(nat.sum(axis=1,keepdims=True)+3)
        prior=(loc+40*nat)/(loc.sum(axis=1,keepdims=True)+40)
        mix=np.empty((6,6));inc=np.empty((6,6));st=np.zeros(6);vol=np.zeros(6);actualcourse=np.zeros(6)
        for l in range(6):
            h=R[row[l+1]]
            while h and h[0][0]<t-90:h.popleft()
            a=list(h);b=[x for x in a if x[1]==l];w=np.bincount([x[3] for x in a if x[3]>=0],minlength=6)
            wl=np.bincount([x[3] for x in b if x[3]>=0],minlength=6)
            g=(w+12*prior[l])/(w.sum()+12)
            mix[l]=(wl+12*g)/(wl.sum()+12)
            inc[l]=(wl+18*prior[l]/6)/(len(b)+18)
            stv=[x[4] for x in a if x[4] is not None and 0<=x[4]<=.5]
            st[l]=sum(.17-x for x in stv)/(len(stv)+12)*10
            vol[l]=sum(abs(x-.17) for x in stv)/(len(stv)+12)*10
            course=[x[5] for x in b if x[5] in range(1,7)]
            actualcourse[l]=sum((l+1-x)/5 for x in course)/(len(course)+12)
        # Technique-weighted historical joint runner-up pattern for candidate first lane.
        # No actual technique of the current race is used.
        patt=np.zeros(120);pattern2=np.zeros(120);pattern3=np.zeros(120)
        for a in range(6):
            if (vv,a) not in jointcache:
                mask=np.ones((6,6),bool);mask[a,:]=False;mask[:,a]=False;np.fill_diagonal(mask,False)
                N=C[0,a].astype(float);V=C[vv,a].astype(float)
                nn=N.sum(axis=(1,2));ll=V.sum(axis=(1,2))
                natjoint=(N+mask[None,:,:])/(nn[:,None,None]+20)
                localjoint=(V+30*natjoint)/(ll[:,None,None]+30)
                jointcache[vv,a]=localjoint
            localjoint=jointcache[vv,a];ii=np.flatnonzero(i==a)
            p0=np.einsum('m,mbc->bc',mix[a],localjoint)
            patt[ii]=np.log(np.maximum(p0[j[ii],k[ii]]*20,1e-10))
            pattern2[ii]=np.log(np.maximum(p0.sum(axis=1)[j[ii]]*5,1e-10))
            pattern3[ii]=np.log(np.maximum(p0.sum(axis=0)[k[ii]]*5,1e-10))
        inner=np.array([st[:l].mean() if l else 0 for l in range(6)])
        outer=np.array([st[l+1:].mean() if l<5 else 0 for l in range(6)])
        F[ix]=np.column_stack([mix[i],inc[i],patt,pattern2,pattern3,st[i]-inner[i],st[i]-outer[i],st[j]-st[i],st[k]-st[i]])
        # actualcourse and volatility retained as coverage diagnostics, not input in this version.
    # Update only after all races of the same calendar day have been predicted.
    for key in byday[day]:
        m,order,b=verified[key];a,jj,kk=order
        C[0,a,m,jj,kk]+=1;C[key[1],a,m,jj,kk]+=1
        for l,(reg,finish,course,st) in enumerate(b):
            R[reg].append((t,l,finish,m if finish==1 else -1,st,course))
counts['feature_identity_matched']=int(matched.sum())
counts['evaluation_method_labels']=int((actual_tech[hold]>=0).sum())
assert matched.sum()>=.99*n
cond=np.load(conditionalpath,allow_pickle=False)
assert np.array_equal(z['keys'],cond['keys']) and np.array_equal(truth['3t'],cond['truth3t'])
base=cond['q3t'].astype(float);base/=base.sum(axis=1,keepdims=True)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
# Six-class historical method vector includes a class absent in the verified sample.
# Restrict the statistical target to the five observed ordinary methods.
valid=(actual_tech>=0)&(actual_tech<5)
train=cal&valid;selection=dev&valid;evaluation=hold&valid
assert train.sum()>8000 and selection.sum()>3500 and evaluation.sum()==9193
assert set(actual_tech[train])==set(range(5))
names=tech[:5]
# All features derived from frozen race probabilities and strictly prior-date history.
# The true current winner is never an inference feature.
winner=ORD[truth['3t'],0]
first=np.stack([base[:,i==l].sum(axis=1) for l in range(6)],axis=1)
perlane=np.stack([F[:,i==l,:].mean(axis=1) for l in range(6)],axis=1)
mix=perlane[:,:,:5].astype(float);mix/=mix.sum(axis=2,keepdims=True)
prior=np.einsum('nl,nlm->nm',first,mix)
one=np.eye(6);venue=np.eye(24)[v-1]
# Independent component probabilities help represent the strength/pressure of each lane.
P=[]
for name in ['A_current14','B_skill_course','C_exhibition','D_equipment','F_recent_form','G_independent_positions']:
    q=z['t_'+name].astype(float)
    P.append(np.stack([q[:,i==l].sum(axis=1) for l in range(6)],axis=1))
P=np.stack(P,axis=2)
field=np.column_stack([first,P.reshape(n,-1),perlane.reshape(n,-1),venue,np.array([k[2] for k in keys])/12])
# Direct multiclass classifiers and winner-conditional classifier.
def standardize(X,mask):
    return np.clip((X-X[mask].mean(axis=0))/np.maximum(X[mask].std(axis=0),.02),-8,8)
def validate(p):
    assert p.shape==(n,5) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-6)
    return p
X=standardize(field,train)
models={'historical_mixture':validate(prior)}
# Reference: learned class frequency from training only.
freq=np.bincount(actual_tech[train],minlength=5)/train.sum()
models['frequency']=np.tile(freq,(n,1))
for c in (.03,.3,3):
    model=LogisticRegression(C=c,max_iter=350,random_state=20261208)
    model.fit(X[train],actual_tech[train]);models[f'direct_logit_{c}']=validate(model.predict_proba(X))
for leaves in (7,15):
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=leaves,learning_rate=.06,l2_regularization=8,min_samples_leaf=100,early_stopping=False,random_state=20261208)
    model.fit(X[train],actual_tech[train]);models[f'direct_tree_{leaves}']=validate(model.predict_proba(X))
# Fit conditional distribution P(method | proposed first-place lane), then integrate
# over all six possible winners using their frozen pre-race probabilities.
G=np.concatenate([np.broadcast_to(one,(n,6,6)),perlane,P,np.broadcast_to(first[:,None,:],(n,6,6)),np.broadcast_to(venue[:,None,:],(n,6,24)),np.broadcast_to(field[:,:6,None],(n,6,6))],axis=2)
trainrows=G[np.flatnonzero(train),winner[train]]
mu=trainrows.mean(axis=0);sd=np.maximum(trainrows.std(axis=0),.02)
G=np.clip((G-mu)/sd,-8,8)
for c in (.03,.3,3):
    model=LogisticRegression(C=c,max_iter=350,random_state=20261208)
    model.fit(G[np.flatnonzero(train),winner[train]],actual_tech[train])
    q=model.predict_proba(G.reshape(-1,G.shape[2])).reshape(n,6,5)
    models[f'conditional_logit_{c}']=validate(np.einsum('nl,nlm->nm',first,q))
def score(p,mask):
    y=actual_tech[mask];q=p[mask];nn=len(y)
    if not nn:return None
    pred=q.argmax(axis=1);escape=y==0;e=q[:,0]
    confusion=np.zeros((5,5),int);np.add.at(confusion,(y,pred),1)
    recalls=np.diag(confusion)/np.maximum(confusion.sum(axis=1),1)
    bins=[]
    for lo,hi in zip(np.arange(10)/10,np.arange(1,11)/10):
        a=(e>=lo)&((e<hi) if hi<1 else (e<=hi))
        if a.any():bins.append(dict(lo=round(float(lo),1),hi=round(float(hi),1),n=int(a.sum()),mean_pred_pct=round(100*float(e[a].mean()),3),actual_pct=round(100*float(escape[a].mean()),3)))
    return dict(n=nn,accuracy_pct=round(100*float((pred==y).mean()),3),balanced_accuracy_pct=round(100*float(recalls.mean()),3),logloss=round(float(-np.log(q[np.arange(nn),y].clip(1e-15)).mean()),6),brier=round(float((np.sum(q*q,axis=1)-2*q[np.arange(nn),y]+1).mean()),6),escape_auc=round(float(roc_auc_score(escape,e)),6) if len(set(escape))==2 else None,escape_brier=round(float(np.mean((e-escape)**2)),6),escape_logloss=round(float(-np.mean(np.where(escape,np.log(e.clip(1e-15,1)),np.log((1-e).clip(1e-15,1))))),6),escape_accuracy_pct=round(100*float(((e>=.5)==escape).mean()),3),escape_recall_pct=round(100*float((e[escape]>=.5).mean()),3) if escape.any() else None,non_escape_recall_pct=round(100*float((e[~escape]<.5).mean()),3) if (~escape).any() else None,confusion=confusion.tolist(),recall_pct={k:round(100*float(recalls[j]),3) for j,k in enumerate(names)},escape_calibration=bins)
results={k:{'selection_sep':score(q,selection),'evaluation_oct_dec':score(q,evaluation)} for k,q in models.items()}
selected=min(results,key=lambda k:results[k]['selection_sep']['logloss'])
q=models[selected];b=models['historical_mixture']
# Binary reference to first-lane winner probability is diagnostic only; starting
# lane and winning technique are not identical.
e=first[evaluation,0];y=actual_tech[evaluation]==0
binary_reference=dict(n=int(y.size),auc=round(float(roc_auc_score(y,e)),6),brier=round(float(np.mean((e-y)**2)),6),accuracy_pct=round(100*float(((e>=.5)==y).mean()),3))
days=sorted(set(d[evaluation]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
ii=np.flatnonzero(evaluation);y=actual_tech[ii]
delta=-np.log(q[ii,y].clip(1e-15))+np.log(b[ii,y].clip(1e-15))
rows=np.array([[delta[d[ii]==day].sum(),(d[ii]==day).sum()] for day in days]);boot=rows[draw].sum(axis=1)
ci=np.round(np.quantile(boot[:,0]/boot[:,1],[.025,.975]),6).tolist()
out=dict(n=n,coverage=dict(counts),fit_n=int(train.sum()),selection_n=int(selection.sum()),evaluation_n=int(evaluation.sum()),classes=names,selected=selected,models=results,paired_logloss_delta_ci95=ci,first_lane_proxy=binary_reference,monthly={mo:score(q,evaluation&np.char.startswith(d,mo)) for mo in ('2026-10','2026-11','2026-12')},venues={str(j):score(q,evaluation&(v==j)) for j in range(1,25)},limitations=['no odds, payout, current actual finish, current actual technique or same-day result features','observed ordinary-finish subset only; no examples of sixth class 恵まれ in verified archive','July-Aug training; September selection; Oct-Dec6 evaluation already explored in earlier research, not prospective','conditional model integrates over all hypothetical winners, no actual winner at inference','classification only; no wagering rules, no production changes'])
Path('technique-classification-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('technique-classification-probabilities.npz',keys=z['keys'],actual_tech=actual_tech,selected=q.astype(np.float32),historical_mixture=b.astype(np.float32))
def compact(a):return {k:v for k,v in a.items() if k not in ('confusion','escape_calibration','recall_pct')}
print(json.dumps({**out,'venues':None,'models':{k:{p:(a if k==selected else compact(a)) for p,a in x.items()} for k,x in results.items()}},ensure_ascii=False))
