"""Research: recover archived winning techniques and test prior-day history features."""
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
def softmax(q):return np.exp(q-logsumexp(q,axis=1,keepdims=True))
def fit(Q,F,pen):
    F=F-F.mean(axis=1,keepdims=True)
    scale=np.maximum(np.sqrt(np.mean(F[cal]**2,axis=(0,1))),.025)
    X=np.clip(F[cal]/scale,-8,8);L=np.log(Q.clip(1e-15));L0=L[cal];y=truth['3t'][cal];rr=np.arange(len(y))
    def loss(w):
        p=L0+X@w;norm=logsumexp(p,axis=1);g=np.exp(p-norm[:,None]);g[rr,y]-=1
        return float(np.mean(norm-p[rr,y])+pen*np.dot(w,w)),np.einsum('nc,ncd->d',g,X,optimize=True)/len(y)+2*pen*w
    res=minimize(loss,np.zeros(X.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-9})
    if not res.success:raise RuntimeError(str(res.message))
    q=softmax(L+np.clip(F/scale,-8,8)@res.x)
    return q,dict(weights=res.x.tolist(),scale=scale.tolist())
def trio(q):return np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1)
def stats(q,mask,m):
    y=truth[m][mask];a=q[mask];h=a.argmax(axis=1)==y;paid=int(settled[m][mask][h].sum());nn=len(y)
    if not nn:return None
    return dict(n=nn,hits=int(h.sum()),hit_pct=round(100*float(h.mean()),3),roi=round(paid/nn,3),stake=100*nn,paid=paid,profit=paid-100*nn,logloss=round(float(-np.log(a[np.arange(nn),y].clip(1e-15)).mean()),6))
periods={'selection_sep':dev,'evaluation_oct_dec':hold}
qs={'K_conditional':base};params={}
for name,cols in [('rider_method',slice(0,12)),('venue_pattern',slice(12,15)),('start_pressure',slice(15,19)),('all',slice(0,19))]:
    for pen in (.01,.05):
        tag=f'{name}_{pen}';q,par=fit(base,F[:,:,cols],pen);qs[tag]=q;params[tag]=par
models={name:{m:{p:stats(a,mask,m) for p,mask in periods.items()} for m,a in [('3t',q),('3f',trio(q))]} for name,q in qs.items()}
sel={m:min(models,key=lambda k:models[k][m]['selection_sep']['logloss']) for m in ('3t','3f')}
days=sorted(set(d[hold]));rng=np.random.default_rng(20261208);draw=rng.integers(0,len(days),(2000,len(days)))
details={};saved={}
for m in ('3t','3f'):
    q=qs[sel[m]];b=base
    if m=='3f':q=trio(q);b=trio(b)
    saved[m]=q.astype(np.float32);t=truth[m];pay=settled[m]
    delta=-np.log(q[idx,t].clip(1e-15))+np.log(b[idx,t].clip(1e-15));money=pay*((q.argmax(axis=1)==t).astype(int)-(b.argmax(axis=1)==t).astype(int))
    rows=np.array([[delta[d==day].sum(),money[d==day].sum(),(d==day).sum()] for day in days]);boot=rows[draw].sum(axis=1)
    details[m]=dict(paired_ci95={'logloss_delta':np.round(np.quantile(boot[:,0]/boot[:,2],[.025,.975]),6).tolist(),'roi_delta_pp':np.round(np.quantile(boot[:,1]/boot[:,2],[.025,.975]),3).tolist()},monthly={mo:{'selected':stats(q,np.char.startswith(d,mo),m),'baseline':stats(b,np.char.startswith(d,mo),m)} for mo in ('2026-09','2026-10','2026-11','2026-12')},venues={str(j):{'selected':stats(q,hold&(v==j),m),'baseline':stats(b,hold&(v==j),m)} for j in range(1,25)},realized_method_diagnostics={name:{'selected':stats(q,hold&(actual_tech==j),m),'baseline':stats(b,hold&(actual_tech==j),m)} for j,name in enumerate(tech)})
a=models[sel['3t']]['3t']['evaluation_oct_dec'];b=models[sel['3f']]['3f']['evaluation_oct_dec']
out=dict(n=n,coverage=dict(counts),methods_actual_counts={name:int(sum(x[0]==j for x in verified.values())) for j,name in enumerate(tech)},selected=sel,models=models,details=details,combined=dict(stake=a['stake']+b['stake'],paid=a['paid']+b['paid'],profit=a['profit']+b['profit'],roi=round((a['paid']+b['paid'])/(2*hold.sum()),3)),limitations=['actual method is used only in earlier dates or retrospective stratification; never as current forecast input','technique probabilities are smoothed historical estimates conditional on hypothesized winner, not a physical simulation','conditional baseline already fit Jul-Aug; residual fit Jul-Aug and selection Sep, evaluation Oct-Dec6 repeatedly explored, not prospective','no odds, no payout training objective, no production change','no new external collection, official archive hash and winner/registration matched; unknown method excluded from historical features'])
Path('winning-technique-audit.json').write_text(json.dumps({**out,'parameters':params},ensure_ascii=False,indent=2))
np.savez_compressed('winning-technique-probabilities.npz',keys=z['keys'],truth3t=truth['3t'],truth3f=truth['3f'],**saved)
print(json.dumps({**out,'details':{m:{k:v for k,v in a.items() if k!='venues'} for m,a in details.items()}},ensure_ascii=False))
