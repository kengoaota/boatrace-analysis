"""Research 1.4.2. Fixed train Sep-Oct; paired historical evaluation Nov-Dec 5."""
import argparse,json,os,sqlite3
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from axis_rolling_bridge_v1 import archive,P12,P24,MASK,JOINT
from axis_rider_pair_replay import historical_features,PAIRS
from axis_confidence_replay import EVENT,readgz

def main(a):
    rows,scope=archive(a)
    keys=[r[0] for r in rows]
    days=np.array([k[0] for k in keys])
    train=days<'2026-11-01'
    n=len(rows)
    ix=np.arange(n)
    g=np.load(a.independent,allow_pickle=False)
    lookup={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g['keys'])}
    idx=[lookup[k] for k in keys]
    q=np.stack([r[1] for r in rows])
    truth=np.array([r[2] for r in rows])
    yen=np.array([r[3] for r in rows])
    with sqlite3.connect(f'file:{a.db}?mode=ro',uri=True) as db:
        from collections import defaultdict,deque
        from datetime import date
        entries=defaultdict(set)
        for day,v,r,l,reg in db.execute("select distinct day,venue,race,lane,registration from entries where day between '2026-09-01' and '2026-12-05'"):
            try:entries[(day,int(v),int(r)),int(l)].add(int(reg))
            except (ValueError,TypeError):pass
        history=defaultdict(lambda:defaultdict(set))
        for day,v,r,l,reg,course,finish in db.execute("select distinct day,venue,race,lane,registration,course,finish from finishes where day between '2026-01-01' and '2026-12-05'"):
            try:
                rec=(int(l),int(reg),int(course),int(finish))
                history[day][int(v),int(r)].add(rec)
            except (ValueError,TypeError):pass
        by=defaultdict(list)
        for i,k in enumerate(keys):by[k[0]].append(i)
        H=defaultdict(deque);raw=np.zeros((n,6,3))
        coverage=dict(history=0,with_prior=0,with_same_lane=0,missing_id=0)
        lanes=set(range(1,7))
        for day in sorted(set(history)|set(by)):
            t=date.fromisoformat(day).toordinal()
            for i in by[day]:
                for l in lanes:
                    regs=entries[keys[i],l]
                    if len(regs)!=1:coverage['missing_id']+=1;continue
                    h=H[next(iter(regs))]
                    while h and h[0][0]<t-180:h.popleft()
                    if not h:continue
                    coverage['with_prior']+=1
                    same=[x for x in h if x[1]==l]
                    coverage['with_same_lane']+=int(bool(same))
                    p=np.zeros(6);p[l-1]=8
                    success=np.zeros(6);total=np.zeros(6)
                    for _,lane,c,hit in h:
                        if lane==l:p[c-1]+=1
                        success[c-1]+=hit;total[c-1]+=1
                    p/=p.sum()
                    raw[i,l-1]=[l-p@np.arange(1,7),1-p[l-1],p@((success+6)/(total+12))-.5]
            for group in history[day].values():
                if len(group)!=6 or any({x[j] for x in group}!=lanes for j in (0,2,3)) or len({x[1] for x in group})!=6:continue
                coverage['history']+=1
                for l,reg,c,finish in group:H[reg].append((t,l,c,int(finish<=3)))
    mass=q@MASK
    columns=np.array([[i for i,z in enumerate(JOINT) if z[0]==p] for p in PAIRS])
    selected=columns[np.arange(15),mass[:,columns].argmax(2)]
    pools=np.stack([P12[z] for z in JOINT])[selected]
    val=q[ix[:,None,None],pools]
    order=(-val).argsort(axis=2,kind='stable')
    ranked=np.take_along_axis(pools,order,axis=2)
    top=ranked[:,:,:2]
    hits=(truth[:,None,None]==top).any(2)
    axes=EVENT[truth].astype(int)
    base=mass[ix[:,None],selected].argmax(1)
    assert axes[ix,base].sum()==7726 and hits[ix,base].sum()==2343
    old=np.array([PAIRS.index(tuple(sorted(r['variants']['full_shrunk']['axis']))) for r in sorted(readgz(a.axes),key=lambda r:(r['day'],int(r['venue']),int(r['race'])))])
    assert axes[ix,old].sum()==7740
    # Model relative lane strength with G top-three probability as fixed logistic offset.
    from axis_confidence_replay import PRES
    from scipy.optimize import minimize
    from scipy.special import expit
    mu=(q@PRES).clip(.001,.999)
    off=np.log(mu/(1-mu))
    true=PRES[truth].astype(float)
    rel=(raw-raw.mean(1,keepdims=True))/np.maximum(raw[train].std((0,1)),.01)
    choices={'joint':base,'prior_axis':old}
    coeff={}
    pairs=np.asarray(PAIRS)-1
    for name,cols in [('shift',[0,1]),('course_skill',[2]),('both',[0,1,2])]:
        x=rel[:,:,cols]
        X=x[train].reshape(-1,len(cols))
        y=true[train].ravel()
        a0=off[train].ravel()
        def target(w):
            z=a0+X@w
            return np.sum(np.logaddexp(0,z)-y*z)+50*w@w,X.T@(expit(z)-y)+100*w
        fit=minimize(target,np.zeros(len(cols)),jac=True,method='L-BFGS-B')
        assert fit.success
        coeff[name]=fit.x.tolist()
        adjust=x@fit.x
        choices[name]=(np.log(mass[ix[:,None],selected].clip(1e-12))+adjust[:,pairs].sum(2)).argmax(1)
    def stats(j,mask):
        axis=axes[ix,j];win=hits[ix,j];pay=win*yen
        N=int(mask.sum())
        if not N:return None
        return dict(n=N,axis_hits=int(axis[mask].sum()),axis_pct=round(100*axis[mask].mean(),3),hits=int(win[mask].sum()),hit_pct=round(100*win[mask].mean(),3),roi=round(pay[mask].mean()/2,3),profit=int(pay[mask].sum())-N*200,without_max=round((pay[mask].sum()-pay[mask].max())/N/2,3),changed=int(((j!=base)&mask).sum()))
    def paired(j,ref):
        diff=hits[ix,j].astype(int)-hits[ix,ref].astype(int)
        ar=np.stack([np.ones(n),axes[ix,j]-axes[ix,ref],diff,diff*yen],1)
        daily=np.stack([ar[days==day].sum(0) for day in sorted(set(days[~train]))])
        N,A,H,Y=daily[np.random.default_rng(1213).integers(len(daily),size=(3000,len(daily)))].sum(1).T
        return {k:np.quantile(z,[.025,.975]).round(3).tolist() for k,z in [('axis',100*A/N),('hit',100*H/N),('roi',Y/(2*N))]}
    report=dict(version='1.4.2',sha=os.environ['GITHUB_SHA'],scope=scope,coverage=coverage,research_only=True,
        coefficients=coeff,rules='Fixed G lane top3 logit offsets. Estimate within-race course drift and expected rider course form residuals on September-October only. Only preceding 180 days of valid completed course histories. Same lane empirical course distribution shrunk toward lane with 8 starts; course form shrunk toward 50% with 12 starts. Missing history neutral, no current finish or actual course. Apply summed logit increments to joint log mass, keep G exclusion and order rule conditional on axis. Same Nov-Dec5 prior evaluation, not prospective. CI by day. Prior axis uses full_shrunk only.',
        evaluation={k:stats(j,~train) for k,j in choices.items()},
        ci={k:{r:paired(j,choices[r]) for r in ('joint','prior_axis')} for k,j in choices.items()},
        monthly={m:{k:stats(j,np.char.startswith(days,m)) for k,j in choices.items()} for m in ('2026-11','2026-12')},
        venues={v:{k:stats(j,(~train)&np.array([x[1]==v for x in keys])) for k,j in choices.items()} for v in range(1,25)})
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
