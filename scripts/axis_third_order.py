"""Research v1.5.0. Freeze third-boat and order corrections, then select on a separate block."""
import argparse,json,os,subprocess
from pathlib import Path
import numpy as np
from axis_rolling_bridge_v1 import archive,P12,P24,MASK,JOINT
from axis_confidence_replay import ORD,EVENT,PAIRS
from axis_miss_audit import delta
from itertools import combinations
SETS=list(combinations(range(1,7),3))
sid=np.array([SETS.index(tuple(sorted(o))) for o in ORD])
def evaluate(rows,tune_from,test_from,old=None):
    keys=[r[0] for r in rows]
    n=len(keys);assert n==len(set(keys))
    i=np.arange(n)
    d=np.array([k[0] for k in keys])
    v=np.array([k[1] for k in keys])
    fit=d<tune_from; tune=(d>=tune_from)&(d<test_from); test=d>=test_from
    assert fit.any() and tune.any() and test.any()
    q=np.stack([r[1] for r in rows])
    t=np.array([r[2] for r in rows]); y=np.array([r[3] for r in rows])
    j=(q@MASK).argmax(1)
    ax=np.array([PAIRS.index(JOINT[z][0]) for z in j])
    pool=np.stack([P12[JOINT[z]] for z in j])
    wide=np.stack([P24[JOINT[z][0]] for z in j])
    ok=EVENT[t,ax].astype(bool)
    conf=(q@EVENT)[i,ax]
    inside=(pool==t[:,None]).any(1)
    def rank(score,ids=pool):
        return np.take_along_axis(ids,(-score[i[:,None],ids]).argsort(1,kind='stable'),axis=1)
    ref=rank(q)
    top=ref[:,:2]
    covered=(sid[top]==sid[t,None]).any(1)
    hit=(top==t[:,None]).any(1)
    def explain(m):
        z=dict(n=int(m.sum()),axis_miss=int((m&~ok).sum()),excluded=int((m&ok&~inside).sum()),other_third=int((m&inside&~covered).sum()),wrong_order=int((m&covered&~hit).sum()),hits=int((m&hit).sum()))
        assert sum(z.values())==2*z['n']
        return z
    # Correct predicted set mass conditional on the chosen pair, then order given the set.
    setprob=q@np.eye(20)[sid]
    corr=np.ones((15,20))
    for a in range(15):
        m=fit&ok&(ax==a)
        ids=[z for z,s in enumerate(SETS) if set(PAIRS[a])<=set(s)]
        exp=setprob[m][:,ids]
        exp=exp/exp.sum(1,keepdims=True).clip(1e-12)
        corr[a,ids]=(np.bincount(sid[t[m]],minlength=20)[ids]+25)/(exp.sum(0)+25)
    third=q*corr[ax][:,sid]
    ordered=q.copy()
    for z in range(20):
        ids=np.where(sid==z)[0]
        m=fit&(sid[t]==z)
        p=q[:,ids]/setprob[:,z,None].clip(1e-12)
        ratio=(np.bincount(t[m],minlength=120)[ids]+25)/(p[m].sum(0)+25)
        p=p*ratio
        ordered[:,ids]=p/p.sum(1,keepdims=True).clip(1e-12)*setprob[:,z,None]
    both=ordered*corr[ax][:,sid]
    alternatives=ref[sid[ref]!=sid[ref[:,0],None]].reshape(n,6)
    spread=np.column_stack([ref[:,0],alternatives[:,0]])
    focus=ref[sid[ref]==sid[ref[:,0],None]].reshape(n,6)[:,:2]
    alg={}
    def add(k,r,num=2):
        num=np.broadcast_to(num,(n,))
        assert np.all((num>0)&(num<=r.shape[1]))
        won=((r==t[:,None])&(np.arange(r.shape[1])<num[:,None])).any(1)
        alg[k]=(won,num)
    for name,r in [('base',ref),('third',rank(third)),('order',rank(ordered)),('joint',rank(both)),('wide_joint',rank(both,wide)),('spread',spread),('focus',focus)]:
        add(name,r)
    fixed=list(alg)
    low,high=np.quantile(conf[fit],[1/3,2/3])
    bucket=np.where(conf<low,-1,np.where(conf>high,1,0))
    add('more_high',ref,2+bucket)
    add('more_low',ref,2-bucket)
    def stats(name,m):
        N=int(m.sum())
        if not N:return None
        h,size=alg[name];cash=(h*y)[m];stake=int(size[m].sum())*100
        return dict(n=N,hits=int(h[m].sum()),hit_pct=round(100*h[m].mean(),3),stake=stake,profit=int(cash.sum())-stake,roi=round(100*cash.sum()/stake,3),without_max=round(100*(cash.sum()-cash.max())/stake,3),counts=np.bincount(size[m],minlength=4)[1:].tolist())
    def route(groups,label):
        selected={};win=hit.copy()
        for value in np.unique(groups):
            m=groups==value
            tr=m&tune
            best='base'
            if tr.sum()>=100:
                b=stats('base',tr)
                for name in fixed[1:]:
                    z=stats(name,tr)
                    if z['hits']>b['hits'] and z['roi']>b['roi'] and z['without_max']>stats(best,tr)['without_max']:best=name
            selected[str(value)]=[int(tr.sum()),best]
            win[m]=alg[best][0][m]
        alg[label]=(win,np.full(n,2))
        return selected
    venues=route(v,'venue')
    bands=route(bucket,'confidence')
    def summary(m):return {k:stats(k,m) for k in alg}
    out=dict(fit=int(fit.sum()),tune=int(tune.sum()),test=explain(test),thresholds=[low,high],venue_choices=venues,confidence_choices=bands,results=summary(test),by_band={str(b):explain(test&(bucket==b)) for b in (-1,0,1)},months={mo:summary(np.char.startswith(d,mo)&test) for mo in sorted(set(day[:7] for day in d[test]))})
    if old is not None:
        new=np.array([k[0]=='2026-12-13' and '%02d-%02d.json'%k[1:] not in old for k in keys])
        out['additional']=summary(new);out['additional_stages']=explain(new)
    if len(set(d[test]))>=5:
        ci={}
        for name,(won,size) in alg.items():
            arr=np.stack([np.ones(n),won.astype(int)-hit.astype(int),won*y,size*100,hit*y],1)
            daily=np.stack([arr[d==day].sum(0) for day in sorted(set(d[test]))])
            N,H,Y,S,B=daily[np.random.default_rng(1213).integers(len(daily),size=(3000,len(daily)))].sum(1).T
            ci[name]=[np.quantile(z,[.025,.975]).round(3).tolist() for z in (100*H/N,100*Y/S-B/(2*N))]
        out['paired_day_ci95_hit_roi_pp']=ci
    return out
def main(a):
    rows,scope=archive(a)
    x,cov=delta(a,set())
    old=set(Path('old.txt').read_text().splitlines());assert old
    report=dict(version='1.5.0',sha=os.environ['GITHUB_SHA'],research_only=True,scope=scope,x20_coverage=cov,
        rules='Fixed axes. Counts 1,2,3 from axis probability training tertiles. 100 yen per ticket. All eligible races. G fit September, select October, evaluate Nov-Dec5. X20 fit Dec9-10, select Dec11, evaluate Dec12-13. Venue/band minimum 100 selection races, require both metrics plus top payout sensitivity. Saved probability replay only, not prospective. Additional X20 excludes files present at previous audit. Previously examined dates, no promotion.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        G=evaluate(rows,'2026-10-01','2026-11-01'),X=evaluate(x,'2026-12-11','2026-12-12',old))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
