"""Research v1.5.2. Nested six-order sweep with original-set attribution."""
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

    sets=sid[top]
    two=sets[:,0]!=sets[:,1]
    missed=covered&~hit
    if test_from=='2026-11-01':
        assert test.sum()==4811 and (test&missed).sum()==1003 and (test&hit).sum()==857
    def order(z):
        return ref[sid[ref]==z[:,None]].reshape(n,6)
    first=order(sets[:,0])
    second=order(sets[:,1])
    assert (first[:,0]==top[:,0]).all()
    other=ref[sid[ref]!=sets[:,0,None]].reshape(n,6)
    best=np.where((q[i[:,None],first].sum(1)>=q[i[:,None],other].sum(1))[:,None],first,other)
    def metrics(mask,h,count):
        a=int(mask.sum());cost=int(count[mask].sum())*100
        if not cost:return None
        paid=(y*h)[mask];cash=int(paid.sum())
        return dict(n=a,hits=int(h[mask].sum()),hit_pct=round(100*h[mask].mean(),3),stake=cost,paid=cash,profit=cash-cost,roi=round(100*cash/cost,3),roi_wo_max=round(100*(cash-paid.max())/cost,3),recovered=int((mask&missed&h).sum()),lost=int((mask&hit&~h).sum()))
    def summarize(m):
        data={'n':int(m.sum()),'two_sets':int((m&two).sum()),'misses':int((m&missed).sum()),'misses_two_sets':int((m&missed&two).sum()),'one_set':{},'both_sets':{},'max_mass':{},'only_original_single':{},'conditional':{}}
        for k in range(1,7):
            a=(first[:,:k]==t[:,None]).any(1)
            b=(second[:,:k]==t[:,None]).any(1)
            h=a|b
            c=np.full(n,k)
            data['one_set'][k]=metrics(m,a,c)
            data['both_sets'][k]=metrics(m,h,c+two*k)
            data['max_mass'][k]=metrics(m,(best[:,:k]==t[:,None]).any(1),c)
            data['only_original_single'][k]=metrics(m&~two,a,c)
            data['conditional'][k]=metrics(m&covered,h,c+two*k)
        assert data['both_sets'][6]['recovered']==data['misses']
        assert data['both_sets'][2]['lost']==0
        return data
    return dict(evaluation=summarize(test),full=summarize(i>=0),months={mo:summarize(test&np.char.startswith(d,mo)) for mo in sorted(set(x[:7] for x in d[test]))})
def main(a):
    rows,scope=archive(a)
    x,cov=delta(a,set())
    old=None
    report=dict(version='1.5.2',sha=os.environ['GITHUB_SHA'],research_only=True,scope=scope,x20_coverage=cov,
        rules='100 yen each, frozen original joint pair and exclusions. Order by stored G or X20 probability. one_set uses the top ticket trio. both_sets expands every distinct original trio, with no duplicate stakes. max_mass chooses highest summed probability trio from the eligible two. conditional is post-outcome diagnostic only. Evaluation windows from prior v1.5.0. No promotion.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        G=evaluate(rows,'2026-10-01','2026-11-01'),X=evaluate(x,'2026-12-11','2026-12-12',old))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
