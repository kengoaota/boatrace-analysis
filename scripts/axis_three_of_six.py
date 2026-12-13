"""Research v1.5.3. Exhaustive three-of-six patterns."""
import csv,itertools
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
    perm=list(itertools.permutations(range(3)))
    idx={tuple(x):k for k,x in enumerate(ORD)}
    codes=[''.join('ABC'[z] for z in r) for r in perm]
    def arrange(a):
        return np.array([[idx[tuple(row[j] for j in permute)] for permute in perm] for row in a])
    lead=np.asarray(ORD)[best[:,0]]
    control=(best[:,:3]==t[:,None]).any(1)
    if test_from=='2026-11-01':
        assert (test.sum(),control[test].sum(),y[test&control].sum())==(4811,1019,1277630)
    elif test_from=='2026-12-12':
        assert (test.sum(),control[test].sum(),y[test&control].sum())==(201,54,67780)
    def metric(h,m):
        a=int(m.sum());cash=y[h&m];paid=int(cash.sum());cost=a*300
        return dict(n=a,hits=len(cash),hit_pct=round(100*len(cash)/a,4),paid=paid,stake=cost,profit=paid-cost,roi=round(paid/(3*a),4),without_max=round((paid-int(cash.max(initial=0)))/(3*a),4),recovered=int((h&m&missed).sum()),lost_vs_top3=int((control&m&~h).sum()),gained_vs_top3=int((~control&m&h).sum()))
    out={}
    for mode,orders in [('lane',arrange(np.sort(lead,axis=1))),('predicted',arrange(lead)),('rank',best)]:
        assert np.array_equal(np.sort(orders,1),np.sort(best,1))
        patterns={};hmap={}
        for comb in combinations(range(6),3):
            name='-'.join(str(k+1) if mode=='rank' else codes[k] for k in comb)
            h=(orders[:,comb]==t[:,None]).any(1)
            hmap[name]=h
            patterns[name]={part:metric(h,m) for part,m in [('early',~test),('late',test),('all',i>=0)]}
        assert len(patterns)==20
        assert np.array_equal(np.stack(list(hmap.values())).sum(0),10*(sid[t]==sid[best[:,0]]))
        chosen=max(patterns,key=lambda k:(patterns[k]['early']['paid'],patterns[k]['early']['hits'],k))
        stable=max(patterns,key=lambda k:(patterns[k]['early']['without_max'],patterns[k]['early']['hits'],k))
        leader=max(patterns,key=lambda k:(patterns[k]['late']['paid'],patterns[k]['late']['hits'],k))
        result=dict(selected=chosen,sensitivity_pick=stable,posthoc=leader,patterns=patterns)
        if len(set(d[test]))>=5:
            delta=hmap[chosen].astype(int)-control.astype(int)
            ar=np.stack([np.ones(n),delta,delta*y],1)
            day=np.stack([ar[d==dt].sum(0) for dt in sorted(set(d[test]))])
            N,H,Y=day[np.random.default_rng(1213).integers(len(day),size=(3000,len(day)))].sum(1).T
            result['paired_95pp']=[np.quantile(z,[.025,.975]).round(3).tolist() for z in (100*H/N,Y/(3*N))]
        out[mode]=result
    return out
def main(a):
    rows,scope=archive(a)
    x,cov=delta(a,set())
    old=None
    report=dict(version='1.5.3',sha=os.environ['GITHUB_SHA'],research_only=True,scope=scope,x20_coverage=cov,
        rules='Same max-mass trio and cohorts as v1.5.2. 100 yen per ticket. A B C are ascending lane numbers (lane) or first through third in most likely permutation (predicted). Rank means decreasing probability among six. Each encoding tests all 20 triples. Choose largest early ROI then hits, sensitivity excludes max payout. Posthoc leaders exploratory only. Split Nov 1 for G and Dec 12 for X20. Historical replay only, no promotion.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        G=evaluate(rows,'2026-10-01','2026-11-01'),X=evaluate(x,'2026-12-11','2026-12-12',old))
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'patterns.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['モデル','基準','3点','前半選定','前半回収率(%)','後半件数','的中数','的中率(%)','回収率(%)','純利益(円)','最大払戻除外回収率(%)','全期間回収率(%)'])
        for src in ('G','X'):
            for mode,group in report[src].items():
                for name,data in group['patterns'].items():
                    z=data['late']
                    writer.writerow([src,dict(lane='艇番順',predicted='予測着順',rank='確率順位')[mode],name.replace('-', ' / '),int(group['selected']==name),data['early']['roi'],z['n'],z['hits'],z['hit_pct'],z['roi'],z['profit'],z['without_max'],data['all']['roi']])
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
