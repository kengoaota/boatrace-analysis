"""Pre-close three-ticket study v1.6.0, matched cohorts only."""
from axis_miss_audit import *
from axis_third_order import sid
from itertools import combinations
import csv
COMB=np.array(list(combinations(range(6),3)))
def policies(q,odds):
    i=np.arange(len(q))
    pool=np.stack([P12[JOINT[z]] for z in (q@MASK).argmax(1)])
    ref=np.take_along_axis(pool,(-q[i[:,None],pool]).argsort(1,kind='stable'),axis=1)
    eq=sid[ref]==sid[ref[:,0],None]
    a=ref[eq].reshape(-1,6);b=ref[~eq].reshape(-1,6)
    six=np.where((q[i[:,None],a].sum(1)>=q[i[:,None],b].sum(1))[:,None],a,b)
    p=q[i[:,None],six];o=odds[i[:,None],six]
    assert np.isfinite(o).all() and (o>=1).all()
    def pick(s):return (-s).argsort(1,kind='stable')[:,:3]
    ev=p*o
    choices={'prob':pick(p),'ev':pick(ev),'sqrt':pick(p*np.sqrt(o)),'quarter':pick(p*o**.25)}
    for name,score in [('first_ev',ev),('first_sqrt',p*np.sqrt(o))]:
        choices[name]=np.column_stack([np.zeros(len(p),int),1+pick(score[:,1:])[:,:2]])
    total=p[:,COMB].sum(2)
    value=ev[:,COMB].sum(2)
    for level in (80,90,95):
        valid=total>=total[:,0,None]*(level/100)
        choices['guard'+str(level)]=COMB[np.where(valid,value,-1).argmax(1)]
    return {k:six[i[:,None],np.sort(z,axis=1)] for k,z in choices.items()}

def evaluate(rows,split=None,old=None):
    rows=sorted(rows,key=lambda r:r[0])
    n=len(rows);assert n==len({r[0] for r in rows}) and n>0
    d=np.array([r[0][0] for r in rows])
    if split is None:split=str(d[int(.60*n)])
    masks=dict(early=d<split,late=d>=split,all=np.ones(n,bool))
    assert masks['early'].any() and masks['late'].any()
    if old is not None:masks['new']=np.array([k[0]=='2026-12-13' and '%02d-%02d.json'%k[1:] not in old for k,*_ in rows])
    for day in np.unique(d[masks['late']]):masks[day]=d==day
    q=np.stack([r[1] for r in rows]);o=np.stack([r[4] for r in rows])
    picks=policies(q,o)
    truth=np.array([r[2] for r in rows]);yen=np.array([r[3] for r in rows])
    hs={k:(z==truth[:,None]).any(1) for k,z in picks.items()}
    def stats(k,m):
        N=int(m.sum())
        if N==0:return None
        h=hs[k];paid=(h*yen)[m];cash=int(paid.sum())
        return dict(n=N,hits=int(h[m].sum()),hit_pct=round(100*h[m].mean(),3),stake=300*N,paid=cash,profit=cash-300*N,roi=round(cash/N/3,3),wo_max=round((cash-paid.max())/N/3,3),wo_top3=round((cash-sum(sorted(paid)[-3:]))/N/3,3),changed=int((picks[k][m]!=picks['prob'][m]).any(1).sum()),lost=int((m&hs['prob']&~h).sum()),gained=int((m&~hs['prob']&h).sum()))
    result={label:{k:stats(k,m) for k in picks} for label,m in masks.items()}
    early=result['early'];base=early['prob']
    eligible=[k for k,z in early.items() if z['hits']>=base['hits'] and z['paid']>=base['paid']]
    selected=max(eligible,key=lambda k:(early[k]['wo_max'],early[k]['hits'],early[k]['paid']))
    paired={}
    days=sorted(set(d[masks['late']]))
    if len(days)>=5:
        for k in picks:
            diff=hs[k].astype(int)-hs['prob'].astype(int)
            mat=np.array([[(d==day).sum(),diff[d==day].sum(),(diff*yen)[d==day].sum()] for day in days])
            N,H,Y=mat[np.random.default_rng(1213).integers(len(days),size=(3000,len(days)))].sum(1).T
            paired[k]=[np.quantile(z,[.025,.975]).round(3).tolist() for z in (100*H/N,Y/(3*N))]
    return dict(split=split,selected=selected,first=str(d[0]),last=str(d[-1]),days=len(days),ci95pp=paired,periods=result)
def main(a):
    public=public_quotes(Path('public_odds/data/previews'),Path('inputs/index.gz'))
    rows,scope=archive(a)
    samples=[];counts=collections.Counter()
    for k,q,t,y,_ in rows:
        d,v,r=k
        root=a.live/'live'/d
        name=f'{v:02d}-{r:02d}'
        candidates=[]
        for f in (root/'timed'/name).glob('*-10.json'):
            try:
                cut=ts(read(f)['deadline'])
                if cut.date().isoformat()!=d:continue
                z=quotes(root,name,cut,cut-dt.timedelta(minutes=11))
                if z:candidates.append((z[2],(cut-z[0]).total_seconds()/60))
            except (KeyError,ValueError,TypeError):continue
        if candidates:
            o,gap=min(candidates,key=lambda x:abs(x[1]-10));src='live'
        elif k in public:o,gap=public[k];src='public'
        else:counts['no_qualified_timestamp']+=1;continue
        counts[src]+=1
        samples.append((k,q,t,y,np.array([o[z] for z in T]),gap))
    old=set(Path('old.txt').read_text().splitlines())
    assert old

    x,cov=delta(a,old)

    priced=[r for r in x if r[4] is not None]
    report=dict(version='1.6.0',sha=os.environ['GITHUB_SHA'],scope=scope,research_only=True,coverage=dict(counts),x20_coverage=cov,
        rules='Same max probability trio, 3 x 100 yen. p, p*odds, sqrt and quarter weights, top lock, and all 20 triples maximizing sum of p*odds with >=80/90/95% of highest triple mass. Early selector requires no fewer hits and no lower return than prob then maximizes return without largest payout. Historical G split by day at 60%; X20 split Dec 12; new excludes previous result files. 9 to under 11 minute quotes. X20 computed before quote. No pooled results, no promotion. Only historical replay. Daily paired intervals unadjusted.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        G=evaluate(samples),X=evaluate(priced,'2026-12-12',old))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['モデル','期間','方式','前半選定','件数','的中数','的中率%','回収率%','純利益円','最大払戻除外回収率%','上位3払戻除外回収率%'])
        for src in ['G','X']:
            for period,group in report[src]['periods'].items():
                for k,z in group.items():
                    if z:w.writerow([src,period,k,int(k==report[src]['selected']),z['n'],z['hits'],z['hit_pct'],z['roi'],z['profit'],z['wo_max'],z['wo_top3']])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
