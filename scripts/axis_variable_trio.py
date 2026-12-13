"""Research 1.8.0. Conditional stake counts vs fixed counts and same-volume matched comparator."""
from axis_priced_trio import *
from axis_fallback_counts import earlier
def study(rows,split):
    rows=sorted(rows,key=lambda r:r[0])
    n=len(rows);assert n==len({r[0] for r in rows})
    d=np.array([r[0][0] for r in rows])
    train=d<split
    assert train.any() and (~train).any()
    q=np.stack([r[1] for r in rows]);odds=np.stack([r[4] for r in rows])
    t=np.array([r[2] for r in rows]);y=np.array([r[3] for r in rows])
    i=np.arange(len(q))
    pool=np.stack([P12[JOINT[z]] for z in (q@MASK).argmax(1)])
    ref=np.take_along_axis(pool,(-q[i[:,None],pool]).argsort(1,kind='stable'),axis=1)
    eq=sid[ref]==sid[ref[:,0],None]
    a=ref[eq].reshape(-1,6);b=ref[~eq].reshape(-1,6)
    six=np.where((q[i[:,None],a].sum(1)>=q[i[:,None],b].sum(1))[:,None],a,b)
    p=q[i[:,None],six];o=odds[i[:,None],six]
    assert np.isfinite(o).all() and (o>=1).all()
    rank=(-(p*o**.25)).argsort(1,kind='stable')[:,:3]
    picks=six[i[:,None],rank]
    prob=q[i[:,None],picks];price=odds[i[:,None],picks]
    ev=prob*price
    won=picks==t[:,None]
    thresholds={}
    def tiers(name,signal):
        cuts=np.quantile(signal[train],[1/3,2/3])
        thresholds[name]=cuts.tolist()
        return 1+(signal>cuts[0]).astype(int)+(signal>cuts[1]).astype(int)
    counts={str(k):np.full(n,k) for k in (1,2,3)}
    counts['mass']=tiers('mass',p.sum(1))
    counts['gap']=tiers('gap',prob[:,1:].sum(1)/prob[:,0].clip(1e-12))
    counts['extra_ev']=tiers('extra_ev',ev[:,1:].mean(1))
    counts['extra_prob']=tiers('extra_prob',prob[:,1:].sum(1))
    counts['breakeven']=1+np.column_stack([np.zeros(n),ev[:,1]-1,ev[:,1:].sum(1)-2]).argmax(1)
    counts['joint']=tiers('joint',np.sqrt(prob[:,1:].sum(1)*ev[:,1:].sum(1)))
    def metric(m,k):
        size=counts[k][m];N=len(size)
        if N==0:return None
        h=(won[m]&(np.arange(3)<size[:,None])).any(1)
        paid=y[m]*h;stake=int(size.sum())*100
        # Day-stratified expected payout if the same counts were randomly reassigned within each day.
        expected=0
        for day in np.unique(d[m]):
            z=d[m]==day
            freq=(size[z,None]>np.arange(3)).mean(0)
            expected+=((y[m][z,None]*won[m][z])@freq).sum()
        return dict(n=N,counts=np.bincount(size,minlength=4)[1:].tolist(),hits=int(h.sum()),hit_pct=round(h.mean()*100,3),stake=stake,profit=int(paid.sum())-stake,roi=round(paid.sum()*100/stake,3),wo_max=round((paid.sum()-paid.max())*100/stake,3),wo3=round((paid.sum()-sum(sorted(paid)[-3:]))*100/stake,3),matched_excess_yen=round(float(paid.sum()-expected),1))
    def summary(m):return {k:metric(m,k) for k in counts}
    dev=summary(train)
    dynamic=[k for k in counts if not k.isdigit()]
    chosen=max(dynamic,key=lambda k:(dev[k]['wo_max'],dev[k]['roi'],k))
    out=dict(split=split,thresholds=thresholds,chosen=chosen,early=dev,late=summary(~train),all=summary(i>=0),by_date={day:summary(d==day) for day in np.unique(d[~train])})
    out['incremental']={}
    for label,m in [('all',i>=0),('late',~train)]:
        out['incremental'][label]=[dict(hits=int(h.sum()),profit=int((h*y[m]).sum()-100*m.sum()),roi=round(float((h*y[m]).mean()),3)) for h in won[m].T]
    return out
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
    x,cov=delta(a,set())
    dates={};priced=[];sources=collections.Counter()
    for key,q,t,y,o,_ in x:
        d,v,r=key;k=f'{v:02d}-{r:02d}'
        if o is None:
            if d not in dates:dates[d]={z['key']:z for z in read(a.pred/d/'x20_latest.json')['races']}
            z=dates[d][k]
            snap=earlier(a.live/'live'/d,k,stamp(z['cutoff']),stamp(z['calculated_at']))
            if snap is None:sources['unavailable']+=1;continue
            o=np.array([snap[2][u] for u in T]);sources['fallback15']+=1
        else:sources['preferred10']+=1
        priced.append((key,q,t,y,o))
    report=dict(version='1.8.0',sha=os.environ['GITHUB_SHA'],scope=scope,research_only=True,coverage=dict(counts),x20_coverage=cov,slots=dict(sources),
        rules='Same trio, quarter odds rank, 100 yen per ticket. Earlier block tertiles per signal. Pick variable rule on early ROI excluding largest payout. Day-matched reference reassigns sizes uniformly within day in expectation. G split Sep12 and X20 split Dec12, no pooling. No promotion. Preclose odds per v1.6 and v1.7. Prior periods already inspected.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        G=study(samples,'2026-09-12'),X=study(priced,'2026-12-12'))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['モデル','期間','方式','前半選定','1点件数','2点件数','3点件数','的中率%','回収率%','純利益円','最大払戻除外回収率%','同日同額ランダム配分との差額円'])
        for src in ['G','X']:
            for period in ('early','late','all'):
                for k,z in report[src][period].items():
                    w.writerow([src,period,k,int(k==report[src]['chosen']),*z['counts'],z['hit_pct'],z['roi'],z['profit'],z['wo_max'],z['matched_excess_yen']])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
