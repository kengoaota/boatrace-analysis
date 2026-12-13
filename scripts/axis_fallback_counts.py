"""Research 1.7.0: fallback timing, frozen rider pair calibration and 1-6 permutation counts."""
from axis_priced_trio import *
from axis_confidence_replay import PAIRS
def earlier(root,k,cut,at):
    valid=[]
    for f in (root/"timed"/k).glob(cut.strftime("%H%M")+"-15.json"):
        try:
            x=read(f);p=x["pages"]["odds3t"]
            assert p["status"]=="saved" and p["matrix_complete"] is True
            assert stamp(x["deadline"])==stamp(p["deadline"])==cut
            u=urlparse(p["source"]);qs=parse_qs(u.query);v,n=map(int,k.split("-"))
            assert u.hostname=="www.boatrace.jp" and u.path.endswith("/odds3t") and qs["hd"]==[cut.strftime("%Y%m%d")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n
            fetch,pub=stamp(p["fetched_at"]),stamp(p["publisher_at"])
            assert pub<=fetch<cut and at<=cut-dt.timedelta(minutes=9) and 840<=(cut-fetch).total_seconds()<960 and pub.date()==cut.date()
            o={z.replace("-",""):float(y) for z,y in p["odds"].items()}
            assert set(o)==set(T) and all(math.isfinite(y) and y>=1 for y in o.values())
            valid.append((fetch,pub,o))
        except (AssertionError,KeyError,TypeError,ValueError):continue
    return min(valid,key=lambda z:abs((cut-z[0]).total_seconds()-900)) if valid else None

def main(a):
    rows,cov=delta(a,set())
    frozen=read(Path('forward.json'))
    corr=np.asarray(frozen['correction'])
    assert corr.shape==(15,20)
    index={x['key']:x for x in read(a.pred/'2026-12-13/x20_latest.json')['races']}
    actual={};items=[];dates={};scored={}
    for (d,v,r),q,t,y,o,_ in rows:
        k=f'{v:02d}-{r:02d}'
        if d==frozen['date'] and k in frozen['tickets']:
            z=frozen['tickets'][k]
            assert z['cutoff']==index[k]['cutoff'] and stamp(frozen['at'])<stamp(z['cutoff'])
            scored[k]=dict(result=T[t],payout=y,**{name:int(y)*(T[t] in z[name])-200 for name in ('prob','third')})
        if d not in dates:dates[d]={x['key']:x for x in read(a.pred/d/'x20_latest.json')['races']}
        x=dates[d][k]
        z=earlier(a.live/'live'/d,k,stamp(x['cutoff']),stamp(x['calculated_at']))
        early=np.array([z[2][u] for u in T]) if z else None
        items.append((d,q,t,y,o,early))
    assert items
    d=np.array([r[0] for r in items])
    q=np.stack([r[1] for r in items]);t=np.array([r[2] for r in items]);y=np.array([r[3] for r in items])
    has10=np.array([r[4] is not None for r in items]);has15=np.array([r[5] is not None for r in items])
    def stack(j):return np.stack([r[j] if r[j] is not None else np.ones(120) for r in items])
    o10=stack(4);o15=stack(5)
    choice=(q@MASK).argmax(1)
    pools=np.stack([P12[JOINT[j]] for j in choice])
    axis=np.array([PAIRS.index(JOINT[j][0]) for j in choice])
    i=np.arange(len(q))
    top=np.take_along_axis(pools,(-q[i[:,None],pools]).argsort(1,kind='stable'),axis=1)
    eq=sid[top]==sid[top[:,0],None]
    A=top[eq].reshape(-1,6);B=top[~eq].reshape(-1,6)
    def trio(m):
        return np.where((m[i[:,None],A].sum(1)>=m[i[:,None],B].sum(1))[:,None],A,B)
    base=trio(q);adjust=trio(q*corr[axis][:,sid])
    def rank(pool,o):
        return np.take_along_axis(pool,(-(q*o**.25)[i[:,None],pool]).argsort(1,kind='stable'),axis=1)
    r10=rank(base,o10);r15=rank(base,o15)
    fallback=np.where(has10[:,None],o10,o15)
    methods={'prob':base,'quarter':rank(base,fallback),'corrected_prob':adjust,'corrected_quarter':rank(adjust,fallback)}
    def stats(m,r,n):
        N=int(m.sum())
        if not N:return None
        h=(r[:,:n]==t[:,None]).any(1)
        paid=y[m]*h[m];total=int(paid.sum())
        return dict(n=N,hits=int(h[m].sum()),hit_pct=round(100*h[m].mean(),3),stake=N*n*100,profit=total-N*n*100,roi=round(total/N/n,3),wo_max=round((total-paid.max())/N/n,3),wo_three=round((total-sum(sorted(paid)[-3:]))/N/n,3))
    later=d>='2026-12-12'
    use=has10|has15
    groups={'all':use,'after_training':use&(d>='2026-12-11'),'late':use&later,'late10':has10&later,'late15only':has15&~has10&later,'dec13':use&(d=='2026-12-13')}
    def compare(m):
        return {name:{n:stats(m,r,n) for n in range(1,7)} for name,r in methods.items() if name in ('prob','quarter') or not (m&(d<'2026-12-11')).any()}
    paired={}
    for name,m in [('all',has10&has15),('late',has10&has15&later)]:
        changes=(np.sort(r10[:,:3],axis=1)!=np.sort(r15[:,:3],axis=1)).any(1)
        paired[name]=dict(n=int(m.sum()),changed=int((m&changes).sum()),ten=stats(m,r10,3),fifteen=stats(m,r15,3))
    report=dict(version='1.7.0',sha=os.environ['GITHUB_SHA'],research_only=True,forward=scored,pending_or_excluded=sorted(set(frozen['tickets'])-set(scored)),coverage=cov,
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        timing=dict(total=len(items),ten=int(has10.sum()),fifteen=int(has15.sum()),only15=int((has15&~has10).sum()),neither=int((~use).sum())),
        rules='Virtual 100 yen each. X20 deadline-9 decision. Prefer complete 9 to <11min fetch after X20; otherwise use complete 14 to <16min fetch even if preceding X20. Missing both not simulated. Frozen correction from Dec9-10 applied to trio mass only after training. Same races per group. Timing comparison uncorrected quarter 3. Only forward field is prospective two-ticket scoring. No promotion.',
        paired=paired,groups={k:compare(m) for k,m in groups.items()})
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['期間','方式','点数','件数','的中数','的中率','回収率','純利益','最高払戻除外回収率'])
        for group,methods in report['groups'].items():
            for method,counts in methods.items():
                for n,z in counts.items():
                    if z:w.writerow([group,method,n,z['n'],z['hits'],z['hit_pct'],z['roi'],z['profit'],z['wo_max']])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('pred','live','out'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
