"""v1.3.0 Paired miss attribution. No model selection or pooling."""
from axis_price_window_v1 import *
from axis_rolling_bridge_v1 import archive
from axis_odds_expanded import valid,ts
import gzip,csv,subprocess
def public_quotes(root,index):
    # Only rows approved by the existing official-cutoff validation index.
    wanted=collections.defaultdict(dict)
    with gzip.open(index,"rt",encoding="utf8") as f:
        for j in map(json.loads,f):
            if j["market"]=="tierce" and j["slot"]==10 and j["quality"]=="exact_timestamp" and j["source"].startswith("od3/") and 9<=j["gap_minutes"]<11:
                wanted[j["source"]][int(j["record"])]=(j["date"],int(j["venue"]),int(j["race"]),j["gap_minutes"])
    out={}
    for name,lines in wanted.items():
        with (root/name).open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            cols={c[len("3連単_"):].replace("-","").replace("=",""):c for c in reader.fieldnames if c.startswith("3連単_")}
            for i,row in enumerate(reader,2):
                if i not in lines:continue
                k=lines[i][:3];gap=lines[i][3]
                assert (row["レース日"],int(row["レース場"]),int(row["レース回"].rstrip("R")))==k
                assert row["レースコード"]==k[0].replace("-","")+f"{k[1]:02d}{k[2]:02d}"
                odds={t:float(row[c]) for t,c in cols.items()}
                if valid(odds) and (k not in out or abs(gap-10)<abs(out[k][1]-10)):out[k]=(odds,gap)
    return out

def delta(a,old):
    groups=collections.defaultdict(list);coverage=collections.Counter();rows=[]
    for folder in sorted(a.pred.glob("2026-12-*")):
        d=folder.name
        if not "2026-12-09"<=d<="2026-12-13":continue
        if not (folder/"x20_latest.json").is_file():
            coverage[d+":missing_x20_index"]+=1
            continue
        latest=read(folder/"x20_latest.json");assert latest["date"]==d
        for x in latest["races"]:
            if x.get("status")!="saved":continue
            coverage[d+":saved"]+=1;k=x["key"]

            try:
                cut=stamp(x["cutoff"]);at=stamp(x["calculated_at"])
                p=read(folder/"x20_predictions"/k/cut.strftime("%H%M")/"X20_60d_venue_frozen.json")
                assert cut.date().isoformat()==d and p["key"]==k and p["cutoff"]==x["cutoff"] and stamp(p["calculated_at"])==at<cut and p["status"]=="saved" and p["virtual_only"]
                q=np.asarray(p["probabilities"],float)
                assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6 and T[q.argmax()]==p["trifecta"].replace("-","")
                raw=read(a.live/"live"/d/"results"/(k+".json"))
                v,n=map(int,k.split("-"));u=urlparse(raw["source"]);qs=parse_qs(u.query)
                assert u.hostname=="www.boatrace.jp" and qs["hd"]==[d.replace("-","")] and int(qs["jcd"][0])==v and int(qs["rno"][0])==n and int(raw["venue"])==v and int(raw["race"])==n and raw["status"]=="confirmed" and cut<=stamp(raw["fetched_at"])
                if any(tab and tab[0] and norm(tab[0][0])=="返還" and any(norm(cell) for row in tab[1:] for cell in row) for tab in raw["tables"]):
                    coverage[d+":refund"]+=1;continue
                actual,y,_=payout(raw);actual="".join(map(str,actual))
            except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError) as exc:
                coverage[d+":"+type(exc).__name__]+=1;continue
            coverage[d+":matched"]+=1
            o=quotes(a.live/"live"/d,k,cut,at)
            if not o:coverage[d+":no_eligible_quote"]+=1
            rows.append(((d,v,n),q,I[actual],int(y),np.array([o[2][t] for t in T]) if o else None,0))
    return rows,dict(coverage)




def audit(rows,prices=False):
    if not rows:return {}
    assert len({r[0] for r in rows})==len(rows)
    q=np.stack([r[1] for r in rows])
    truth=np.array([r[2] for r in rows])
    yen=np.array([r[3] for r in rows])
    days=np.array([r[0][0] for r in rows])
    joint=[JOINT[j] for j in (q@MASK).argmax(1)]
    pool=np.stack([P12[z] for z in joint])
    axes=np.stack([P24[z[0]] for z in joint])
    axis_ok=(axes==truth[:,None]).any(1)
    ex_ok=(pool==truth[:,None]).any(1)
    def rank(score):
        return np.take_along_axis(pool,(-np.take_along_axis(score,pool,axis=1)).argsort(1,kind='stable'),axis=1)
    p=rank(q)
    first=p[:,0]
    def other(r):
        return np.where(r[:,0]==first,r[:,1],r[:,0])
    ids=np.arange(len(q))
    picks={'control':p[:,:2]}
    if prices:
        odds=np.stack([r[4] for r in rows])
        mix=rank(q*np.sqrt(odds))
        picks.update(mix=mix[:,:2],keep_first=np.column_stack((first,other(mix))),quarter=rank(q*odds**.25)[:,:2])
    else:
        free=(-q).argsort(1,kind='stable')
        outside=np.ones(q.shape,bool)
        outside[ids[:,None],axes]=False
        alt=np.where(outside,q,-1).argmax(1)
        picks.update(free=free[:,:2],open_second=np.column_stack((first,other(free))),
            hedge=np.column_stack((first,alt)),
            near_tie=np.column_stack((first,np.where(q[ids,alt]>=.90*q[ids,p[:,1]],alt,p[:,1]))))
    hit=(picks['control']==truth[:,None]).any(1)
    def part(mask):
        n=int(mask.sum())
        if not n:return None
        def amount(m):
            a=yen[m&mask]
            return [len(a),int(a.sum()),int(a.max(initial=0))]
        out={'n':n,'miss_axis':amount(~axis_ok),'miss_exclusion_after_axis':amount(axis_ok&~ex_ok),'miss_ranking':amount(ex_ok&~hit),'control_hit':amount(hit)}
        assert sum(x[0] for x in list(out.values())[1:])==n
        for key,z in picks.items():
            assert (z[:,0]!=z[:,1]).all()
            h=(z==truth[:,None]).any(1)
            pay=yen*h
            m=pay[mask]
            changed=(np.sort(z,axis=1)!=np.sort(picks['control'],axis=1)).any(1)
            out[key]=dict(hits=int(h[mask].sum()),hit_pct=round(100*h[mask].mean(),3),roi=round(m.mean()/2,3),profit=int(m.sum()-200*n),without_max=round((m.sum()-m.max())/n/2,3),changed=int(changed[mask].sum()),lost=amount(hit&~h),gained=amount(h&~hit))
        return out
    split='2026-10-01' if min(days)<'2026-12-09' else '2026-12-12'
    return dict(all=part(days!=''),early=part(days<split),later=part(days>=split),split=split)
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
    prior=[r for r in x if r[0][0]<'2026-12-13' or '%02d-%02d.json'%r[0][1:] in old]
    new=[r for r in x if r[0][0]=='2026-12-13' and '%02d-%02d.json'%r[0][1:] not in old and r[0][1:]!=(2,4)]
    priced=lambda group:[r for r in group if r[4] is not None]
    report=dict(version='1.3.0',sha=os.environ['GITHUB_SHA'],research_only=True,scope=scope,
        rules='Loss stages mutually exclusive. Vectors [count, total actual payout yen, largest actual payout yen]. 2 x 100 yen. Free top 2, open second outside constraints, hedge breaks axis, near tie requires 90% of second probability. keep_first fixes control top and uses best remaining mix. X20 historical replay through previous validation tree, delta excludes Toda 4R prospective snapshot. Previously seen dates; no promotion.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        coverage=dict(counts),x20_coverage=cov,G=audit(rows),G_price=audit(samples,True),X=audit(prior),X_price=audit(priced(prior),True),new=audit(new),new_price=audit(priced(new),True))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
