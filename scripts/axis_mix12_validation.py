"""v1.2.1 Fixed mix12 replication. No model selection or pooling."""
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
        if d!="2026-12-13":continue
        if not (folder/"x20_latest.json").is_file():
            coverage[d+":missing_x20_index"]+=1
            continue
        latest=read(folder/"x20_latest.json");assert latest["date"]==d
        for x in latest["races"]:
            if x.get("status")!="saved":continue
            coverage[d+":saved"]+=1;k=x["key"]
            if k+'.json' in old:continue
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
            if not o:coverage[d+":no_eligible_quote"]+=1;continue
            rows.append(((d,v,n),q,I[actual],int(y),np.array([o[2][t] for t in T]),int((cut-o[0]).total_seconds())))
    return rows,dict(coverage)



def measure(rows):
    if not rows:return {}
    assert len({r[0] for r in rows})==len(rows)
    q=np.stack([r[1] for r in rows])
    odds=np.stack([r[4] for r in rows])
    truth=np.array([r[2] for r in rows])
    yen=np.array([r[3] for r in rows])
    days=np.array([r[0][0] for r in rows])
    venues=np.array([r[0][1] for r in rows])
    pool=np.stack([P12[JOINT[j]] for j in (q@MASK).argmax(1)])
    data={}
    series=[]
    for name,score in [('prob',q),('mix',q*np.sqrt(odds))]:
        rank=np.take_along_axis(pool,(-np.take_along_axis(score,pool,axis=1)).argsort(1,kind='stable'),axis=1)
        h=(rank[:,:2]==truth[:,None]).any(1)
        cash=h*yen
        def stats(m):
            N=int(m.sum())
            if not N:return None
            y=cash[m]
            return dict(n=N,hits=int(h[m].sum()),hit_pct=round(h[m].mean()*100,3),roi=round(y.mean()/2,3),profit=int(y.sum())-N*200,without_max=round((y.sum()-y.max())/N/2,3))
        data[name]=dict(all=stats(venues>0),by_month={d:stats(np.char.startswith(days,d)) for d in sorted(set(x[:7] for x in days))},by_venue={str(v):stats(venues==v) for v in range(1,25)})
        series.append((h.astype(int),cash))
    if len(set(days))>=5:
        dh,dy=[b-a for a,b in zip(*series)]
        arr=np.array([[(days==d).sum(),dh[days==d].sum(),dy[days==d].sum()] for d in sorted(set(days))])
        n,h,y=arr[np.random.default_rng(1213).integers(0,len(arr),(4000,len(arr)))].sum(1).T
        data['paired_day_ci95_pp']=[np.quantile(z,[.025,.975]).tolist() for z in (100*h/n,y/(2*n))]
    return data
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
    fresh,cov=delta(a,old)
    report=dict(version='1.2.1',sha=os.environ['GITHUB_SHA'],research_only=True,scope=scope,
        rules='Fixed 2 x 100 yen. Max joint mass of 90 allowed sets; compare p and p*sqrt(odds). Historical G preclose quote gap [9,11) minutes, public planned cutoff or live fetch. X20 excludes every result file present at original snapshot. No pooled returns. Not an independent prospective evaluation.',
        inputs={str(path):subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for path in (a.pred,a.live)},
        coverage=dict(counts),historical=measure(samples),delta_coverage=cov,x20_delta=measure(fresh))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out','pred','live'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
