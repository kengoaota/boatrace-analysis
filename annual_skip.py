"""Fixed, outcome-blind abstention trials on the saved 4-lane cohort."""
import collections as C,csv,gzip,io,json
from annual_order_trial import data,ROOT,DEST,ORDERS,CUT,top,signals
from annual_conditional import restore
from annual_four import TARGET,sha,dump
OUT=ROOT/'skip-v1'
INDEX={t:i for i,t in enumerate(ORDERS)}

def support(q,ts):
    return sum(q[INDEX[t]] for t in ts)

def rules(q,original,adjusted,threshold):
    low=support(q,original)<threshold
    disjoint=not set(original).intersection(adjusted)
    strong=sum(q[:20])>=.50
    return dict(baseline=True,support=not low,agreement=not disjoint,weak_one=not strong,
                two_warnings=sum([low,disjoint,strong])<2)

def summarize(rows):
    n=len(rows);stake=n*200
    paid=sum(w for day,w in rows)
    days=C.Counter()
    for day,w in rows:days[day]+=w-200
    balance=peak=dd=0
    for day in sorted(days):
        balance+=days[day];peak=max(peak,balance);dd=max(dd,peak-balance)
    wins=sorted([w for d,w in rows if w],reverse=True)
    return dict(n=n,stake=stake,paid=paid,profit=paid-stake,hits=len(wins),
                high=sum(w>=10000 for w in wins),roi=round(100*paid/stake,2) if n else None,
                stress3=round(100*(paid-sum(wins[:3]))/stake,2) if n else None,
                daily_drawdown=dd,days=len(days))

def compare(rows,name,field):
    yes=[(r['day'],r[field]) for r in rows if r['keep'][name]]
    no=[(r['day'],r[field]) for r in rows if not r['keep'][name]]
    base=summarize(yes+no);kept=summarize(yes);skipped=summarize(no)
    delta=kept['profit']-base['profit']
    assert delta==skipped['stake']-skipped['paid']
    return dict(kept=kept,skipped=skipped,gain=delta)

def test():
    q=[1/120]*120
    assert rules(q,['123','124'],['125','134'],.03)['two_warnings']==False
    assert rules(q,['123','124'],['125','124'],.03)['two_warnings']
    assert rules(q,['123','124'],['125','124'],2/120)['support']
    assert summarize([('a',0),('b',800),('c',0)])['daily_drawdown']==200

def run():
    test()
    OUT.mkdir(parents=True,exist_ok=True)
    old=(TARGET/'audit.json.gz').read_bytes()
    assert sha(old)==json.loads((TARGET/'summary.json').read_text())['sha']
    selected={(r['day'],r['venue'],r['race']):r for r in json.loads(gzip.decompress(old)) if r['chosen']}
    config=json.loads((DEST/'models.json').read_text())
    normal,tail=[restore(v) for v in config['models'][:2]]
    raw=json.loads((ROOT/'manifest.json').read_text())
    calibration=[];rows=[];threshold=None
    for key,x,t,y in data(raw):
        day,v,n=key
        if day<CUT:
            q=normal.dist(x)
            if signals(q)[3]>=config['thresholds'][3]:
                calibration.append(support(q,top(tail.dist(x))))
            continue
        if key not in selected:continue
        if threshold is None:
            threshold=sorted(calibration)[len(calibration)//5]
        r=selected[key];q=normal.dist(x)
        a,b=r['original'],r['adjusted']
        keep=rules(q,a,b,threshold)
        assert len(set(a))==len(set(b))==2 and t==r['actual']
        assert r['win']==(y if t in a else 0) and r['new_win']==(y if t in b else 0)
        rows.append(dict(day=day,venue=v,race=n,keep=keep,support=support(q,a),one=sum(q[:20]),
                         common=len(set(a)&set(b)),old=r['win'],new=r['new_win']))
    assert len(rows)==len(selected)==1157
    result=dict(policy='skip-v1',threshold=threshold,train_n=len(calibration),primary='support',
                research_only=True,production_eligible=False,retrospective=True,source=sha(old),tests={})
    for field in ('old','new'):
        d=result['tests'][field]={}
        for name in rows[0]['keep']:
            c=compare(rows,name,field)
            c['monthly']={m:compare([r for r in rows if r['day'][:7]==m],name,field) for m in sorted(set(r['day'][:7] for r in rows))}
            c['venue_excluded_gain']={v:compare([r for r in rows if r['venue']!=v],name,field)['gain'] for v in range(1,25)}
            d[name]=c
        assert d['baseline']['kept']['paid']==(329220 if field=='old' else 328310)
    dump(OUT/'summary.json',result)
    (OUT/'audit.json.gz').write_bytes(gzip.compress(json.dumps(rows,sort_keys=True).encode(),mtime=0))
if __name__=='__main__':run()
