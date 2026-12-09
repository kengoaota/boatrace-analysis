"""Reuse frozen chronological consensus predictions for historical X20 baskets."""
import argparse,collections,itertools,json,sqlite3,unicodedata
from pathlib import Path
import numpy as np
def main(a):
    z=np.load(a.consensus,allow_pickle=False);base=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z['keys'],base['keys'])
    q=z['venue_calibrated_mean'].astype(float);keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
    assert len(set(keys))==len(keys) and q.shape==(len(keys),20) and np.allclose(q.sum(1),1,atol=1e-6) and (q>=0).all()
    sets=np.array(list(itertools.combinations(range(1,7),3)))
    order=np.array(list(itertools.permutations(range(1,7),3)))
    truth=order[base['truth3t'].astype(int)]
    assert np.array_equal(np.array([tuple(sorted(set(range(1,7))-set(x))) for x in truth]),sets[z['truth'].astype(int)])
    absent=q@np.array([[int(l in s) for l in range(1,7)] for s in sets])
    test=[i for i,k in enumerate(keys) if '2026-10-01'<=k[0]<='2026-12-09']
    assert len(test)==9795
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True)
    wins=collections.defaultdict(lambda:collections.defaultdict(set))
    for d,v,r,m,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN '2026-10-01' AND '2026-12-09' AND market IN ('3連単','３連単','3連複','３連複') AND yen>0"):
        m=unicodedata.normalize('NFKC',m);p=unicodedata.normalize('NFKC',c).replace('=','-').split('-')
        if len(p)==3 and all(len(x)==1 and x in '123456' for x in p):
            o=tuple(map(int,p));wins[d,v,r][m].add((o if m=='3連単' else tuple(sorted(o)),int(y)))
    finishes=collections.defaultdict(set)
    for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-10-01' AND '2026-12-09'"):
        finishes[d,v,r].add((l,f))
    rows=[];missing=[]
    for i in test:
        k=keys[i];p=wins[k];act=tuple(map(int,truth[i]))
        if len(p['3連単'])!=1 or len(p['3連複'])!=1:missing.append([*k,'payout missing or nonstandard']);continue
        o,y=next(iter(p['3連単']));f,zp=next(iter(p['3連複']))
        if o!=act or f!=tuple(sorted(act)):missing.append([*k,'archive truth mismatch']);continue
        fs=finishes[k]
        if len(fs)!=6 or {l for l,f in fs}!=set(range(1,7)) or {f for l,f in fs}!=set(range(1,7)):
            missing.append([*k,'not six normal finishers; refund evidence unavailable']);continue
        ex=sorted(range(1,7),key=lambda l:(-absent[i,l-1],l))[:2]
        h1,h2=[l not in act for l in ex];hit=h1 and h2
        rows.append(dict(day=k[0],venue=k[1],race=k[2],excluded=ex,probabilities=[float(absent[i,l-1]) for l in ex],actual=''.join(map(str,act)),first_hit=h1,second_hit=h2,hit=hit,paid3t=y if hit else 0,paid3f=zp if hit else 0))
    def met(xs):
        n=len(xs);out=dict(n=n,hits=sum(x['hit'] for x in xs),first=sum(x['first_hit'] for x in xs),second=sum(x['second_hit'] for x in xs))
        for m,stake in [('3t',2400),('3f',400)]:
            p=sum(x['paid'+m] for x in xs);s=n*stake;out[m]=dict(stake=s,paid=p,profit=p-s,roi=100*p/s if s else None)
        return out
    report=dict(research_only=True,retrospective=True,archive_n=len(keys),test_n=len(test),test_range=[keys[test[0]][0],keys[test[-1]][0]],overall=met(rows),monthly={m:met([x for x in rows if x['day'].startswith(m)]) for m in sorted({x['day'][:7] for x in rows})},venue={str(v):met([x for x in rows if x['venue']==v]) for v in sorted({x['venue'] for x in rows})},unresolved=missing,limitations=['September-calibrated probabilities may not be used for January–September forward testing','Previously examined retrospective cohort, not an untouched prospective evaluation','Only normal six-finisher races with verified official payouts; nonstandard cases are separately reported, not treated as losses','No odds used for exclusion'])
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'annual-x20-replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    import gzip
    with gzip.open(a.out/'annual-x20-rows.json.gz','wt',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False,separators=(',',':'))
    print(json.dumps({k:v for k,v in report.items() if k not in ('unresolved','monthly','venue')},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('consensus','independent','db','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
