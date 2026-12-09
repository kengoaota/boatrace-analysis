"""Evaluate predefined exclusion methods on a fixed historical cohort.
Use verified refund evidence only; keep incomplete cases visible."""
import argparse,collections,gzip,itertools,json,math,sqlite3,unicodedata
from pathlib import Path
import numpy as np
def main(a):
    z=np.load(a.consensus,allow_pickle=False);b=np.load(a.independent,allow_pickle=False)
    assert np.array_equal(z['keys'],b['keys'])
    keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
    sets=list(itertools.combinations(range(1,7),3));orders=list(itertools.permutations(range(1,7),3));pairs=list(itertools.combinations(range(1,7),2))
    q=z['venue_calibrated_mean'].astype(float);assert q.shape==(len(keys),20) and np.allclose(q.sum(1),1,atol=1e-6)
    actual=np.array(orders)[b['truth3t'].astype(int)]
    assert np.array_equal(np.array([tuple(sorted(set(range(1,7))-set(x))) for x in actual]),np.array(sets)[z['truth'].astype(int)])
    marg=q@np.array([[int(l in s) for l in range(1,7)] for s in sets])
    joint=q@np.array([[int(set(p)<=set(s)) for p in pairs] for s in sets])
    prior=json.loads(a.prior.read_text())
    with gzip.open(a.prior_rows,'rt',encoding='utf8') as f:normal={ (r['day'],r['venue'],r['race']):r for r in json.load(f)}
    special={tuple(r['key']):r for r in map(json.loads,a.evidence.read_text().splitlines()) if r.get('official_settlement')}
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True)
    payouts=collections.defaultdict(lambda:collections.defaultdict(set))
    for d,v,r,m,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN '2026-10-01' AND '2026-12-09' AND market IN ('3連単','３連単','3連複','３連複') AND yen>0"):
        m=unicodedata.normalize('NFKC',m);s=unicodedata.normalize('NFKC',c).replace('=','-').split('-')
        if len(s)==3 and all(len(x)==1 and x in '123456' for x in s):
            o=tuple(map(int,s));payouts[d,v,r][m].add((o if m=='3連単' else tuple(sorted(o)),int(y)))
    rows=[];unresolved=[]
    for i,k in enumerate(keys):
        if k[0]<'2026-10-01':continue
        truth=tuple(map(int,actual[i]));p=payouts[k]
        if len(p['3連単'])!=1 or len(p['3連複'])!=1:unresolved.append([*k,'payout missing or ambiguous']);continue
        o,y=next(iter(p['3連単']));f,w=next(iter(p['3連複']))
        if o!=truth or f!=tuple(sorted(truth)):unresolved.append([*k,'payout truth mismatch']);continue
        if k in normal:refund=set()
        elif k in special:
            s=special[k]['official_settlement'];refund=set(s['refund_lanes'])
            if tuple(s['actual'])!=truth or s['payout3t']!=y or s['payout3f']!=w or refund.intersection(truth):unresolved.append([*k,'official settlement mismatch']);continue
        else:unresolved.append([*k,'refund evidence unavailable']);continue
        ranked=sorted(range(1,7),key=lambda l:(-marg[i,l-1],l));first=ranked[0]
        choices={'marginal_top2':tuple(ranked[:2]),'fixed_first_joint_second':pairs[max((j for j,p in enumerate(pairs) if first in p),key=lambda j:(joint[i,j],-j))],'joint_pair':pairs[int(joint[i].argmax())]}
        for model,ex in choices.items():
            rem=sorted(set(range(1,7))-set(ex));hit=not set(ex).intersection(truth)
            t=list(itertools.permutations(rem,3));f=list(itertools.combinations(rem,3))
            rt=100*sum(bool(refund.intersection(x)) for x in t);rf=100*sum(bool(refund.intersection(x)) for x in f)
            rows.append(dict(day=k[0],venue=k[1],race=k[2],model=model,hit=hit,excluded=list(ex),paid3t=(y if hit else 0)+rt,paid3f=(w if hit else 0)+rf,refund3t=rt,refund3f=rf))
    def met(xs):
        n=len(xs);d={'n':n,'hits':sum(x['hit'] for x in xs),'hit_pct':100*sum(x['hit'] for x in xs)/n if n else None}
        for m,s in [('3t',2400),('3f',400)]:
            p=sum(x['paid'+m] for x in xs);d[m]=dict(stake=s*n,paid=p,refund=sum(x['refund'+m] for x in xs),profit=p-s*n,roi=100*p/(s*n) if n else None)
        return d
    names=('marginal_top2','fixed_first_joint_second','joint_pair')
    assert len(rows)%3==0 and len(rows)//3+len(unresolved)==prior['test_n']
    report={'research_only':True,'retrospective':True,'target_n':prior['test_n'],'verified_n':len(rows)//3,'recovered_special_n':len(rows)//3-len(normal),'unresolved':unresolved,'models':{m:met([x for x in rows if x['model']==m]) for m in names},'limitations':['Predefined alternatives; not selected on evaluation returns','Same historical cohort as prior analysis, not new prospective validation','Unresolved refund evidence excluded from all compared methods equally; no invented results']}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'exclusion-comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with gzip.open(a.out/'exclusion-comparison-rows.json.gz','wt',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False,separators=(',',':'))
    print(json.dumps({k:v for k,v in report.items() if k!='unresolved'},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('consensus','independent','db','prior','prior_rows','evidence','out'):p.add_argument('--'+k.replace('_','-'),dest=k,type=Path,required=True)
    main(p.parse_args())
