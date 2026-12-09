"""Earlier-season chronological reference research, not the frozen December X20.
Each fit uses strictly earlier calendar months; January is an untrained warm-up.
No odds, no actual wagers, no production writes."""
import argparse,collections,gzip,itertools,json,sqlite3,sys,unicodedata
from pathlib import Path
import numpy as np

def main(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from annual_order_audit import data,fit,ORD
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True)
    keys,x,y,paid,coverage=data(db)
    days=np.array([k[0] for k in keys]);months=np.array([s[:7] for s in days]);assert len(set(keys))==len(keys)
    paid_f=collections.defaultdict(set)
    finishes=collections.defaultdict(set)
    for d,v,r,c,p in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day BETWEEN '2026-01-01' AND '2026-09-30' AND market IN ('3連複','３連複') AND yen>0"):
        parts=unicodedata.normalize('NFKC',c).replace('=','-').split('-')
        if len(parts)==3 and all(len(s)==1 and s in '123456' for s in parts) and len(set(parts))==3:
            paid_f[d,v,r].add((tuple(sorted(int(s)-1 for s in parts)),int(p)))
    for d,v,r,l,f in db.execute("SELECT DISTINCT day,venue,race,lane,finish FROM finishes WHERE day BETWEEN '2026-01-01' AND '2026-09-30'"):
        finishes[d,v,r].add((l,f))
    db.close()
    # The original audit data builder contains only complete entries and unique official trifecta results.
    # Normal settlement is a scoring gate, never a model feature.
    valid=np.array([len(finishes[k])==6 and {l for l,f in finishes[k]}==set(range(1,7)) and {f for l,f in finishes[k]}==set(range(1,7)) and len(paid_f[k])==1 and next(iter(paid_f[k]))[0]==tuple(sorted(y[i])) for i,k in enumerate(keys)],bool)
    order=np.asarray(ORD,dtype=int);assert order.shape==(120,3)
    missing=~(order[:,:,None]==np.arange(6)).any(1);pairs=list(itertools.combinations(range(6),2))
    pair_event=np.array([missing[:,i]&missing[:,j] for i,j in pairs]).T
    def prob(features,weights):
        z=np.exp(np.clip(np.stack([features@w for w in weights],axis=1),-30,30));i,j,k=order.T
        q=z[:,0,i]/z[:,0].sum(1)[:,None]
        q*=z[:,1,j]/(z[:,1].sum(1)[:,None]-z[:,1,i])
        q*=z[:,2,k]/(z[:,2].sum(1)[:,None]-z[:,2,i]-z[:,2,j])
        assert np.isfinite(q).all() and np.allclose(q.sum(1),1)
        return q
    rows=[];periods=[]
    for m in sorted(set(months[months<'2026-10'])):
        ix=np.flatnonzero(months==m);train=days<m+'-01';n=int(train.sum())
        if n<1000:
            periods.append({'month':m,'training_n':n,'target_n':len(ix),'status':'warmup_no_prior_training','eligible_n':int(valid[ix].sum())})
            continue
        assert days[train].max()<days[ix].min()
        weights=[fit(x[train],y[train],j) for j in range(3)]
        q=prob(x[ix],weights);marg=q@missing.astype(float);joint=q@pair_event.astype(float)
        periods.append({'month':m,'training_n':n,'train_through':str(days[train].max()),'target_n':len(ix),'eligible_n':int(valid[ix].sum()),'status':'walk_forward'})
        for j,i in enumerate(ix):
            if not valid[i]:continue
            truth=set(map(int,y[i]));k=keys[i]
            ranking=sorted(range(6),key=lambda l:(-marg[j,l],l))
            exs={'marginal_top2':ranking[:2],'joint_pair':pairs[int(joint[j].argmax())]}
            for name,ex in exs.items():
                h=not truth.intersection(ex)
                rows.append(dict(day=k[0],venue=k[1],race=k[2],model=name,excluded=[int(l)+1 for l in ex],hit=h,paid3t=int(paid[i]) if h else 0,paid3f=next(iter(paid_f[k]))[1] if h else 0))
    def met(rr):
        n=len(rr);h=sum(r['hit'] for r in rr);out={'n':n,'hits':h,'hit_pct':100*h/n if n else None}
        for m,s in [('3t',2400),('3f',400)]:
            p=sum(r['paid'+m] for r in rr);out[m]={'stake':s*n,'paid':p,'profit':p-s*n,'roi':100*p/(s*n) if n else None}
        return out
    names=('marginal_top2','joint_pair')
    report={'research_only':True,'retrospective':True,'model':'early-season-entry-only-chronological-reference','scope':['2026-01-01','2026-09-30'],'periods':periods,'models':{name:{'all':met([r for r in rows if r['model']==name]),'monthly':{m:met([r for r in rows if r['model']==name and r['day'].startswith(m)]) for m in sorted(set(r['day'][:7] for r in rows))}} for name in names},'limitations':['Not a replay of the December frozen X20; its training state was unavailable in early season','January is warm-up because no prior training data was established','Training uses official entry features and earlier results only; no odds or exhibition timestamp assumption','Scoring excludes nonstandard cases without refund evidence; counts are reported','Research only; no model promoted']}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'early-season.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with gzip.open(a.out/'early-season-rows.json.gz','wt',encoding='utf8') as f:json.dump(rows,f,ensure_ascii=False,separators=(',',':'))
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','db','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
