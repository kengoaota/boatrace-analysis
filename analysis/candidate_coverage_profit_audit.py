"""Compare candidate coverage and historical payouts on the same 9795 races.
No odds, payouts, or current results are used to select candidates."""
import itertools,json,sys,sqlite3,re,unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
xp,ep,dbpath=sys.argv[1:]
x=np.load(xp,allow_pickle=False);e=np.load(ep,allow_pickle=False)
keys=np.asarray(x['keys'],str);assert np.array_equal(keys,e['keys'])
n=len(keys);assert n==9795 and len(set(map(tuple,keys)))==n
days=keys[:,0];venues=keys[:,1].astype(int)
o=np.asarray(list(itertools.permutations(range(6),3)))
t=np.asarray(list(itertools.combinations(range(6),3)))
group=np.array([next(j for j,b in enumerate(t) if np.array_equal(np.sort(a),b)) for a in o])
mapping=np.eye(20)[group]
q=np.asarray(x['X20_60d_venue'],float);truth=x['truth'].astype(int);actual=o[truth];tf=group[truth]
assert q.shape==(n,120) and np.allclose(q.sum(1),1) and np.isfinite(q).all()
m=q@mapping;idx=np.arange(n)
payouts=defaultdict(set)
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for d,v,r,market,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN '2026-10-01' AND '2026-12-05' AND market IN ('3連単','３連単','3連複','３連複') AND yen>0"):
        a=tuple(int(k)-1 for k in re.findall('[1-6]',unicodedata.normalize('NFKC',str(c))))
        if len(a)!=3 or len(set(a))!=3:continue
        market=unicodedata.normalize('NFKC',market)
        if market=='3連複':a=tuple(sorted(a))
        payouts[(str(d),int(v),int(r),market)].add((a,int(y)))
paid=np.zeros((n,2),int);valid=np.zeros((n,2),bool)
for i,(d,v,r) in enumerate(keys):
    for j,(market,a) in enumerate([('3連単',tuple(actual[i])),('3連複',tuple(sorted(actual[i])))]):
        pp=payouts[(d,int(v),int(r),market)]
        if len(pp)==1:
            b,y=next(iter(pp))
            if a==b:paid[i,j]=y;valid[i,j]=True
# Every race remains in accuracy comparison. Never silently assume missing payout = zero.
assert valid.all(),f'Payout validation failed: {valid.sum(0).tolist()} of {n}'
choices={}
def add(name,mask,score,k,market):
    assert np.all(mask.sum(1)>=k)
    ranked=np.argsort(-np.where(mask,score,-np.inf),axis=1,kind='stable')[:,:k]
    h=(ranked==(truth if market==0 else tf)[:,None]).any(1)
    choices[name]=(h,k,market)
for k in (6,12,18,24):
    add(f'full_order_top{k}',np.ones_like(q,bool),q,k,0)
for k in (1,2,3,4):
    add(f'full_trio_top{k}',np.ones_like(m,bool),m,k,1)
for name in ('current_marginal','previous_best','window30_blend1.0_jointweight0.0'):
    ex=e[name].astype(int)
    assert ex.shape==(n,2) and (ex[:,0]!=ex[:,1]).all() and ex.min()>=0 and ex.max()<6
    mask=~(o[None,:,:,None]==ex[:,None,None,:]).any((2,3))
    mf=~(t[None,:,:,None]==ex[:,None,None,:]).any((2,3))
    assert np.all(mask.sum(1)==24) and np.all(mf.sum(1)==4)
    # Fixed pair chosen within four survivors by joint probability; also
    # compare choosing the most probable unordered triples directly.
    for k in (1,2,3,4):
        add(f'{name}_trio_top{k}',mf,m,k,1)
        ranked=np.argsort(-np.where(mf,m,-np.inf),axis=1,kind='stable')[:,:k]
        mt=(group[None,:,None]==ranked[:,None,:]).any(2)
        add(f'{name}_all_orders_of_top{k}_trios',mt,q,6*k,0)
        add(f'{name}_order_top{6*k}',mask,q,6*k,0)
    # 12 orders from two highest-probability triples share exactly two boats.
    top2=np.argsort(-np.where(mf,m,-np.inf),axis=1,kind='stable')[:,:2]
    assert np.all((t[top2[:,0],:,None]==t[top2[:,1],None,:]).any(2).sum(1)==2)
    # Original rule: two of the most likely ordered triple, ranked by joint inclusion.
    pairs=np.array(list(itertools.combinations(range(6),2)))
    map_pair=(o[:,:,None,None]==pairs[None,None,:,:]).any(1).all(2)
    pprob=q@map_pair
    original=o[q.argmax(1)]
    pm=(original[:,:,None,None]==pairs[None,None,:,:]).any(1).all(2)
    pm&=~(pairs[None,:,:,None]==ex[:,None,None,:]).any((2,3))
    # Some races have <2 survivors in original. Fallback is best surviving pair.
    fallback=~(pairs[None,:,:,None]==ex[:,None,None,:]).any((2,3))
    pm=np.where(pm.any(1)[:,None],pm,fallback)
    p=pairs[np.argmax(np.where(pm,pprob,-np.inf),axis=1)]
    om=mask&(o[None,:,:,None]==p[:,None,None,:]).any(2).all(2)
    fm=mf&(t[None,:,:,None]==p[:,None,None,:]).any(2).all(2)
    add(f'{name}_original_pair_12',om,q,12,0)
    add(f'{name}_original_pair_2',fm,m,2,1)
def stats(h,k,market,mask):
    nn=int(mask.sum());hit=h&mask;pay=int(paid[hit,market].sum());stake=100*k*nn
    return dict(n=nn,points=k,hits=int(hit.sum()),hit_pct=100*hit.sum()/nn if nn else None,stake=stake,paid=pay,profit=pay-stake,roi_pct=100*pay/stake if stake else None)
report={'n':n,'period':[min(days),max(days)],'research_only':True,'production_eligible':False,'payout_coverage':valid.sum(0).tolist(),'models':{},
'limitations':['Same repeatedly studied historical cohort, not independent prospective evidence','No payout or odds used for selection','All candidates weighted equally at virtual 100 yen','Latest exclusion model is retrospective and not live connected','Profit comparisons are exploratory; no claim of reliable future returns']}
for name,(h,k,market) in choices.items():
    report['models'][name]={'market':'3t' if market==0 else '3f','all':stats(h,k,market,np.ones(n,bool)),
      'monthly':{d:stats(h,k,market,np.char.startswith(days,d)) for d in sorted(set(v[:7] for v in days))},
      'venue':{str(v):stats(h,k,market,venues==v) for v in sorted(set(venues))}}
Path('candidate-coverage-profit-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
summary={**report,'models':{k:{x:y for x,y in v.items() if x!='venue'} for k,v in report['models'].items()}}
Path('candidate-coverage-profit-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps({k:v['all'] for k,v in report['models'].items()},ensure_ascii=False))
