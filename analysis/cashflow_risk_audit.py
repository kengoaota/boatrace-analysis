"""Descriptive cash-flow risk audit. No training, selection, or new forecasts."""
import json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np
from annual_order_audit import ORD,TRIOS
z=np.load('frozen/independent-market-probabilities.npz',allow_pickle=False)
k=np.load('conditional/conditional-order-probabilities.npz',allow_pickle=False)
l=np.load('technique/winning-technique-probabilities.npz',allow_pickle=False)
keys=[(d,int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
assert all(np.array_equal(z[f],a[f]) for a in (k,l) for f in ('keys','truth3t','truth3f'))
ledger=json.loads(Path('ledger/independent-shadow-ledger.json').read_text())
ix={(r['day'],int(r['venue']),int(r['race'])):r for r in ledger}
assert len(ix)==len(ledger)==len(keys) and set(ix)==set(keys)
days=np.array([a[0] for a in keys]);hold=days>='2026-10-01'
assert hold.sum()==9795 and days.max()=='2026-12-06'
truth={m:z['truth'+m] for m in ('3t','3f')}
settled={}
with sqlite3.connect('file:boatrace_master.sqlite?mode=ro',uri=True) as db:
    for m,aliases in {'3t':('3連単','３連単'),'3f':('3連複','３連複')}.items():
        a=defaultdict(set)
        for day,v,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[day,v,r].add((nums if m=='3t' else tuple(sorted(nums)),int(yen)))
        orders=ORD if m=='3t' else np.array(TRIOS)
        assert all(len(a[key])==1 and next(iter(a[key]))[0]==tuple(orders[truth[m][i]]) for i,key in enumerate(keys))
        settled[m]=np.array([next(iter(a[key]))[1] for key in keys],dtype=np.int64)
def daily_drawdown(net):
    c=np.r_[0,np.cumsum(net)]
    return int((np.maximum.accumulate(c)-c).max())
assert daily_drawdown([-100,200,-300,40])==300
assert daily_drawdown([1,2,3])==0
def audit(h,mask):
    p=settled['3t']*h[:,0]+settled['3f']*h[:,1]
    n=int(mask.sum()); paid=int(p[mask].sum());stake=200*n
    ds=[]
    for day in sorted(set(days[mask])):
        a=mask&(days==day);money=int(p[a].sum());cost=200*int(a.sum())
        ds.append(dict(day=day,n=int(a.sum()),stake=cost,paid=money,profit=money-cost))
    net=np.array([a['profit'] for a in ds])
    pos=np.sort(p[mask])[::-1]; count=int(h[mask].sum())
    monthly={}
    for month in sorted(set(x['day'][:7] for x in ds)):
        a=[x for x in ds if x['day'].startswith(month)]
        s=sum(x['stake'] for x in a);r=sum(x['paid'] for x in a)
        monthly[month]=dict(n=sum(x['n'] for x in a),stake=s,paid=r,profit=r-s,roi=round(100*r/s,3))
    return dict(n=n,stake=stake,paid=paid,profit=paid-stake,roi=round(100*paid/stake,3),
      hits=count,mean_paid_per_hit=round(paid/count,2) if count else None,
      daily_max_drawdown=daily_drawdown(net),positive_days=int((net>0).sum()),negative_days=int((net<0).sum()),flat_days=int((net==0).sum()),
      days=len(ds),worst_day=min(ds,key=lambda a:a['profit']),best_day=max(ds,key=lambda a:a['profit']),
      top_1_race_share_pct=round(100*float(pos[:1].sum())/paid,3) if paid else None,
      top_10_race_share_pct=round(100*float(pos[:10].sum())/paid,3) if paid else None,
      daily_profit_std=round(float(net.std(ddof=0)),2),monthly=monthly,daily=ds)
out={}
expected={'A_current14':1610110,'C_exhibition':1595930,'D_equipment':1601410,'E_venue':1590100,'K_conditional':1636800,'L_technique':1623220}
for m in expected:
    if m in ('K_conditional','L_technique'):
        a,fields=(k,('q3t','q3f')) if m=='K_conditional' else (l,('3t','3f'))
        h=np.column_stack([a[f].argmax(axis=1)==truth[t] for f,t in zip(fields,('3t','3f'))])
    else:
        h=np.array([ix[key]['hits'][m] for key in keys],dtype=bool)
        assert np.array_equal(settled['3t']*h[:,0]+settled['3f']*h[:,1],np.array([ix[key]['paid'][m] for key in keys]))
    a=audit(h,hold)
    assert a['paid']==expected[m],(m,a['paid'],expected[m])
    out[m]=a
result=dict(period=['2026-10-01','2026-12-06'],cohort_n=int(hold.sum()),models=out,
    limitations=['fixed historical forecasts, no optimization or new combinations','virtual fixed 100 yen per market per race','common complete cohort, not all scheduled races','drawdown measured at daily close only; no intraday time ordering','payout concentration is retrospective descriptive, not a selection feature','previously explored period; no prospective validation or production change'])
Path('cashflow-risk-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({**result,'models':{m:{k:v for k,v in a.items() if k!='daily'} for m,a in out.items()}},ensure_ascii=False))
