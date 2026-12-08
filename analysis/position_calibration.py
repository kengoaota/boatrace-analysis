"""Research only: rolling position calibration and diagnostics, no odds in fit."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from annual_order_audit import ORD,TRIOS

prob,dbpath=sys.argv[1:]
z=np.load(prob,allow_pickle=False)
keys=[(d,int(v),int(r)) for d,v,r in z['keys']]
lookup={k:i for i,k in enumerate(keys)}
assert len(keys)==len(lookup)==24078
markets={'tierce':('3t','od3','3連単_',ORD,'odds3t'),'trio':('3f','od1','3連複_',np.asarray(TRIOS),'odds3f')}
truth={'tierce':z['truth3t'],'trio':z['truth3f']}
payouts={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for m,aliases in [('tierce',('3連単','３連単')),('trio',('3連複','３連複'))]:
        a=defaultdict(set)
        for day,v,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            k=(day,v,r)
            if k not in lookup:continue
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[k].add((nums if m=='tierce' else tuple(sorted(nums)),int(yen)))
        orders=markets[m][3]
        assert all(len(a[k])==1 and next(iter(a[k]))[0]==tuple(orders[truth[m][i]]) for i,k in enumerate(keys))
        payouts[m]=np.array([next(iter(a[k]))[1] for k in keys])

orders=np.asarray(ORD,dtype=int)
assert orders.shape==(120,3) and set(orders.flatten())==set(range(6))
t=truth['tierce'].astype(int);pay=payouts['tierce']
dates=np.array([k[0] for k in keys])
venues=np.array([k[1] for k in keys])
# Position-specific centered lane effects. Regularize all offsets and temperature.
features=np.stack([(orders[:,p]==l).astype(float) for p in range(3) for l in range(6)],axis=1)
def transform(logq,theta,mode):
    if mode=='temperature':
        raw=np.exp(theta[0])*logq
    else:
        raw=np.exp(theta[0])*logq+(features@theta[1:])[None,:]
    return raw-logsumexp(raw,axis=1,keepdims=True)
def fit(logq,labels,mode):
    dim=1 if mode=='temperature' else 19
    def objective(x):
        logp=transform(logq,x,mode)
        p=np.exp(logp); diff=p.copy();diff[np.arange(len(labels)),labels]-=1
        grad=[float(np.sum(diff*logq)/len(labels)*np.exp(x[0]))]
        if dim>1:grad.extend((diff.sum(axis=0)@features/len(labels)).tolist())
        # fixed regularization, no selection on evaluation returns
        penalty=.01
        return float(-logp[np.arange(len(labels)),labels].mean()+penalty*np.dot(x,x)),np.asarray(grad)+2*penalty*x
    bounds=[(-1.5,1.5)]+[(-2.,2.)]*(dim-1)
    result=minimize(objective,np.zeros(dim),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':100})
    if not result.success:raise RuntimeError(str(result.message))
    return result.x

def evaluate(logp,labels,pay):
    p=np.exp(logp);n=len(labels);pick=p.argmax(axis=1);actual=orders[labels];chosen=orders[pick]
    hit=pick==labels;paid=np.where(hit,pay,0)
    lane_probs=np.stack([p@((orders[:,j,None]==np.arange(6)).astype(float)) for j in range(3)],axis=1)
    actual_oh=(actual[:,:,None]==np.arange(6)).astype(float)
    # Marginal position argmax is diagnostic only: independent picks can repeat a lane.
    return dict(n=n,nll=float(-logp[np.arange(n),labels].mean()),brier=float((p*p).sum(axis=1).mean()-2*p[np.arange(n),labels].mean()+1),
      position_marginal_brier=(np.square(lane_probs-actual_oh).sum(axis=2).mean(axis=0)).tolist(),
      position_marginal_top1_pct=(100*(lane_probs.argmax(axis=2)==actual).mean(axis=0)).tolist(),
      selected_order_position_hit_pct=(100*(chosen==actual).mean(axis=0)).tolist(),
      actual_lane1_pct=float(100*(actual[:,0]==0).mean()),predicted_lane1_pct=float(100*(chosen[:,0]==0).mean()),
      mean_probability_lane1=float(100*lane_probs[:,0,0].mean()),
      hit_pct=float(100*hit.mean()),paid=int(paid.sum()),profit=int(paid.sum()-100*n),roi=float(paid.mean()),
      first_correct_second_wrong_pct=float(100*((chosen[:,0]==actual[:,0])&(chosen[:,1]!=actual[:,1])).mean()),
      first_second_correct_third_wrong_pct=float(100*((chosen[:,:2]==actual[:,:2]).all(axis=1)&(chosen[:,2]!=actual[:,2])).mean()))
# July is the initial calibration period. Aug-Dec is tested month by month.
months=sorted(set(x[:7] for x in dates));test_months=months[1:]
report={'research_only':True,'cohort':len(keys),'initial_calibration_month':months[0],'evaluation_months':test_months,
 'policy':'fit prior months only; temperature and position-lane correction fixed in advance; no odds or payout in fit',
 'limitations':['Frozen probability model fit Jan-Jun; historical exhibition timestamps not proven for every race','Repeated historical research, not prospective validation','July is calibration only; all eligible Aug-Dec races used for every method','No artificial adjustment of picks to equalize historical lane frequency'],
 'models':{}}
for field in z.files:
    if not field.startswith('t_'):continue
    q=z[field].astype(float)
    assert q.shape==(len(keys),120) and np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1,atol=1e-5)
    logq=np.log(np.maximum(q,1e-15));logq-=logsumexp(logq,axis=1,keepdims=True)
    out={mode:np.full_like(logq,np.nan) for mode in ('raw','temperature','position_lane')}
    detail={}
    for month in test_months:
        train=dates<month+'-01';test=np.char.startswith(dates,month)
        assert train.any() and test.any() and max(dates[train])<min(dates[test])
        out['raw'][test]=logq[test]
        row={'train_n':int(train.sum()),'train_through':str(max(dates[train])),'test_n':int(test.sum()),'raw':evaluate(logq[test],t[test],pay[test])}
        for mode in ('temperature','position_lane'):
            theta=fit(logq[train],t[train],mode)
            out[mode][test]=transform(logq[test],theta,mode)
            row[mode]=evaluate(out[mode][test],t[test],pay[test])
            row[mode]['params']=theta.tolist()
        detail[month]=row
    mask=dates>=test_months[0]+'-01'
    assert all(np.isfinite(a[mask]).all() for a in out.values())
    summary={mode:evaluate(a[mask],t[mask],pay[mask]) for mode,a in out.items()}
    # paired position and joint accuracy comparisons, same cohort
    report['models'][field[2:]]={'summary':summary,'monthly':detail,'venue':{str(v):{mode:evaluate(a[mask&(venues==v)],t[mask&(venues==v)],pay[mask&(venues==v)]) for mode,a in out.items()} for v in sorted(set(venues[mask]))}}
path=Path('position-calibration-report.json');path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({'evaluation_months':test_months,'models':{k:v['summary'] for k,v in report['models'].items()}},ensure_ascii=False))
