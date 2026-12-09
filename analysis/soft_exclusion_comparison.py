"""Research-only soft exclusion, consensus and position-specific comparison."""
import sys
from pathlib import Path
assert len(sys.argv)==5
frozen=sys.argv.pop()
p=Path(__file__).with_name('candidate_coverage_profit_audit.py')
src=p.read_text()
anchor='for k in (6,12,18,24):'
assert src.count(anchor)==1
exec(compile(src.split(anchor)[0],str(p),'exec'),globals())
z=np.load(frozen,allow_pickle=False)
lookup={tuple(k):i for i,k in enumerate(np.asarray(z['keys'],str))}
ix=np.array([lookup[tuple(k)] for k in keys])
assert np.array_equal(z['truth3t'][ix],truth)
names=sorted(k for k in z.files if k.startswith('t_'))
assert len(names)==8
preds=np.stack([z[k][ix] for k in names],axis=1).astype(float)
assert preds.shape==(n,8,120) and np.allclose(preds.sum(2),1)
lane=(o[:,:,None]==np.arange(6)).any(1)
ex=e['window30_blend1.0_jointweight0.0'].astype(int)
assert ex.shape==(n,2)
bad1=lane[:,ex[:,0]].T;bad2=lane[:,ex[:,1]].T
allmask=np.ones_like(q,bool)
# Every model ranks exactly the same number of candidates per race.
scores={}
scores['full']=q
scores['hard1']=np.where(bad1,0,q)
scores['hard2']=np.where(bad1|bad2,0,q)
for factor in (.25,.5,.75):
    scores[f'hard1_soft2_{factor}']=np.where(bad1,0,q)*np.where(bad2,factor,1.)
    scores[f'softboth_{factor}']=q*np.where(bad1,factor,1.)*np.where(bad2,factor,1.)
# Eight frozen model top picks supply agreement, rather than counting
# correlated live variants as independent evidence.
votes=lane[preds.argmax(2)].mean(1)
consensus=(votes@lane.T)/3
avg=preds.mean(1)
for weight in (.25,.5,.75):
    scores[f'probability_ensemble_{weight}']=(1-weight)*q+weight*avg
    scores[f'vote_bonus_{weight}']=q*(1+weight*consensus)
# Keep excluded boat if other models often include it.
scores['consensus_soft_exclusion']=q*np.where(bad1,.25+.75*votes[idx,ex[:,0],None],1)*np.where(bad2,.25+.75*votes[idx,ex[:,1],None],1)
# Exclude the least likely boat for each finishing position separately.
pos=np.stack([q@(o[:,j,None]==np.arange(6)) for j in range(3)],axis=1)
exclude_pos=pos.argmin(2)
badpos=(o[None,:,:]==exclude_pos[:,None,:]).sum(2)
scores['position_hard']=np.where(badpos,0,q)
scores['position_soft']=q*.5**badpos
for name,score in scores.items():
    assert np.isfinite(score).all() and (score>=0).all() and (score.sum(1)>0).all()
    for k in (6,12,18,24):
        assert np.all((score>0).sum(1)>=k)
        add(f'{name}_3t_{k}',score>0,score,k,0)
    mf=score@mapping
    for k in (1,2,3,4):
        assert np.all((mf>0).sum(1)>=k)
        add(f'{name}_3f_{k}',mf>0,mf,k,1)
# Strictly chronological selection using only past observed returns/hits.
# Constant point count, no race omission, first 14 days use full reference.
base_names=list(choices)
dt=days.astype('datetime64[D]')
for market,ks in [(0,(6,12,18,24)),(1,(1,2,3,4))]:
    for k in ks:
        ns=[name for name in base_names if choices[name][1:]==(k,market)]
        h=np.stack([choices[name][0] for name in ns],axis=1)
        base=ns.index(f'full_{"3t" if market==0 else "3f"}_{k}')
        for objective in ('hit','payout'):
            utility=h.astype(float) if objective=='hit' else h*paid[:,market,None]/(100*k)
            for mode in ('global','venue'):
                selected=np.full(n,base,int)
                for d in np.unique(dt):
                    old=(dt<d)&(dt>=d-np.timedelta64(30,'D'))
                    if old.sum()<1500:continue
                    national=utility[old].mean(0)
                    today=dt==d
                    if mode=='global':selected[today]=national.argmax()
                    else:
                        for v in np.unique(venues[today]):
                            a=old&(venues==v)
                            score=(utility[a].sum(0)+300*national)/(a.sum()+300)
                            selected[today&(venues==v)]=score.argmax()
                choices[f'rolling_{mode}_{objective}_{"3t" if market==0 else "3f"}_{k}']=(h[idx,selected],k,market)
# Use the previous payout/report implementation without refitting anything.
tail=src[src.index('def stats(h,k,market,mask):'):]
tail=tail.replace('candidate-coverage-profit','soft-exclusion-comparison')
tail=tail.replace("'No payout or odds used for selection'","'Static rankings do not use odds or payouts; rolling payout variants use strictly prior-date realized payouts only'")
tail=tail.replace("'Latest exclusion model is retrospective and not live connected'","'Consensus uses eight frozen forecast families, not every correlated live variant; latest exclusion model is retrospective and not live connected'")
exec(compile(tail,str(p),'exec'),globals())
