"""Challenge the 15-minute tail calibration by venue, training freeze and availability."""
from datetime import datetime
from collections import Counter
from x20_skip_confirm import fit_on,compare,describe
from x20_skip_model import probability
from x20_skip_depth import prepare,emit,brief,placebo,sensitivity,incidence

def score(row,m):return probability(m,[row['mc']]) if row['mc'] is not None else None
def train(rows,at):
    return [e for e in rows if e['tail15'] is not None and e['settled'] and e['settled']<=at and e['day']<datetime.fromtimestamp(at,TZ).date().isoformat()]
TZ=datetime.fromisoformat('2026-12-15T00:00:00+09:00').tzinfo
def draw(g,key):
    return [brief([e for e in g if e['signals'][key]]),incidence([e for e in g if e['signals'][key]])]
def main():
    hist=[]
    rows=prepare(hist)
    frozen=None;counts={}
    for d in sorted(set(e['day'] for e in rows)):
        history=train(hist,datetime.fromisoformat(d+'T00:00:00+09:00').timestamp())
        common=[e for e in history if e['features'] is not None]
        counts[d]=[len(history),len(common)]
        if frozen is None:frozen=fit_on(common,'market')
        daily=fit_on(common,'market');anyday=fit_on(history,'market')
        loo={}
        for e in rows:
            if e['day']!=d:continue
            e['stake']=e['protect_row'][2]
            v=e['v']
            if v not in loo:
                leave=[r for r in common if r['v']!=v]
                assert len(leave)>200
                loo[v]=fit_on(leave,'market')
            ps={k:score(e,m) for k,m in dict(daily=daily,allTraining=anyday,frozen=frozen,heldOut=loo[v]).items()}
            have=e['wc'] is not None
            active=lambda p:p is not None and p>=.65
            f=e['signals']
            f.update({k:have and active(p) for k,p in ps.items()})
            f['noCardFilter']=active(ps['daily'])
            f['priceOnly']=active(ps['allTraining'])
            f['bothSignals']=f['daily'] and f['original']
            f['wind65']=have and e['wc']>=.65
            f['noneToPrice']=not have and f['priceOnly']
            e['est']=ps
    known=[e for e in rows if e['mc'] is not None and e['wc'] is not None]
    full=[e for e in rows if e['mc'] is not None]
    emit('cover_market',counts)
    emit('inputs',dict(Counter(('W' if e['wc']!=None else '-')+('P' if e['mc']!=None else '-') for e in rows)))
    assert draw(rows,'daily')[0]==[32,26,2,4900,2440,-2460,12,16000,19960,3960]
    for tag,cond in [('all',lambda e:True),('first',lambda e:e['day']<='2026-12-21'),
            ('second',lambda e:e['day']>'2026-12-21'),('current',lambda e:e['source']=='third_place_marginal_fallback')]:
        g=[e for e in rows if cond(e)]
        emit('stress_'+tag,{k:draw(g,k) for k in ('daily','frozen','heldOut','allTraining','noCardFilter','priceOnly','noneToPrice','bothSignals')})
        emit('range_'+tag,{int(t*1000):brief([e for e in g if e['wc'] is not None and e['mc'] is not None and e['est']['daily']>=t])
             for t in [.60,.625,.64,.65,.66,.675,.70]})
        emit('joint_'+tag,{k:describe(g,k) for k in ['daily','priceOnly']})
    for name,universe in [('daily',known),('priceOnly',full)]:
        emit('stability_'+name,compare(rows,name))
        emit('details_'+name,sensitivity(rows,name))
        for m in ('protect','pairs'):
            emit('control_'+name+'_'+m,placebo(universe,m,name,['day','v']+(['stake'] if m=='protect' else [])))
    emit('cross',{'nBoth':sum(e['signals']['daily'] and e['signals']['wind65'] for e in rows),
        'nBoth55':sum(e['signals']['bothSignals'] for e in rows)})
    snapshot=train(hist,datetime.fromisoformat('2026-12-29T00:00:00+09:00').timestamp())
    emit('snapshot',dict(priceOnly=fit_on(snapshot,'market'),daily=fit_on([e for e in snapshot if e['features'] is not None],'market')))
    emit('dates',{d:brief([e for e in rows if e['day']==d and e['signals']['daily']]) for d in sorted(counts)})
    emit('complete',True)
if __name__=='__main__':main()
