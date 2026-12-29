"""Additional prospective comparison starting Dec 30 JST. No changes to WATCH.
Only combinations and model scores from the frozen observation are captured.
"""
from datetime import datetime
from collections import defaultdict
import json,hashlib
from x20_replay_cash import settle,summary
from x20_prefix_controls import second_options
import x20_boundary_shadow as boundary
import x20_anchor_rescue as rescue

START='2026-12-30'
START_TS=datetime.fromisoformat(START+'T00:00:00+09:00').timestamp()
ARMS=('K3','agree','protect','reverse','wide')
NAMES=('K3','prior','second','unchanged','disagree')

def capture(obs,prob,ref):
    if obs.get('decision',0)<START_TS:return None
    book=obs.get('od3') or {}
    # Preserve lower-price comparisons at anchored 1/3. The independent
    # control may rank any triple priced >=30, using only this snapshot.
    scores=boundary.extract(book,prob,ref)
    scores.update({p:prob[p] for p,v in book.items() if v>=30})
    return scores

def choices(core,prior,extra,prices,scores):
    bets=second_options(core,prior,extra,prices,scores)
    ret={k:bets[k] for k in NAMES if k!='K3'}
    ret['K3']=core
    assert len(ret['prior'])==len(ret['second'])
    assert len(ret['unchanged'])+len(ret['disagree'])==len(ret['second'])+len(core)
    return ret

def stats(group):
    def score(k):
        cash=[settle(e,b[k]) for e,b in group]
        total=summary(cash)
        extra=[settle(e,[p for p in b[k] if p not in b['K3']]) for e,b in group]
        delta=summary(extra)
        high=[(e,b) for e,b in group if e['pay']>=3000]
        biggest=max((x[4] for x in extra if x),default=0)
        top=sum(sorted((x[4] for x in cash),reverse=True)[:10])
        return dict(score=total,zero10=round(100*(total[4]-top)/total[3],2) if total[3] else None,
            high=[len(high),sum(any(t[:2]==e['w'][:2] for t in b[k]) for e,b in high),
                sum(e['w'] in b[k] for e,b in high)],additional=delta,
            biggestAdditional=biggest,netAdditionalZero1=delta[5]-biggest)
    results={k:score(k) for k in NAMES}
    for k,r in results.items():
        assert r['score'][5]-results['K3']['score'][5]==r['additional'][5]
    return results

def report(pool,rows,emit):
    items=[e for e in pool if e['day']>=START]
    if not items:return
    windows={(r['day'],r['k']):r['windows'] for r in rows if r['day']>=START}
    groups=defaultdict(list)
    partitions=defaultdict(list)
    controls=defaultdict(list)
    for e in items:
        obs=windows[e['day'],e['k']][str(e['minute'])]
        assert obs['decision']==e['decision'] and e['minute'] in (8,5)
        b=choices(e['K3'],e['ref'],e['extra'],obs.get('od3'),e['secondStudyScores'])
        groups[e['day']].append((e,b))
        bets=rescue.plan(e['K3'],b['unchanged'],e['bucket']=='early',obs['pairs'],
            obs['t'][0],obs.get('od3'),e['secondStudyScores'])
        controls[e['day']].append((e,{k:bets[k] for k in ARMS}))
        p=boundary.partition(b,obs.get('od3') or {},e['secondStudyScores'])
        partitions[e['day']].append((e,p))
    for d,g in sorted(groups.items()):
        pred=sorted([[e['k'],e['minute'],*[b[k] for k in NAMES]] for e,b in g])
        emit('secondStudyHash_'+d,hashlib.sha256(json.dumps(pred,separators=(',',':')).encode()).hexdigest())
        emit('secondStudy_'+d,stats(g))
    z=[x for g in groups.values() for x in g]
    emit('secondStudy_since_20261230',stats(z))
    emit('secondStudy_current_since_20261230',stats([x for x in z if x[0]['source']=='third_place_marginal_fallback']))
    boundary.report(partitions,emit)
    all_controls=[]
    for d,rows in sorted(controls.items()):
        tickets=sorted([[e['k'],e['minute'],*[b[k] for k in ARMS]] for e,b in rows])
        emit('anchorHash_'+d,hashlib.sha256(json.dumps(tickets,separators=(',',':')).encode()).hexdigest())
        emit('anchor_'+d,rescue.metrics(rows))
        all_controls.extend(rows)
    emit('anchor_since_20261230',rescue.metrics(all_controls))
    emit('anchor_current_since_20261230',rescue.metrics([x for x in all_controls if x[0]['source']=='third_place_marginal_fallback']))
    return controls
