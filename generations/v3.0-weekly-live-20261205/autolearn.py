"""Prospective daily venue rule adaptation for independent V3 shadow predictions.
Select from the predeclared 36 probability/condition variants, not new fitted
numeric coefficients. Freeze each challenger for a 14-day untouched interval.
No production or wagering changes.
"""
from datetime import date,timedelta
from collections import defaultdict
import math
import weekly

MODEL='quant-v3.1-prospective-daily'
BASE='global:15:0.9'
RULES=tuple(weekly.rule_key(*r) for r in weekly.RULES)
MIN_BETS=25
HOLDOUT=14
TRAIN=28
MARGIN=5.0

def stats(rows,rule):
    hits=stake=paid=0
    payouts=[]
    for row in rows:
        c=row['candidates'].get(rule)
        if c is None:continue
        stake+=100
        win=c['combination']==row['winner']
        hits+=int(win)
        ret=row['payout'] if win else 0
        paid+=ret;payouts.append(ret)
    n=stake//100
    return dict(bets=n,hits=hits,hit_rate=100*hits/n if n else None,
                stake=stake,return_yen=paid,roi=100*paid/stake if stake else None,
                trimmed_roi=100*(paid-max(payouts,default=0))/stake if stake else None)

def rank(s):
    if s['bets']<MIN_BETS:return -math.inf
    return (s['trimmed_roi']*s['bets']+75*35)/(s['bets']+35)

def build(rows,day,previous=None):
    if previous is not None:
        if previous['model']!=MODEL or date.fromisoformat(previous['date'])>=day:
            raise ValueError('invalid previous plan')
    grouped=defaultdict(list);seen=set()
    for row in sorted(rows,key=lambda x:(x['date'],x['venue'],x['race'])):
        d=date.fromisoformat(row['date']);v=int(row['venue']);r=int(row['race'])
        key=(d,v,r)
        if not 1<=v<=24 or not 1<=r<=12 or d>=day or key in seen:continue
        if set(row['candidates'])!=set(RULES):continue
        if not isinstance(row['payout'],int) or row['payout']<70:continue
        seen.add(key);grouped[v].append((d,row))
    out={}
    for v in range(1,25):
        old=(previous or {}).get('venues',{}).get(str(v),{})
        active=old.get('active_rule',BASE);pending=old.get('pending')
        if active not in RULES:raise ValueError('invalid active rule')
        if pending and (pending['rule'] not in RULES or pending['against']!=active):
            raise ValueError('invalid pending candidate')
        items=grouped[v]
        recent=[r for d,r in items if day-timedelta(days=TRAIN)<=d<day]
        metrics={k:stats(recent,k) for k in RULES}
        decision='retain';evaluation=None
        if pending:
            start=date.fromisoformat(pending['start'])
            stop=date.fromisoformat(pending['end_exclusive'])
            if stop!=start+timedelta(days=HOLDOUT) or start>=day:
                raise ValueError('invalid prospective window')
            if day>=stop:
                hold=[r for d,r in items if start<=d<stop]
                a=stats(hold,active);b=stats(hold,pending['rule'])
                sufficient=min(a['bets'],b['bets'])>=MIN_BETS
                passed=(sufficient and b['roi']>=100 and
                        b['roi']-a['roi']>=MARGIN and b['hit_rate']>=a['hit_rate']
                        and b['trimmed_roi']>=a['trimmed_roi'])
                evaluation=dict(pending=pending,opportunities=len(hold),incumbent=a,
                                challenger=b,passed=bool(passed),sufficient=sufficient)
                if passed:active=pending['rule'];decision='promoted'
                else:decision='rejected' if sufficient else 'insufficient_holdout'
                pending=None
        # Never replace a pending challenger mid-test; never reuse the just evaluated
        # cohort to select a challenger on its promotion/rejection day.
        if pending is None and evaluation is None:
            eligible=[k for k in RULES if k!=active and rank(metrics[k])>=100
                      and rank(metrics[k])>=rank(metrics[active])+MARGIN]
            if eligible:
                k=max(eligible,key=lambda k:(rank(metrics[k]),k))
                pending=dict(rule=k,against=active,start=str(day),
                             end_exclusive=str(day+timedelta(days=HOLDOUT)),
                             training_from=str(day-timedelta(days=TRAIN)),
                             training_through=str(day-timedelta(days=1)),
                             training_metrics=metrics[k])
                decision='challenger_frozen'
        current=metrics[active]
        out[str(v)]=dict(active_rule=active,pending=pending,decision=decision,
                        evaluation=evaluation,active_metrics=current,
                        deterioration=(current['bets']>=MIN_BETS and current['roi']<95),
                        all_rule_metrics=metrics,observed_races=len(recent))
    return dict(model=MODEL,date=str(day),history_through=str(day-timedelta(days=1)),
                training_days=TRAIN,holdout_days=HOLDOUT,minimum_bets=MIN_BETS,
                venues=out,research_only=True)

def attach(result,c,plan,v):
    selected=plan['venues'][str(v)];rule=selected['active_rule']
    result['autolearn_prediction']=dict(model=MODEL,plan_date=plan['date'],
        rule=rule,candidate=c[rule],pending_rule=(selected['pending'] or {}).get('rule'),
        decision=selected['decision'],prior_metrics=selected['active_metrics'],
        deterioration=selected['deterioration'],research_only=True)
    return result
