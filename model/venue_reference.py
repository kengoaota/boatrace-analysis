"""Read-only trained venue inference; no new fitting and no purchase authorization."""
from datetime import datetime, time, timedelta, date
from functools import lru_cache
from pathlib import Path
import math
from collect_live import JST, write_json

MODEL='v0.3-late-base-venue'
SLOTS=(15,8)
POLICY='venue-base-ev-balanced-v1'
MIN_PROB=.06
MAX_ODDS=15.
CAL_POLICY='venue-base-ev-calibrated-v1'
# Locked exploratory fit: July 19–August 17, 2026, 3923 archived quotes
# 480–600 seconds to cutoff; not an independently certified policy.
CAL_ALPHA=0.6738915809318116
CAL_PAYOUT=0.9772215979242584
CAL_THROUGH='20260817'


def calibrated_probabilities(probs,odds):
    denom=sum(1/odds[k] for k in probs)
    return {k:CAL_ALPHA*p+(1-CAL_ALPHA)/odds[k]/denom for k,p in probs.items()}


@lru_cache(maxsize=8)
def prior_validation(parent,day_text,policy):
    from .runtime import read
    day=date.fromisoformat(day_text)
    month_end=day.replace(day=1)
    month_start=(month_end-timedelta(days=1)).replace(day=1)
    # Only previously settled days, same model, same policy and same 8-minute slot.
    periods={'previous_month':(month_start,month_end),
             'recent_14d':(day-timedelta(days=14),day),
             'previous_14d':(day-timedelta(days=28),day-timedelta(days=14))}
    out={str(v):{name:{'bets':0,'stake':0,'return':0,'hits':0,'days':0} for name in periods} for v in range(1,25)}
    for path in sorted(Path(parent).glob('????-??-??/backtest_day.json')):
        try: d=date.fromisoformat(path.parent.name)
        except ValueError: continue
        if d>=day: continue
        report=read(path,{})
        if report.get('date')!=str(d): continue
        for name,(start,end) in periods.items():
            if not start<=d<end: continue
            for v in out:
                row=report.get('venue_ev_shadow_metrics',{}).get(f'{MODEL}/{policy}/8/{v}',{})
                for k in ('bets','stake','return','hits'): out[v][name][k]+=row.get(k,0)
                out[v][name]['days']+=bool(row.get('bets'))
    for v,stats in out.items():
        for m in stats.values(): m['roi']=m['return']/m['stake'] if m['stake'] else None
        old,new=stats['previous_14d'],stats['recent_14d']
        stats['trend']='insufficient' if min(old['bets'],new['bets'])<30 else ('rising' if new['roi']>old['roi'] else 'stable' if new['roi']==old['roi'] else 'falling')
        stats['review_ready']=bool(stats['previous_month']['bets']>=100 and stats['previous_month']['roi']>=1 and new['bets']>=30 and new['roi']>=1 and stats['trend'] in ('rising','stable'))
        stats['validation']='prospective evidence for review only; no automatic promotion'
    return out


def ev_candidate(probabilities,odds,payout_ratio=1.):
    ranked=sorted(({'combination':k,'probability':float(p),'observed_odds':float(odds[k]),
                    'expected_return':float(p*odds[k]*payout_ratio)} for k,p in probabilities.items()),
                  key=lambda x:(-x['expected_return'],-x['probability'],x['combination']))
    eligible=[x for x in ranked if x['probability']>=MIN_PROB and 1.1<=x['observed_odds']<=MAX_ODDS]
    candidate=eligible[0] if eligible else None
    return candidate, ranked[0]

def evaluate_candidate(candidate,slot):
    if candidate is None:
        return 'skip','no combination meets probability/odds limits'
    if candidate['expected_return']<1:
        return 'skip','unadjusted expected return below 100%'
    if slot!=8:
        return 'hold','15-minute reference; 8-minute decision pending'
    return 'hold','same-policy independent validation and venue trend not yet established'


def timestamp(value):
    try:
        t=datetime.fromisoformat(value)
        return t if t.tzinfo else None
    except (TypeError,ValueError):
        return None

def save_reference(root,key,entry,records,cutoff,history,through,now,source):
    from .runtime import assets, boat_data, features, probabilities, KEYS, read
    v,r=map(int,key.split('-'))
    if now>=cutoff or not through or through>=cutoff.strftime('%Y%m%d'):
        return
    output=root/'venue_fixed'/key
    base_path=output/'base.json'
    base=read(base_path)
    if base is None:
        received=timestamp(entry.get('fetched_at'))
        if received is None or not received<=now or received>=cutoff or received.date()!=cutoff.date():
            return
        boats=boat_data(entry)
        if set(boats)!=set(range(1,7)):
            return
        w,*_=assets()
        ba,_,_=features(boats,v,history)
        p=probabilities(ba,w[f'late_base_{v}'])
        if len(p)!=20 or not all(math.isfinite(float(x)) and x>=0 for x in p):
            return
        j=int(p.argmax())
        base={'venue':v,'race':r,'key':key,'model':MODEL,'model_kind':'venue_trained',
              'weight_key':f'late_base_{v}','history_through':through,
              'entry_source':source,'entry_at':received.isoformat(),
              'forecast_kind':'morning' if source=='morning' and received.time()<time(8) and now.time()<time(8) else 'intraday_reference',
              'calculated_at':now.isoformat(),'original_cutoff':cutoff.isoformat(),
              'combination':KEYS[j],'probability':float(p[j]),
              'probabilities':dict(zip(KEYS,map(float,p))),
              'quality':'reference','decision':'hold',
              'reason':'fixed venue model; prospective venue return rule not certified'}
        write_json(base_path,base)
    for record in records:
        slot=record.get('slot')
        if slot not in SLOTS or record.get('deadline')!=cutoff.isoformat():
            continue
        planned=timestamp(record.get('planned_at'))
        if planned!=cutoff-timedelta(minutes=slot) or now<planned:
            continue
        page=record.get('pages',{}).get('odds3f',{})
        fetched=timestamp(page.get('fetched_at'))
        published=timestamp(page.get('publisher_at'))
        odds=page.get('odds',{})
        if (page.get('status')!='saved' or fetched is None or published is None or
            not planned<=fetched<=planned+timedelta(seconds=55) or
            not published<=fetched<=now<cutoff or published>=cutoff or
            set(odds)!=set(KEYS) or not all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in odds.values())):
            continue
        path=output/f'{cutoff:%H%M}-{slot:02}.json'
        quote=float(odds[base['combination']])
        payload={k:base[k] for k in ('venue','race','key','model','model_kind','weight_key','combination','probability','history_through','forecast_kind')}
        payload.update(slot=slot,cutoff=cutoff.isoformat(),calculated_at=now.isoformat(),
                       base_calculated_at=base['calculated_at'],odds_at=fetched.isoformat(),
                       publisher_at=published.isoformat(),observed_odds=quote,
                       expected_return=float(base['probability']*quote),
                       expectation_kind='unadjusted_probability_times_observed_odds',
                       quality='reference',decision='hold',
                       reason='no independently validated purchase rule for this model')
        if not path.exists():
            write_json(path,payload)
        # Separate immutable record: do not rewrite previously published baseline
        # picks or treat late retrospective calculations as timed forecasts.
        ev_path=output/f'{cutoff:%H%M}-{slot:02}-ev.json'
        cal_path=output/f'{cutoff:%H%M}-{slot:02}-cal-ev.json'
        if (ev_path.exists() and cal_path.exists()) or now>planned+timedelta(seconds=90):
            continue
        if timestamp(base['calculated_at']) is None or timestamp(base['calculated_at'])>now:
            continue
        if set(base.get('probabilities',{}))!=set(KEYS):
            continue
        candidate,maximum=ev_candidate(base['probabilities'],odds)
        decision,reason=evaluate_candidate(candidate,slot)
        ev={k:payload[k] for k in ('venue','race','key','model','model_kind','weight_key',
                                    'history_through','forecast_kind','slot','cutoff','calculated_at',
                                    'base_calculated_at','odds_at','publisher_at','expectation_kind')}
        ev.update(policy=POLICY,quality='reference',decision=decision,reason=reason,
                  evaluated_combinations=len(KEYS),min_probability=MIN_PROB,max_odds=MAX_ODDS,
                  same_policy_monthly_roi=None,venue_trend=None,validated=False,
                  candidate=candidate,unrestricted_maximum=maximum,
                  shadow_eligible=bool(candidate and candidate['expected_return']>=1))
        if not ev_path.exists():
            write_json(ev_path,ev)
        if not cal_path.exists() and CAL_THROUGH<cutoff.strftime('%Y%m%d'):
            corrected=calibrated_probabilities(base['probabilities'],odds)
            candidate,maximum=ev_candidate(corrected,odds,CAL_PAYOUT)
            decision,reason=evaluate_candidate(candidate,slot)
            stats=prior_validation(str(root.parent),root.name,CAL_POLICY)[str(v)]
            if decision=='skip' and candidate:
                reason='calibrated expected return below 100%'
            if decision=='hold' and slot==8:
                reason=('prospective evidence ready for independent review' if stats['review_ready']
                        else 'same-policy monthly/14-day evidence insufficient or below threshold')
            cal={**ev,'policy':CAL_POLICY,'expectation_kind':'market blended probability times payout adjusted observed odds',
                 'decision':decision,'reason':reason,'candidate':candidate,'unrestricted_maximum':maximum,
                 'shadow_eligible':bool(candidate and candidate['expected_return']>=1),
                 'calibration':{'alpha':CAL_ALPHA,'payout_ratio':CAL_PAYOUT,'through':CAL_THROUGH,
                                'historical_fit_count':3923,'historical_test_roi':.8755,
                                'historical_test_timing':'480-600s approximate; not independent certification'},
                 'same_policy_monthly_roi':stats['previous_month']['roi'],'venue_trend':stats['trend'],
                 'prospective_stats':stats}
            write_json(cal_path,cal)

def summary(root,races,read):
    rows=[]
    validation=prior_validation(str(root.parent),root.name,CAL_POLICY)
    for key,row in races.items():
        out=root/'venue_fixed'/key
        base=read(out/'base.json')
        rev=(row.get('deadline_jst') or '').replace(':','')
        updates=[read(out/f'{rev}-{n:02}.json') for n in SLOTS]
        updates=[u for u in updates if u is not None]
        latest=updates[-1] if updates else None
        ev_updates=[read(out/f'{rev}-{n:02}-ev.json') for n in SLOTS]
        ev_updates=[u for u in ev_updates if u is not None]
        cal_updates=[read(out/f'{rev}-{n:02}-cal-ev.json') for n in SLOTS]
        cal_updates=[u for u in cal_updates if u is not None]
        rows.append({'key':key,**row,'base':base,'latest':latest,'odds_updates':updates,
                     'ev_updates':ev_updates,'ev_latest':ev_updates[-1] if ev_updates else None,
                     'calibrated_ev_updates':cal_updates,'calibrated_ev_latest':cal_updates[-1] if cal_updates else None,
                     'calibrated_validation':validation[str(int(key.split('-')[0]))],
                     'state':'available' if base else 'entry_or_model_pending'})
    payload={'date':root.name,'model':MODEL,'quality':'reference','races':sorted(rows,key=lambda r:(r.get('deadline_jst') or '99:99',r['key']))}
    path=root/'venue_fixed_latest.json'
    if read(path)!=payload:
        write_json(path,payload)
