"""Three-way, weather-free comparison, separate from immutable validated purchases."""
from collections import defaultdict
from datetime import date,datetime,timedelta
from functools import lru_cache
import numpy as np

POLICY='three-way-weather-free-v2'
MODES=('new','current','previous')

def month_labels(day):
    labels=[day.replace(day=1)]
    for _ in range(3):
        labels.insert(0,(labels[0]-timedelta(days=1)).replace(day=1))
    return [d.strftime('%Y-%m') for d in labels]

def trend(months):
    rows=list(months.values())
    a,b=rows[-2:]
    delta=None if a['roi'] is None or b['roi'] is None else round(b['roi']-a['roi'],1)
    return {'delta_pp':delta,'trend':'insufficient' if delta is None else 'rising' if delta>0 else 'falling' if delta<0 else 'stable'}

@lru_cache(maxsize=4)
def monthly(root_parent,day):
    """Only settled, genuine pre-cutoff comparisons; 100 yen hypothetical per displayed candidate."""
    from .runtime import read,evaluate_ticket,winning
    totals=defaultdict(lambda:[0,0])
    for old in sorted(root_parent.glob('????-??-??')):
        if old.name>=str(day) or old.name[:7] not in month_labels(day):continue
        for f in (old/'comparison_weather_free').glob('*/*.json'):
            p=read(f,{})
            if p.get('policy')!=POLICY or not p.get('exact8'):continue
            try:
                calc=datetime.fromisoformat(p['calculated_at']); cutoff=datetime.fromisoformat(p['cutoff'])
                if not calc<cutoff:continue
            except (KeyError,TypeError,ValueError):continue
            result=read(old/'results'/f'{f.parent.name}.json',{})
            if result.get('status')!='confirmed' or not winning(result):continue
            for mode in MODES:
                candidate=p.get('methods',{}).get(mode,{})
                if not candidate.get('combination') or candidate.get('fallback'):continue
                amount,_=evaluate_ticket({'combination':candidate['combination'],'decision':'buy','stake_yen':100},result)
                k=(p['venue'],mode,old.name[:7])
                totals[k][0]+=100;totals[k][1]+=amount
    return dict(totals)

def history_for(root,venue,mode,day):
    values=monthly(root.parent,day)
    m={}
    for label in month_labels(day):
        stake,paid=values.get((venue,mode,label),(0,0))
        m[label]={'roi':100*paid/stake if stake else None,'bets':stake//100,'stake':stake,'return':paid}
    return {'basis':'weather_free_exact8_forward_shadow_all_displayed_candidates','months':m,**trend(m)}

def legacy_months(root,venue,day,expert):
    """Prior weather-inclusive policy is not evidence for the changed policy."""
    from .runtime import read
    m={}
    for label in month_labels(day):
        stake=paid=bets=0
        for old in root.parent.glob(label+'-*'):
            if old.name>=str(day):continue
            metrics=read(old/'backtest_day.json',{}).get('metrics_by_feature_policy',{})
            row=metrics.get(f'v0.3-direction-neutral-v1/8/{expert}/{venue}',{})
            stake+=row.get('stake',0);paid+=row.get('return',0);bets+=row.get('bets',0)
        m[label]={'roi':100*paid/stake if stake else None,'bets':bets,'stake':stake,'return':paid}
    return {'basis':'historical_weather_inclusive_formal_policy_not_comparable','months':m,**trend(m)}

@lru_cache(maxsize=128)
def prior_months(root,venue,day,expert):
    return legacy_months(root,venue,day,expert)

def exact_record(record,cutoff,now,slot=8):
    from .runtime import KEYS,ORDERS
    if slot not in (8,10):return False
    planned=cutoff-timedelta(minutes=slot)
    if record.get('slot')!=slot or record.get('deadline')!=cutoff.isoformat() or record.get('planned_at')!=planned.isoformat():return False
    if not planned<=now<cutoff or now>planned+timedelta(seconds=90):return False
    if record.get('publisher_skew_seconds',999)>120:return False
    pages=record.get('pages',{})
    for kind,keys in [('odds3f',set(KEYS)),('odds3t',{'-'.join(map(str,k)) for k in ORDERS})]:
        p=pages.get(kind,{})
        try:
            fetched=datetime.fromisoformat(p['fetched_at']);published=datetime.fromisoformat(p['publisher_at'])
            if not planned<=fetched<=planned+timedelta(seconds=55) or not published<=fetched<=now:return False
        except (KeyError,TypeError,ValueError):return False
        o=p.get('odds',{})
        if p.get('status')!='saved' or set(o)!=keys or not all(type(v) in (int,float) and np.isfinite(v) and v>0 for v in o.values()):return False
    return True

def ticket(prob,odds,ratio,rule):
    from .runtime import KEYS,choose
    if prob is None:return {'combination':None,'decision':'hold','reason':'required entry or exhibition data missing'}
    if odds is not None and ratio is not None and rule:
        original=choose(prob,odds,ratio,rule)
        if original.get('combination'):
            return {k:v for k,v in original.items() if k!='stake_yen'} | {'legacy_rule_decision':original['decision'],'decision':'hold' if original['decision']=='buy' else original['decision'],'reason':'weather-free policy not independently validated' if original['decision']=='buy' else original.get('reason')}
    # Candidate is available even without a purchase rule; highest probability, not an invented rule.
    j=int(np.argmax(prob))
    result={'combination':KEYS[j],'probability':float(prob[j]),'decision':'hold',
            'selection':'highest_probability_reference',
            'reason':'venue purchase rule unavailable' if rule is None else 'odds or candidate eligibility missing'}
    if odds is not None:
        result['observed_odds']=float(odds[j])
        result['estimated_paying_odds']=float(odds[j]*ratio[j])
        result['expected_return']=float(prob[j]*odds[j]*ratio[j])
    return result

def weights_from_history(history):
    """Independent E: log-score learning with a uniform prior and shrinkage."""
    if not history:
        return np.full(4,.25)
    score=5*np.sum(history,axis=0)/(len(history)+10)
    w=np.exp(score-np.max(score))
    return w/w.sum()


def independent_weights(root,key,now):
    from .runtime import read,winning,KEYS
    venue,race=map(int,key.split('-'))
    day=now.date()
    scores=[]; seen=set()
    for age in range(8):
        folder=root.parent/(day-timedelta(days=age)).isoformat()
        for f in sorted((folder/'comparison_weather_free').glob(f'{venue:02}-*/*.json')):
            p=read(f,{})
            if p.get('policy')!=POLICY or not p.get('exact8') or p.get('venue')!=venue:continue
            if age==0 and p.get('race',99)>=race:continue
            ident=(folder.name,venue,p.get('race'))
            if ident in seen:continue
            result=read(folder/'results'/f'{f.parent.name}.json',{})
            match=winning(result)
            if result.get('status')!='confirmed' or not match or match[0] not in KEYS:continue
            try:
                calc=datetime.fromisoformat(p['calculated_at'])
                cutoff=datetime.fromisoformat(p['cutoff'])
                settled=datetime.fromisoformat(result['fetched_at'])
                if not calc<cutoff<=settled<=now:continue
                raw=p['expert_probabilities']
                probs=np.asarray([raw[k] for k in 'ABCD'],dtype=float)
                if probs.shape!=(4,20) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(axis=1),1):continue
                scores.append(np.log(np.maximum(probs[:,KEYS.index(match[0])],1e-12)))
                seen.add(ident)
            except (KeyError,TypeError,ValueError):continue
    return weights_from_history(scores),len(scores)


def build(root,key,entry,record,base,cutoff,history,now,slot=8,preview_record=None):
    from .runtime import (assets,features,boat_data,probabilities,normalization,market_inputs,KEYS)
    if now>=cutoff:return None
    venue,race=map(int,key.split('-'))
    day=cutoff.date()
    w,coef,rules,_=assets()
    rule=rules.get(venue,{}).get('mixed')
    # Preserve fitted coefficients. Zero the four weather features; no weather read or missing-weather gate.
    exact=exact_record(record,cutoff,now,slot=slot)
    page=record.get('pages',{}).get('beforeinfo',{})
    preview=None
    if exact and page.get('status')=='saved':
        try:
            received=datetime.fromisoformat(page['fetched_at'])
            if cutoff-timedelta(minutes=slot)<=received<=cutoff-timedelta(minutes=slot)+timedelta(seconds=55) and received<=now:preview=page['preview']
        except (KeyError,ValueError,TypeError):pass
    # Only the separate 10-minute reference may reuse an earlier verified exhibition.
    if slot==10 and exact and preview is None and isinstance(preview_record,dict):
        planned20=cutoff-timedelta(minutes=20)
        earlier=preview_record.get('pages',{}).get('beforeinfo',{})
        try:
            at20=datetime.fromisoformat(earlier['fetched_at'])
            if (preview_record.get('slot')==20 and preview_record.get('deadline')==cutoff.isoformat()
                    and preview_record.get('planned_at')==planned20.isoformat()
                    and earlier.get('status')=='saved' and planned20<=at20<=planned20+timedelta(seconds=55)
                    and at20<=now):
                preview=earlier['preview']
        except (KeyError,TypeError,ValueError):pass
    ba,ex,full=features(boat_data(entry),venue,history,preview,(0,0,None))
    pA=probabilities(ba,w['odds_base_global'])
    pB=probabilities(full,w['odds_full_global']) if full is not None else None
    odds=ratio=pC=pD=None
    if exact:
        odds,market,p3,correction=market_inputs([record['pages'][k] for k in ('odds3f','odds3t')])
        local=coef['venue'].get(str(venue),{})
        kind=rule['kind'] if rule else 'global';adj=rule['adj'] if rule else 'global'
        ratio=np.clip(correction@np.array(local.get('payout',coef['global_payout']) if adj=='local' else coef['global_payout']),.25,1.5)
        for name,prob,family in [('C',pA,'base'),('D',pB,'full')]:
            if prob is None:continue
            beta=local.get(family,coef['global_weights'][family]) if kind=='local' else coef['global_weights'][family]
            corrected=normalization(np.log(np.maximum(np.column_stack((prob,market,p3)),1e-12))@np.array(beta))
            if name=='C':pC=corrected
            else:pD=corrected
    default=2 if rule and rule['type']=='base' else 3
    p=[pA,pB,pC,pD]
    fixed=p[default]
    current=ticket(fixed,odds,ratio,rule)
    current.update(model='v0.3-fixed-weather-free',fallback=False,expert='ABCD'[default])
    weights,n=independent_weights(root,key,now)
    previous=ticket(weights@np.stack(p) if all(q is not None for q in p) else None,odds,ratio,rule)
    previous.update(model='v0.3-E-independent-weather-free',weights=weights.tolist(),weight_observations=n,
                    weight_policy='independent-logscore-7d-v1',fallback=False)
    if any(q is None for q in p):
        previous.update(decision='hold',reason='independent E inputs missing; no fixed-model substitution')
    new={'model':'research-selected-v2','combination':None,'decision':'hold','reason':'selected model not applicable or unavailable'}
    if base and base.get('policy')=='research-selected-v2' and base.get('cutoff')==cutoff.isoformat():
        try:
            valid=(datetime.fromisoformat(base['calculated_at'])<=now and base['training_through']<str(day))
        except (ValueError,KeyError,TypeError):valid=False
        if valid:
            new.update(combination=base.get('combination'),probability=base.get('probability'),method=base.get('selected'),reason=base.get('reason'))
            # A selected half-day scope may abstain. Show the all-race counterpart separately, without a fabricated probability.
            if not new.get('combination') and base.get('selected'):
                alternate=base['selected'][:-1]+'全'
                alternative=base.get('candidates',{}).get(alternate)
                if alternative:
                    new.update(fallback_reference={'combination':alternative,'method':alternate},reason='selected scope abstained; no substitution')
            if exact and new.get('combination') in KEYS:
                new['observed_odds']=float(odds[KEYS.index(new['combination'])])
            if exact and new.get('combination') in KEYS and new.get('probability') is not None:
                quote=float(odds[KEYS.index(new['combination'])])
                new.update(observed_odds=quote,expected_return=float(new['probability']*quote),
                           expectation_kind='probability_times_observed_odds',reason='reference; prospective validation pending')
            hist=base.get('display_monthly_comparison') or base.get('monthly_comparison')
            if hist:
                months={m:hist.get('months',{}).get(m,{'roi':None,'settled':0,'unresolved':0}) for m in month_labels(day)}
                new['prior_method_monthly']={**hist,'months':months}
    methods={'new':new,'current':current,'previous':previous}
    for mode,t in methods.items():
        t['monthly']=history_for(root,venue,mode,day)
        t['quality']='reference'
        if mode!='new':
            t['expectation_kind']='probability_times_estimated_payout_odds'
            t['prior_policy_monthly']=prior_months(root,venue,day,'fixed' if mode=='current' else 'E')
    return {'policy':POLICY,'venue':venue,'race':race,'cutoff':cutoff.isoformat(),'calculated_at':now.isoformat(),'exact8':exact and slot==8,
            'weather_used':False,'methods':methods,'expert_probabilities':{k:q.tolist() for k,q in zip('ABCD',p) if q is not None},'quality':'reference','purchase_policy':'comparison_only_not_validated_purchase'}

def save(root,key,entry,record,base,cutoff,history,now):
    from .runtime import read,write_json
    if now<cutoff-timedelta(minutes=8) or now>=cutoff:return
    path=root/'comparison_weather_free'/key/f'{cutoff:%H%M}.json'
    old=read(path,{})
    if old and old.get('policy')!=POLICY:return  # Preserve historical v1 forecasts.
    if old.get('exact8') and all(old.get('methods',{}).get(m,{}).get('combination') and not old['methods'][m].get('fallback') for m in MODES):return
    update=build(root,key,entry,record,base,cutoff,history,now)
    if update and (not old or update['exact8'] or not old.get('exact8')):
        # Never replace an exact observation with a late or incomplete calculation.
        if old.get('exact8'):
            if not update['exact8']:return
            # Only upgrade missing/fallback methods while still in the real window.
            methods=dict(old['methods'])
            for m,t in update['methods'].items():
                previous=methods.get(m,{})
                if (not previous.get('combination') or previous.get('fallback')) and t.get('combination') and not t.get('fallback'):
                    methods[m]=t
            if methods==old['methods']:return
            update={**old,'methods':methods,'expert_probabilities':update.get('expert_probabilities',{}),'updated_at':now.isoformat()}
        write_json(path,update)
