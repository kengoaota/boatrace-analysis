"""Forward score observed predictions; final prices are never model inputs."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from collect_live import write_json
from .runtime import EXPERTS, evaluate_ticket, read


def add_metrics(rows):
    if not rows:
        return {'evaluated':0,'bets':0,'hits':0,'skips':0,'holds':0,'stake':0,'return':0,'profit':0,'roi':None,'drawdown':0}
    bets=hits=skips=holds=stake=paid=peak=dd=0
    for _,ticket,result in sorted(rows,key=lambda r:r[0]):
        cost=ticket.get('stake_yen',0)
        revenue,hit=evaluate_ticket(ticket,result)
        stake+=cost
        paid+=revenue
        bets+=bool(cost)
        skips+=ticket.get('decision')=='skip'
        holds+=ticket.get('decision')=='hold'
        hits+=hit
        profit=paid-stake
        peak=max(peak,profit)
        dd=max(dd,peak-profit)
    return {'evaluated':len(rows),'bets':bets,'hits':hits,'hit_rate':hits/bets if bets else None,
            'skips':skips,'holds':holds,'stake':stake,'return':paid,'profit':paid-stake,
            'roi':paid/stake if stake else None,'drawdown':dd}


def score_day(root):
    buckets=defaultdict(list)
    per_race=[]
    policy_buckets=defaultdict(list)
    schedule=read(root/'schedule.json',{}).get('races',{})
    for file in sorted((root/'results').glob('*.json')):
        key=file.stem
        cutoff=schedule.get(key,{}).get('deadline_jst')
        if not cutoff:
            continue
        hhmm=cutoff.replace(':','')
        official=read(file)
        for slot, name in [(15,f'audit-{hhmm}-15'),(10,f'audit-{hhmm}-10'),(8,f'formal-{hhmm}')]:
            p=read(root/'prediction_timed'/key/f'{name}.json')
            if not p or p['quality']!='formal' or p['source_slot']!=slot:
                continue
            if datetime.fromisoformat(p['calculated_at'])>=datetime.fromisoformat(p['cutoff']):
                continue
            policy=p.get('feature_policy','v0.3-original')
            settlement={'venue':p['venue'],'race':p['race'],'slot':slot,'cutoff':p['cutoff'],
                        'feature_policy':policy,
                        'result_confirmed_at':official.get('fetched_at'),
                        'result_status':official.get('status'),'experts':{}}
            for expert in EXPERTS:
                ticket=p['experts'][expert]
                buckets[slot,expert,p['venue']].append((p['cutoff'],ticket,official))
                buckets[slot,expert,'all'].append((p['cutoff'],ticket,official))
                policy_buckets[policy,slot,expert,p['venue']].append((p['cutoff'],ticket,official))
                policy_buckets[policy,slot,expert,'all'].append((p['cutoff'],ticket,official))
                amount,hit=evaluate_ticket(ticket,official)
                cost=ticket.get('stake_yen',0)
                settlement['experts'][expert]={'decision':ticket['decision'],'combination':ticket.get('combination'),
                                                'stake':cost,'return':amount,'profit':amount-cost,'hit':hit}
            per_race.append(settlement)
    values={f'{slot}/{expert}/{venue}':add_metrics(rows) for (slot,expert,venue),rows in buckets.items()}
    policies={f'{policy}/{slot}/{expert}/{venue}':add_metrics(rows) for (policy,slot,expert,venue),rows in policy_buckets.items()}
    # Forward-only shadow accounting for the exact same candidate and policy
    # used by the venue reference feed. No purchase or official stake is implied.
    ev_buckets=defaultdict(list)
    for file in sorted((root/'results').glob('*.json')):
        key=file.stem
        cutoff=schedule.get(key,{}).get('deadline_jst')
        if not cutoff:
            continue
        result=read(file)
        if result.get('status')!='confirmed':
            continue
        for slot in (15,8):
            for suffix,policy in (('ev','venue-base-ev-balanced-v1'),('cal-ev','venue-base-ev-calibrated-v1')):
                p=read(root/'venue_fixed'/key/f"{cutoff.replace(':','')}-{slot:02}-{suffix}.json",{})
                if not p or p.get('slot')!=slot or p.get('policy')!=policy:
                    continue
                if datetime.fromisoformat(p['calculated_at'])>=datetime.fromisoformat(p['cutoff']):
                    continue
                candidate=p.get('candidate')
                if not candidate or not p.get('shadow_eligible'):
                    continue
                ticket={**candidate,'decision':'buy','stake_yen':100}
                for venue in (p['venue'],'all'):
                    ev_buckets[p['model'],p['policy'],slot,venue].append((p['cutoff'],ticket,result))
    ev_metrics={f'{model}/{policy}/{slot}/{venue}':add_metrics(rows)
                for (model,policy,slot,venue),rows in ev_buckets.items()}
    selected_buckets=defaultdict(list)
    for file in sorted((root/'results').glob('*.json')):
        key=file.stem
        cutoff=schedule.get(key,{}).get('deadline_jst')
        if not cutoff: continue
        official=read(file)
        if official.get('status')!='confirmed': continue
        for slot in (15,8):
            p=read(root/'research_selected'/key/f"{cutoff.replace(':','')}-{slot:02}.json",{})
            if (p.get('policy')!='research-selected-v2' or p.get('slot')!=slot
                or not p.get('shadow_eligible') or not p.get('combination') or not p.get('selected')):
                continue
            if datetime.fromisoformat(p['calculated_at'])>=datetime.fromisoformat(p['cutoff']): continue
            ticket={'combination':p['combination'],'decision':'buy','stake_yen':100}
            selected_buckets[slot,p['venue'],p['selected']].append((p['cutoff'],ticket,official))
            selected_buckets[slot,'all','selected'].append((p['cutoff'],ticket,official))
    # Keep calibrated and legacy odds decisions separate; venue-only is frozen pre-deadline.
    pattern_buckets=defaultdict(list)
    for file in sorted((root/'results').glob('*.json')):
        key=file.stem
        cutoff=schedule.get(key,{}).get('deadline_jst')
        if not cutoff: continue
        official=read(file)
        if official.get('status')!='confirmed': continue
        hhmm=cutoff.replace(':','')
        for slot,p in [(0,read(root/'research_venue_only'/key/f'{hhmm}.json',{})),
                       *[(n,read(root/'research_selected'/key/f'{hhmm}-{n:02}.json',{})) for n in (15,8)]]:
            if not p or p.get('policy')!='research-selected-v2' or p.get('slot')!=slot: continue
            if not p.get('combination') or not p.get('selected'): continue
            if datetime.fromisoformat(p['calculated_at'])>=datetime.fromisoformat(p['cutoff']): continue
            eligible=bool(p.get('shadow_eligible'))
            ticket={'combination':p['combination'],'decision':'buy' if eligible else 'skip','stake_yen':100 if eligible else 0}
            policy=p.get('calibration_policy','raw-v2')
            for venue in (p['venue'],'all'):
                pattern_buckets[policy,slot,venue].append((p['cutoff'],ticket,official))
    pattern_metrics={f'{policy}/{slot}/{venue}':add_metrics(rows) for (policy,slot,venue),rows in pattern_buckets.items()}
    selected_metrics={f'{slot}/{venue}/{method}':add_metrics(rows)
                      for (slot,venue,method),rows in selected_buckets.items()}
    return {'date':root.name,'metrics':values,'metrics_by_feature_policy':policies,'races':per_race,
            'research_selected_shadow_metrics':selected_metrics,
            'research_pattern_metrics':pattern_metrics,
            'research_pattern_status':'0=venue only, 15/8=odds filters; hypothetical, separated by calibration policy',
            'research_selected_status':'hypothetical selected-method tickets; not certified purchases',
            'venue_ev_shadow_metrics':ev_metrics,'status':'forward outcomes only',
            'venue_ev_status':'hypothetical 100 yen per eligible candidate; not formal purchase'}


def write_day(root):
    path=root/'backtest_day.json'
    update=score_day(root)
    if read(path)!=update:
        write_json(path,update)
