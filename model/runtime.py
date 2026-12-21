"""Inference with the original v0.3 weights and one-ticket venue rules."""
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import combinations, permutations
import json
from math import log
import os
from pathlib import Path
from race_json import read_json,revision_entry
import re
import unicodedata

import numpy as np

from collect_live import JST, stamp, write_json
from .history import load_history
from .wind import reference_weather
from .preview_policy import select_preview

DIR = Path(__file__).parent
COMBOS = list(combinations(range(1, 7), 3))
KEYS = ['-'.join(map(str, group)) for group in COMBOS]
ORDERS = list(permutations(range(1, 7), 3))
I, J, K = np.array(ORDERS).T-1
GROUP = np.eye(20)[[COMBOS.index(tuple(sorted(order))) for order in ORDERS]]
BASE_FINISH = (2.1, 3.1, 3.25, 3.5, 4.0, 4.55)
EXPERTS = ('A', 'B', 'C', 'D', 'E', 'fixed')


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


@lru_cache(maxsize=1)
def assets():
    with np.load(DIR/'v03_weights.npz') as weights:
        w = dict(weights)
    return w, read(DIR/'v03_odds_coeff.json'), {
        venue: item for venue, item in enumerate(read(DIR/'v03_odds_results.json'), 1)
    }, {int(item['v']): item['choice'] for item in read(DIR/'v03_results.json') if item['period']=='late'}


def boat_data(entry):
    if entry.get('source_kind')=='official_B_program':
        raw=entry.get('archive_boats',{})
        try:
            boats={int(i):tuple(x) for i,x in raw.items()}
            if set(boats)==set(range(1,7)) and all(len(x)==6 and isinstance(x[0],int) and x[1] in ('A1','A2','B1','B2') and all(isinstance(z,(int,float)) and np.isfinite(z) for z in x[2:]) for x in boats.values()):
                return boats
        except (TypeError,ValueError):
            pass
        return {}
    boats = {}
    for row in entry.get('tables', [[]])[0]:
        if len(row) < 8 or not re.fullmatch('[1-6]', unicodedata.normalize('NFKC',row[0])):
            continue
        match = re.match(r'\s*(\d{4})\s*/\s*([AB][12])\b', row[2])
        if not match:
            continue
        try:
            n, local = (float(row[col].split()[0]) for col in (4, 5))
            motor, hull = (float(row[col].split()[1]) for col in (6, 7))
        except (IndexError, ValueError):
            continue
        boats[int(row[0])] = (int(match[1]), match[2], n, local, motor, hull)
    return boats


def features(boats, venue, history, preview=None, weather=None):
    if set(boats) != set(range(1, 7)):
        raise ValueError('six registered boats with official entry stats required')
    base, extra = [], []
    ex = np.array([b['exhibition_time'] for b in sorted(preview['boats'],key=lambda b:b['boat'])]) if preview else None
    for i in range(1, 7):
        rider, grade, n, local, motor, hull = boats[i]
        h = history.get((venue,rider), ())
        ln = len(h)
        ss = [st for _,_,_,st in h if st is not None and 0<=st<=.6]
        lane = (i-3.5)/2.5
        m = (motor-35)/15 if motor else 0
        base.append([*np.eye(6)[i-1], n-5, np.clip((local or n)-n,-3,3), m,
                     (hull-35)/15 if hull else 0, (sum(ss)-len(ss)*.17)/(8+len(ss))*10,
                     sum(BASE_FINISH[b-1]-f for b,f,_,_ in h)/(8+ln),
                     grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*m,
                     (sum(f<=3 for _,f,_,_ in h)-.5*ln)/(8+ln),ln/20])
        if ex is not None:
            t=ex[i-1]
            d=(t-ex.mean())*10
            rank=((ex<t).sum()+.5*((ex==t).sum()-1))/5
            shift=sum(c-b for b,_,c,_ in h)/(8+ln)
            outside=sum(c<b for b,_,c,_ in h)/(8+ln)
            extra.append([d,rank,d*lane,d*(n-5),shift,outside])
    ba=np.array(base)
    if not extra:
        return ba,None,None
    ex_only=np.column_stack((ba,np.array(extra)[:,:4]))
    if weather is None:
        return ba,ex_only,None
    speed,wave,angle=weather
    lanes=np.linspace(-1,1,6)
    # Neutral direction means both directional features are zero, not north.
    sin_term = np.zeros(6) if angle is None else lanes*speed/5*np.sin(angle)
    cos_term = np.zeros(6) if angle is None else lanes*speed/5*np.cos(angle)
    full=np.column_stack((ba,extra,lanes*speed/5,lanes*wave/5,sin_term,cos_term))
    return ba,ex_only,full


def ordered_probabilities(x, weights):
    s=np.exp(np.clip(x@weights.T,-30,30))
    p=s[:,0]/s[:,0].sum()
    return p[I]*s[J,1]/(s[:,1].sum()-s[I,1]) * s[K,2]/(s[:,2].sum()-s[I,2]-s[J,2])


def probabilities(x, weights):
    return ordered_probabilities(x, weights)@GROUP


def entry_only_reference(entry, key, cutoff, history, through, now, source):
    """Independent entry-only research reference; never relabel late captures or use odds."""
    try:
        fetched=datetime.fromisoformat(entry['fetched_at'])
        if not through or through>=cutoff.strftime('%Y%m%d'):
            return None
        if fetched.tzinfo is None or fetched.astimezone(JST).date()!=cutoff.astimezone(JST).date():
            return None
        if not (fetched<=now<cutoff) or entry.get('status')!='saved':
            return None
        venue,race=map(int,key.split('-'))
        ba,_,_=features(boat_data(entry),venue,history)
        w,_,_,choices=assets()
        late=choices.get(venue,'base_global').split('_')[-1]
        mix=float(late) if late!='global' else 0.0
        q=(1-mix)*ordered_probabilities(ba,w['late_base_global'])+mix*ordered_probabilities(ba,w[f'late_base_{venue}'])
        if not np.isfinite(q).all() or np.any(q<0) or not np.isclose(q.sum(),1):
            return None
        p=q@GROUP
        j=int(p.argmax())
        ii=np.flatnonzero(GROUP[:,j])
        k=int(ii[q[ii].argmax()])
        morning=source=='morning' and fetched.astimezone(JST).hour<8 and now.astimezone(JST).hour<8
        return {'venue':venue,'race':race,'cutoff':stamp(cutoff),'calculated_at':stamp(now),
                'entry_at':stamp(fetched),'entry_source':source,
                'phase':'morning_observed' if morning else 'intraday_reference',
                'model':'v0.3-entry-only-native-order-reference-v1','history_through':through,
                'history_status':'prior_day' if through==(cutoff-timedelta(days=1)).strftime('%Y%m%d') else 'stale_reference',
                'odds_used':False,'research_only':True,
                'trio':{'combination':KEYS[j],'probability':float(p[j])},
                'trifecta':{'combination':'-'.join(map(str,ORDERS[k])),'probability':float(q[k])}}
    except (ValueError,KeyError,TypeError,IndexError):
        return None


def normalization(x):
    x=np.exp(x-np.max(x))
    return x/x.sum()


def market_inputs(pair):
    f,t=pair
    odds=np.array([f['odds'].get(k) or np.nan for k in KEYS])
    ordered=np.array([t['odds'].get('-'.join(map(str,c))) or np.nan for c in ORDERS])
    if not np.isfinite(odds).all() or not np.isfinite(ordered).all():
        raise ValueError('one or more odds are unavailable')
    market=1/odds
    market/=market.sum()
    p3=(1/ordered)@GROUP
    p3/=p3.sum()
    gap=f['seconds_to_deadline']
    correction=np.column_stack((np.ones(20),np.log(odds),np.full(20,gap/600),np.log(market/p3)))
    return odds,market,p3,correction


def choose(prob, odds, ratio, rule):
    if prob is None or odds is None or rule is None:
        return {'decision':'hold','reason':'validated venue rule or pre-deadline inputs missing'}
    ev=np.where((1.1<=odds)&(odds<=rule['cap'])&(prob>=.06),prob*odds*ratio,-1)
    j=int(ev.argmax())
    if ev[j]<0:
        return {'decision':'skip','reason':'venue probability or odds threshold unmet'}
    candidate={'combination':KEYS[j],'probability':float(prob[j]),
               'observed_odds':float(odds[j]),'estimated_paying_odds':float(odds[j]*ratio[j]),
               'expected_return':float(ev[j])}
    if ev[j]<rule['cutoff']:
        return dict(candidate,decision='skip',reason='venue return threshold unmet')
    return dict(candidate,decision='buy',stake_yen=100)


def winning(result):
    for table in result.get('tables', []):
        for row in table:
            if len(row)>=3 and row[0]=='3連複':
                numbers=re.findall('[1-6]',row[1])
                paid=re.sub(r'[^0-9]','',row[2])
                if len(numbers)==3 and paid:
                    return '-'.join(sorted(numbers)),int(paid)
    return None


def evaluate_ticket(ticket, result):
    stake=ticket.get('stake_yen',0)
    if not stake:
        return 0,0
    combo=ticket['combination']
    for table in result.get('tables', []):
        if table and table[0] == ['返還']:
            refunded = set(re.findall('[1-6]', ' '.join(c for row in table[1:] for c in row)))
            if refunded.intersection(combo.split('-')):
                return stake,0
    if result.get('status')=='cancelled':
        return stake,0
    match=winning(result)
    return (match[1],1) if match and combo==match[0] else (0,0)


def adaptation(root, key, fixed, now):
    venue,race=map(int,key.split('-'))
    day=datetime.fromisoformat(root.name).date()
    prior=np.eye(4)[fixed]
    impacts=[]
    counts={'today':0,'seven_days':0}
    for age in range(8):
        old=root.parent/(day-timedelta(days=age)).isoformat()
        for path in sorted((old/'prediction_timed').glob(f'{venue:02}-*/formal-*.json')):
            past=read(path)
            r=int(past['race'])
            if age==0 and r>race-2:
                continue
            final=read(old/'results'/f'{venue:02}-{r:02}.json',{})
            match=winning(final)
            available=final.get('fetched_at')
            if not match or not available or datetime.fromisoformat(available)>now:
                continue
            if not all(past.get('probabilities',{}).get(k) is not None for k in EXPERTS[:4]):
                continue
            counts['today' if age==0 else 'seven_days']+=1
            p=np.array([past['probabilities'][k] for k in EXPERTS[:4]])
            j=KEYS.index(match[0])
            net=np.array([min(evaluate_ticket(past['experts'][k],final)[0]/100,5)-1
                          if past['experts'][k]['decision']=='buy' else 0 for k in EXPERTS[:4]])
            logs=np.log(np.maximum(p[:,j],1e-12))
            score=logs-logs[fixed]+.25*(net-net[fixed])
            if age==0:
                impacts.append(score)
    if len(impacts)<3:
        return prior,counts
    score=np.sum(impacts,axis=0)/(len(impacts)+4)
    weights=.5*prior+.5*normalization(5*score) if np.max(score)>.05 else prior
    return weights,counts


def make_prediction(root, key, entry, records, cutoff, history, now, prediction_slot=8, preview_records=()):
    venue,race=map(int,key.split('-'))
    w, coeff, rules, choices=assets()
    rule=rules.get(venue,{}).get('mixed')
    default=2 if rule and rule['type']=='base' else 3
    preview_page=select_preview([*records,*preview_records],cutoff,now)
    preview=preview_page['preview'] if preview_page else None
    # Wind direction is reference metadata; speed and wave are still inputs.
    weather,weather_status,wind_reference=reference_weather(root,venue,race,preview)
    ba,ex,full=features(boat_data(entry),venue,history,preview,weather)
    late=choices.get(venue,'base_global').split('_')[-1]
    mix=float(late) if late!='global' else 0.0
    morning=(1-mix)*probabilities(ba,w['late_base_global'])+mix*probabilities(ba,w[f'late_base_{venue}'])
    jj=int(morning.argmax())
    probs_A=probabilities(ba,w['odds_base_global'])
    probs_B=probabilities(full,w['odds_full_global']) if full is not None else None
    probs_B_ref=probabilities(ex,w[f'late_exhibition_{venue}']) if ex is not None else None
    p={'A':probs_A,'B':probs_B,'C':None,'D':None}
    odds=ratio=None
    selected=None
    for record in records:
        pages=record.get('pages',{})
        pair=[pages.get(k,{}) for k in ('odds3f','odds3t')]
        if record.get('publisher_skew_seconds',999)>120 or not all(x.get('status')=='saved' for x in pair):
            continue
        if not all(datetime.fromisoformat(x['fetched_at'])<cutoff for x in pair):
            continue
        try:
            odds,market,p3,correction=market_inputs(pair)
        except ValueError:
            continue
        selected=record
        if rule:
            co=coeff['venue'][str(venue)]
            ratio=np.clip(correction@np.array(coeff['global_payout'] if rule['adj']=='global' else co['payout']),.25,1.5)
            for expert, original, family in [('C',probs_A,'base'),('D',probs_B,'full')]:
                if original is not None:
                    beta=coeff['global_weights'][family] if rule['kind']=='global' else co[family]
                    p[expert]=normalization(np.log(np.maximum(np.column_stack((original,market,p3)),1e-12))@np.array(beta))
        break
    weights,counts=adaptation(root,key,default,now)
    all_experts=all(prob is not None for prob in p.values())
    p['fixed']=p[EXPERTS[default]] if rule else None
    p['E']=weights@np.stack([p[k] for k in EXPERTS[:4]]) if all_experts else None
    expert={k:choose(prob,odds,ratio,rule) for k,prob in p.items()}
    formal=bool(selected and selected.get('slot')==prediction_slot and all(
        0<=selected['pages'][page].get('delay_seconds',999)<=55 for page in ('odds3f','odds3t')
    ) and datetime.fromisoformat(selected['planned_at']) <= now
       <= datetime.fromisoformat(selected['planned_at'])+timedelta(seconds=90)
       and p['fixed'] is not None)
    record={
        'venue':venue,'race':race,'cutoff':stamp(cutoff),'calculated_at':stamp(now),
        'model':'v0.3','model_policy':'fixed, E_soft_combo shadow (independent holdout pending)',
        'weather_input_status':weather_status,
        'wind_direction_reference':wind_reference,
        'feature_policy':'v0.3-direction-neutral-v1',
        'source_slot':selected.get('slot') if selected else None,
        'exhibition_fetched_at':preview_page.get('fetched_at') if preview_page else None,
        'data_timestamps': {p: selected['pages'][p]['fetched_at'] for p in ('odds3f','odds3t')} if selected else {},
        'model_history_through': history_state(os.environ.get('BOATRACE_RAW'))[0],
        'source_odds':selected['pages']['odds3f']['fetched_at'] if selected else None,
        'morning_candidate':{'combination':KEYS[jj],'probability':float(morning[jj])},
        'display':expert['fixed'],'quality':'formal' if formal else 'reference',
        'probabilities':{k:a.tolist() if a is not None else None for k,a in p.items()},
        'exhibition_reference':None if probs_B_ref is None else KEYS[int(probs_B_ref.argmax())],
        'experts':expert,'adaptive_weights':dict(zip(EXPERTS[:4],weights.tolist())),
        'adaptive_observations':counts,'venue_rule':rule and {k:rule[k] for k in ('type','kind','adj','cap','cutoff')},
    }
    if not formal:
        record['display']=dict(expert['fixed'],decision='hold',
                               reason=('8-minute data missing or late' if p['fixed'] is not None
                                       else (weather_status if rule and rule['type']=='full' and weather is None
                                             else 'venue rule or required model inputs missing')))
        record['display'].pop('stake_yen',None)
    return record


def write_hold(output, key, cutoff, now, reason):
    revision=cutoff.strftime('%H%M')
    if (output/f'formal-{revision}.json').exists():
        return
    path=output/f'reference-{revision}.json'
    previous=read(path,{})
    # Preserve a reference calculation that already contains a candidate.
    if previous.get('display',{}).get('combination'):
        return
    venue,race=map(int,key.split('-'))
    payload={'venue':venue,'race':race,'cutoff':stamp(cutoff),'calculated_at':stamp(now),
             'model':'v0.3','feature_policy':'v0.3-direction-neutral-v1','quality':'reference','source_slot':None,'source_odds':None,
             'adaptive_weights':{},'display':{'decision':'hold','reason':reason}}
    if previous.get('display')!=payload['display']:
        write_json(path,payload)


def publish_day(root, only_key=None, summary_only=False):
    day=datetime.fromisoformat(root.name).date()
    now=datetime.now(JST)
    races=read_json(root/'schedule.json',{}).get('races',{})
    if summary_only and not races:
        races=read_json(root/'archive_schedule.json',{}).get('races',{})
    through,history=history_state(os.environ.get('BOATRACE_RAW'))
    if through and through>=day.strftime('%Y%m%d'):
        return
    from .venue_reference import save_reference, summary as venue_summary
    from .venue_research import update_aligned, aligned_summary, POLICY
    selected_rows={x['key']:x for x in read_json(root/'research_venue_latest_v2.json',{}).get('races',[])}
    for key,row in sorted(races.items(),key=lambda x:x[1].get('deadline_jst') or '99:99'):
        if summary_only or (only_key is not None and key != only_key):
            continue
        now=datetime.now(JST)
        cutoff=row.get('deadline_jst')
        if not cutoff or row['status']!='scheduled':
            continue
        cutoff=datetime.fromisoformat(f'{day}T{cutoff}:00+09:00')
        if now>=cutoff:
            continue
        revision=cutoff.strftime('%H%M')
        output=root/'prediction_timed'/key
         # Slot 9 is the protected first-display input. Slot 8 stays as the
        # immutable exact-8 record for the existing formal/evaluation policy.
        records=[read_json(root/'timed'/key/f'{revision}-{slot:02}.json',{}) for slot in (9,8,15,20)]
        exact8_record=records[1]
        preview10=read_json(root/'timed'/key/f'{revision}-10.json',{})
        update_aligned(root,key,selected_rows.get(key),records,cutoff,now,read,write_json)
        archived=read_json(root/'morning_entries'/f'{key}.json',{})
        recovered=read_json(root/'recovery_entries'/f'{key}.json',{})
        entry=archived if archived.get('status')=='saved' else recovered
        source='morning' if entry is archived else 'recovery'
        if entry.get('deadline') and entry['deadline']!=cutoff.isoformat():
            revised=read_json(revision_entry(root,key,cutoff),{})
            for candidate,kind in ((recovered,'recovery'),(records[-1].get('pages',{}).get('racelist',{}),'20-minute entry'),
                                   (revised,'recovery'),(records[0].get('pages',{}).get('racelist',{}),'9-minute entry'),
                                   (records[1].get('pages',{}).get('racelist',{}),'8-minute entry')):
                if candidate.get('status')=='saved' and candidate.get('deadline')==cutoff.isoformat():
                    entry,source=candidate,kind
                    break
            else:
                # The original card belongs to a different cutoff. Leave
                # saved predictions alone until a matching observation arrives.
                continue
        if entry.get('status')!='saved':
            entry=records[-1].get('pages',{}).get('racelist',{})
            source='20-minute entry'
        if entry.get('status')!='saved':
            entry=records[0].get('pages',{}).get('racelist',{})
            source='9-minute entry'
        if entry.get('status')!='saved':
            entry=records[1].get('pages',{}).get('racelist',{})
            source='8-minute entry'
        if entry.get('status')!='saved':
            if now>=cutoff-timedelta(minutes=8):
                write_hold(output,key,cutoff,now,'official entry data missing')
            continue
        # Reuse one consistent exhibition snapshot for all three calculations.
        preview_records=[*records,preview10,read_json(root/'exhibition_live'/key/f'{revision}.json',{})]
        # Prioritize the comparison over slower optional research/reference work.
        from .comparison import save as save_comparison
        try:
            save_comparison(root,key,entry,exact8_record,selected_rows.get(key),cutoff,history,datetime.now(JST),
                            preview_records=preview_records,
                            clock=lambda:datetime.now(JST))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'{key}: comparison unavailable: {exc}',flush=True)
        # This is separate from the immutable legacy morning and formal records.
        entry_ref=output/f'entry-only-{revision}.json'
        if not entry_ref.exists():
            reference=entry_only_reference(entry,key,cutoff,history,through,datetime.now(JST),source)
            if reference is not None:
                write_json(entry_ref,reference)
        try:
            save_reference(root,key,entry,records,cutoff,history,through,now,source)
        except (ValueError, KeyError, TypeError) as exc:
            print(f'{key}: trained venue reference unavailable: {exc}',flush=True)
        # Separate odds-free variants; never replace the market-assisted policy.
        from .odds_free_trifecta import save as save_odds_free
        try:
            save_odds_free(root,key,entry,preview_records,cutoff,history,through,datetime.now(JST))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            print(f'{key}: odds-free native reference unavailable: {exc}',flush=True)
        from .flexible_market import save as save_flexible_market
        try:
            save_flexible_market(root,key,entry,preview_records,selected_rows.get(key),cutoff,history,through,datetime.now(JST))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            print(f'{key}: flexible market reference unavailable: {exc}',flush=True)
        if (output/f'formal-{revision}.json').exists():
            continue
        if (output/'morning.json').is_file() and now < cutoff-timedelta(minutes=15):
            continue
        try:
            prediction=make_prediction(root,key,entry,records[1:],cutoff,history,now,preview_records=[preview10])
        except ValueError as exc:
            if now>=cutoff-timedelta(minutes=8):
                write_hold(output,key,cutoff,now,str(exc))
            continue
        morning_path=output/'morning.json'
        if not morning_path.exists() and entry is archived:
            write_json(morning_path, {k:prediction[k] for k in ('venue','race','cutoff','calculated_at','model','morning_candidate')})
        for test_slot in (15,):
            file = output/f'audit-{revision}-{test_slot}.json'
            quote = records[(9,8,15,20).index(test_slot)]
            if not file.exists() and quote.get('publisher_skew_seconds') is not None:
                sample = make_prediction(root,key,entry,[quote,records[-1]],cutoff,history,now,test_slot)
                if sample['quality']=='formal':
                    write_json(file,sample)
        if now>=cutoff-timedelta(minutes=8):
            path=output/f"{prediction['quality']}-{revision}.json"
            previous=read(path,{})
            if not previous or (prediction['quality']=='reference' and
                                previous.get('source_odds')!=prediction.get('source_odds')):
                write_json(path,prediction)
    if only_key is not None:
        # The compact display consumes this small aggregate. Publish the
        # just-saved 9-minute fallback immediately instead of waiting for the
        # ten-second full-day heartbeat.
        from .flexible_market import publish as publish_flexible_market
        publish_flexible_market(root,races)
        return
    from .odds_free_trifecta import publish as publish_odds_free
    publish_odds_free(root,races)
    from .flexible_market import publish as publish_flexible_market
    publish_flexible_market(root,races)
    venue_summary(root,races,read)
    venue_rows={x['key']:x for x in read_json(root/'venue_fixed_latest.json',{}).get('races',[])}
    latest=[]
    dual_rows={p['key']:p for p in read_json(root/'exhibition14_dual_latest.json',{}).get('races',[])}
    for key,row in races.items():
        deadline=(row.get('deadline_jst') or '').replace(':','')
        output=root/'prediction_timed'/key
        forecast=read_json(output/f'formal-{deadline}.json') or read_json(output/f'reference-{deadline}.json')
        am=read_json(output/'morning.json')
        latest.append({**row,'key':key,'morning':am,
                       'primary_exhibition14_dual':dual_rows.get(key),
                       'entry_only_reference':read_json(output/f'entry-only-{deadline}.json') if deadline else None,
                       'flexible_market_trifecta':read_json(root/'flexible_market_trifecta'/key/f'{deadline}.json') if deadline else None,
                       'odds_free_trifecta':read_json(root/'odds_free_trifecta'/key/f'{deadline}.json') if deadline else None,
                       'comparison_weather_free':read_json(root/'comparison_weather_free'/key/f'{deadline}.json') if deadline else None,
                       'selected_venue_prediction':aligned_summary(root,key,selected_rows.get(key),deadline,read),
                       'venue_ev_prediction':venue_rows.get(key,{}).get('ev_latest'),
                       'venue_calibrated_prediction':venue_rows.get(key,{}).get('calibrated_ev_latest'),
                       'venue_calibrated_validation':venue_rows.get(key,{}).get('calibrated_validation'), 'prediction': ({
            k:forecast.get(k) for k in ('cutoff','calculated_at','quality','display','source_slot','source_odds','adaptive_weights','feature_policy','weather_input_status','wind_direction_reference')
        } if forecast else None)})
    payload={'date':root.name,'model':'v0.3','primary_reference_policy':POLICY,
             'primary_exhibition_prediction_field':'primary_exhibition14_dual','legacy_prediction_field':'prediction','feature_history_through':through,
             'entry_only_coverage':{'scheduled':len(latest),
                                    'legacy_morning':sum(bool(r['morning']) for r in latest),
                                    'reference':sum(bool(r['entry_only_reference']) for r in latest),
                                    'morning_observed':sum((r['entry_only_reference'] or {}).get('phase')=='morning_observed' for r in latest),
                                    'intraday_reference':sum((r['entry_only_reference'] or {}).get('phase')=='intraday_reference' for r in latest)},
             'races':sorted(latest,key=lambda r:(r.get('deadline_jst') or '99:99',r['key']))}
    if read_json(root/'predictions_latest.json')!=payload:
        write_json(root/'predictions_latest.json',payload)


@lru_cache(maxsize=1)
def history_state(raw):
    return load_history(raw)


def audit(root, races, issues):
    """Count every scheduled race, including unknown cutoffs and late observations."""
    now=datetime.now(JST)
    slots=(20,15,9,8)
    required={20:('racelist','beforeinfo'),15:('odds3f','odds3t'),
              9:('odds3f','odds3t','beforeinfo'),8:('odds3f','odds3t')}
    policy=read(root/'collection_policy.json',{})
    if policy.get('version')=='deadline-first-v1':
        slots=(20,15,10,8)
        required={20:('racelist','beforeinfo','odds3f','odds3t'),15:('odds3f','odds3t'),
                  10:('odds3f','odds3t'),8:('odds3f','odds3t','beforeinfo')}
    elif policy.get('version')=='exhibition-first-v3':
        slots=(20,15,10,8)
        required={20:('racelist','beforeinfo','odds3f','odds3t'),15:('odds3f','odds3t'),
                  10:('odds3f','odds3t'),8:('odds3f','odds3t','beforeinfo')}
    # Read the persisted policy rather than silently dropping new slot versions.
    policy_slots=policy.get('slots')
    policy_required=policy.get('required_pages')
    if isinstance(policy_slots,dict) and isinstance(policy_required,dict) and policy_slots:
        try:
            declared={int(n):tuple(p) for n,p in policy_slots.items()
                      if isinstance(p,list) and all(isinstance(x,str) for x in p)}
            req={int(n):tuple(p) for n,p in policy_required.items()
                 if isinstance(p,list) and all(isinstance(x,str) for x in p)}
            if (len(declared)==len(policy_slots) and set(declared)==set(req)
                    and all(0<n<=60 and req[n] and set(req[n])<=set(declared[n]) for n in declared)):
                slots=tuple(sorted(declared,reverse=True))
                required=req
                optional={n:tuple(p for p in declared[n] if p not in required[n]) for n in slots}
            else:
                raise ValueError('invalid persisted policy')
        except (TypeError,ValueError):
            optional={n:('odds2tf',) if n==8 else ('beforeinfo',) if n==10 else () for n in slots}
    else:
        optional={n:('odds2tf',) if n==8 else ('beforeinfo',) if n==10 else () for n in slots}
    expected_odds={'odds3f':20,'odds3t':120,'odds2tf':15}
    totals={str(n):{} for n in slots}
    coverage={str(n):{'expected':len(races),'on_time':0,'odds_complete':0,
                       'unknown_cutoff':0,'elapsed_without_complete':0,
                       'by_page':{p:{'expected':len(races),'on_time':0,'elapsed_missing':0,'unknown_cutoff':0}
                                  for p in (*required[n], *optional[n])}} for n in slots}
    # Independent exacta diagnostics: the top-level odds2tf matrix is quinella.
    exacta_expected={'-'.join(map(str,t)) for t in permutations(range(1,7),2)}
    for n in slots:
        if 'odds2tf' in (*required[n],*optional[n]):
            coverage[str(n)]['exacta_record']={k:0 for k in (
                'attempt_or_page_record','no_saved_record','complete_positive',
                'complete_before_deadline','complete_in_window','incomplete_with_record',
                'unknown_cutoff','pending')}
    missing=[]
    for key,row in races.items():
        cutoff=row.get('deadline_jst')
        deadline=None
        if cutoff:
            try:
                deadline=datetime.fromisoformat(f'{root.name}T{cutoff}:00+09:00')
            except ValueError:
                pass
        for n in slots:
            c=coverage[str(n)]
            if deadline is None:
                status='deadline_unknown'
                c['unknown_cutoff']+=1
                if 'exacta_record' in c: c['exacta_record']['unknown_cutoff']+=1
                for stat in c['by_page'].values(): stat['unknown_cutoff']+=1
            else:
                planned=deadline-timedelta(minutes=n)
                path=root/'timed'/key/f'{deadline:%H%M}-{n:02}.json'
                record=read(path,{})
                pages=record.get('pages',{})
                if 'exacta_record' in c:
                    a=c['exacta_record']
                    page=pages.get('odds2tf') or {}
                    logged=any(isinstance(x,dict) and x.get('page')=='odds2tf'
                               for x in record.get('attempts',[]))
                    if page or logged:
                        a['attempt_or_page_record']+=1
                        q=(page.get('exacta') or {}).get('odds') or {}
                        ok=(isinstance(q,dict) and set(q)==exacta_expected
                            and all(type(v) in (int,float) and np.isfinite(v) and v>0 for v in q.values()))
                        if ok:
                            a['complete_positive']+=1
                            try:
                                t=datetime.fromisoformat(page['exacta']['fetched_at'])
                                a['complete_before_deadline']+=int(t<deadline)
                                a['complete_in_window']+=int(planned<=t<=planned+timedelta(seconds=55) and t<deadline)
                            except (KeyError,TypeError,ValueError):
                                pass
                        else:
                            a['incomplete_with_record']+=1
                    elif now<=planned+timedelta(seconds=55):
                        a['pending']+=1
                    else:
                        a['no_saved_record']+=1
                def on_time(page):
                    p=pages.get(page,{})
                    try:
                        fetched=datetime.fromisoformat(p['fetched_at'])
                        return (p.get('status')=='saved' and planned<=fetched<=planned+timedelta(seconds=55)
                                and fetched<deadline)
                    except (KeyError,TypeError,ValueError):
                        return False
                def complete_odds(page):
                    odds=pages.get(page,{}).get('odds',{})
                    return (on_time(page) and len(odds)==expected_odds[page]
                            and all(isinstance(v,(int,float)) and not isinstance(v,bool)
                                    and np.isfinite(v) and v>0 for v in odds.values()))
                for page,stat in c['by_page'].items():
                    ok=complete_odds(page) if page in expected_odds else on_time(page)
                    if ok: stat['on_time']+=1
                    elif now>planned+timedelta(seconds=55): stat['elapsed_missing']+=1
                odds_pages=[p for p in required[n] if p in expected_odds]
                if odds_pages and all(complete_odds(p) for p in odds_pages):
                    c['odds_complete']+=1
                if all(on_time(p) for p in required[n]) and all(complete_odds(p) for p in odds_pages):
                    status='complete'
                    c['on_time']+=1
                elif now<planned:
                    status='pending'
                elif now<=planned+timedelta(seconds=55) and record.get('status')!='missed':
                    status='in_window'
                elif record.get('status')=='complete':
                    status='incomplete_or_late'
                elif record.get('status')=='partial':
                    status='partial'
                else:
                    status='missed'
                if now>planned+timedelta(seconds=55) and status!='complete':
                    c['elapsed_without_complete']+=1
            stats=totals[str(n)]
            stats[status]=stats.get(status,0)+1
            if status not in {'complete','pending','in_window'}:
                missing.append({'key':key,'slot':n,'deadline':cutoff,'status':status})
    return {'date':root.name,'race_count':len(races),'slots':totals,'coverage':coverage,
            'missing_slots':missing,'issues':issues,
            'results_saved':len(list((root/'results').glob('*.json')))}

