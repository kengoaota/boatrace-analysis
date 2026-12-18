"""Five-method ordered reference: preserve each model's trio and split its mass by the exact-8 market.
No purchase decisions, payment, live odds requests, or edits to existing trio records.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import permutations
import json
import math
import os
import re
import subprocess
import time
import unicodedata

from .comparison import exact_record, month_labels, trend
from race_json import read_json
from .runtime import JST, KEYS, read, write_json

POLICY = 'five-way-trifecta-market-order-v1'
MODES = ('previous', 'current', 'new', 'quant_fixed', 'quant_weekly')
REF = 'refs/remotes/origin/trifecta-quant-shadow'
SOURCE_MODELS = dict(previous='v0.3-E-independent-weather-free', current='v0.3-fixed-weather-free',
                     new='research-selected-v2', quant_fixed='quant-v3.0-fixed-rule',
                     quant_weekly='quant-v3.0-weekly-venue')
ORDER = {key: ['-'.join(p) for p in permutations(key.split('-'))] for key in KEYS}


def unavailable(mode, reason):
    return dict(model=SOURCE_MODELS[mode], combination=None, decision='hold', reason=reason)


def candidate(mode, source, odds, source_at, source_slot):
    if not isinstance(source, dict):
        return unavailable(mode, 'source candidate unavailable')
    key = source.get('combination')
    prob = source.get('probability')
    if (key not in ORDER or isinstance(prob, bool) or not isinstance(prob, (float, int))
            or not 0 < prob <= 1 or source.get('fallback')):
        return unavailable(mode, 'valid pre-cutoff trio probability unavailable')
    quotes = [odds.get(k) for k in ORDER[key]]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in quotes):
        return unavailable(mode, 'ordered quotes incomplete')
    # Inverse-odds weights conditional on this trio. Not a native or independently
    # calibrated rank model. Select the most probable order, not the highest quote.
    inv = [1 / x for x in quotes]
    j = max(range(6), key=inv.__getitem__)
    conditional = inv[j] / sum(inv)
    p = prob * conditional
    return dict(model=SOURCE_MODELS[mode], combination=ORDER[key][j], probability=p,
                observed_odds=quotes[j], expected_return=p * quotes[j],
                expectation_kind='trio_probability_times_market_order_share_times_observed_odds',
                trio_combination=key, trio_probability=prob, order_given_trio=conditional,
                source_at=source_at, source_slot=source_slot,
                source_method=source.get('method') or source.get('expert') or source.get('rule'),
                history_through=source.get('history_through'),history_status=source.get('history_status'),probability_kind=source.get('probability_kind'),weekly_reference_only=bool(source.get('weekly_reference_only')),
                decision='hold', reason='stale history / unvalidated reference only' if source.get('history_status')=='stale_reference' or source.get('probability_kind')=='unvalidated_raw_reference' or source.get('weekly_reference_only') else 'reference only; ordered method not prospectively validated')


def quant_sources(q, key, cutoff, now):
    try:
        at = datetime.fromisoformat(q['calculated_at'])
        saved = datetime.fromisoformat(q['save_attempt_at'])
        found = datetime.fromisoformat(q['cutoff'])
        quotes = [datetime.fromisoformat(x) for x in q['odds_fetched_at']]
        expected=cutoff.date()-timedelta(days=1)
        through=datetime.fromisoformat(q['history_through']).date()
        full=q['quality']=='prospective_research_only' and through==expected
        stale=(q['quality']=='stale_history_reference' and q.get('history_mode')=='stale_complete_BK_prefix'
               and 1<=(expected-through).days<=2 and not q.get('virtual_rule_pass'))
        try:
            source_slot=int(q.get('timed_slot', q.get('source_slot', 10)))
        except (TypeError, ValueError):
            return {}
        if source_slot == 8:
            lower, upper = timedelta(minutes=7), timedelta(minutes=9)
        elif source_slot == 10:
            lower, upper = timedelta(minutes=9), timedelta(minutes=12)
        else:
            return {}
        # The odds fetch must stay in the declared 8/10-minute source
        # window. Calculation/publication may be delayed by lane integration,
        # but it is still valid only while the record is saved before cutoff.
        if (q['key'] != key or q['model'] != SOURCE_MODELS['quant_fixed']
                or not (full or stale) or not q['research_only']
                or found != cutoff or not at <= saved <= now < cutoff
                or len(quotes) != 2 or any(not lower <= cutoff-t <= upper
                                          or t > at for t in quotes)):
            return {}
        weekly = q.get('weekly_prediction') or {}
        row = weekly.get('candidate')
        ref=False
        rule=weekly.get('rule')
        if not isinstance(row,dict) or weekly.get('status')!='research_candidate':
            row=weekly.get('reference_candidate');rule=weekly.get('reference_rule');ref=True
        return {'quant_fixed': q, 'quant_weekly': ({**row,'rule':rule,'history_through':q['history_through'],
                'history_status':'stale_reference' if stale else 'complete_BK','weekly_reference_only':ref}
                if isinstance(row,dict) and weekly.get('model')==SOURCE_MODELS['quant_weekly'] and rule else None)}
    except (KeyError, TypeError, ValueError):
        return {}


def build(key, record, primary, quant, cutoff, now):
    if not exact_record(record, cutoff, now, allow_late_calculation=True):
        return None
    odds_page = record['pages']['odds3t']
    methods = {m:unavailable(m, 'verified source candidate unavailable') for m in MODES}
    try:
        at = datetime.fromisoformat(primary['calculated_at'])
        if (primary.get('exact8') and primary.get('cutoff') == cutoff.isoformat()
                and cutoff-timedelta(minutes=8) <= at <= now < cutoff):
            for mode in MODES[:3]:
                source = primary['methods'].get(mode)
                if isinstance(source, dict) and source.get('model') == SOURCE_MODELS[mode]:
                    recorded = datetime.fromisoformat(source.get('recorded_at',at.isoformat()))
                    if at <= recorded <= now < cutoff:
                        methods[mode] = candidate(mode, source, odds_page['odds'], recorded.isoformat(), 8)
    except (KeyError, TypeError, ValueError):
        pass
    for mode, source in quant_sources(quant, key, cutoff, now).items():
        try:
            source_slot = int(quant.get('timed_slot', quant.get('source_slot', 10)))
        except (TypeError, ValueError):
            source_slot = 10
        methods[mode] = candidate(mode, source, odds_page['odds'], quant['calculated_at'], source_slot)
    return dict(key=key, cutoff=cutoff.isoformat(), calculated_at=now.isoformat(),
                odds_at=odds_page['fetched_at'], publisher_at=odds_page['publisher_at'],
                slot=8, policy=POLICY, quality='reference', methods=methods)


def settle(combo, raw):
    """Return (payout yen, hit flag, refund flag) or None if not verifiable."""
    tables = raw.get('tables', [])
    if raw.get('status') == 'cancelled':
        return 100, 0, 1
    if raw.get('status') != 'confirmed':
        return None
    refunded = set()
    winners = {}
    for table in tables:
        if not table:
            continue
        header = [unicodedata.normalize('NFKC', str(x)).strip() for x in table[0]]
        if header == ['返還']:
            refunded.update(re.findall('[1-6]', ' '.join(str(c) for row in table[1:] for c in row)))
            continue
        market = ''
        for row in table:
            cells = [unicodedata.normalize('NFKC', str(x)).strip() for x in row]
            if not cells:
                continue
            if re.fullmatch(r'[2-3]連[単複]|拡連複|単勝|複勝',cells[0]):
                market = cells[0]
                cells = cells[1:]
            elif not cells[0]:
                cells = cells[1:]
            if market != '3連単' or len(cells) < 2:
                continue
            order, paid = cells[:2]
            numbers = re.findall('[1-6]', order)
            amount = re.sub('[^0-9]', '', paid)
            if len(numbers) == len(set(numbers)) == 3 and amount and int(amount) > 0:
                winners['-'.join(numbers)] = int(amount)
    if set(combo.split('-')) & refunded:
        return 100, 0, 1
    return ((winners[combo],1,0) if combo in winners else (0,0,0)) if winners else None


def scored(root,provisional=False):
    schedule = read(root/'schedule.json', {}).get('races', {})
    for key, info in schedule.items():
        hhmm = (info.get('deadline_jst') or '').replace(':','')
        if not hhmm:
            continue
        p = read(root/'trifecta_reference'/key/f'{hhmm}.json', {})
        result = read(root/'results'/f'{key}.json', {})
        if p.get('policy') != POLICY or p.get('slot') != 8 or not result:
            continue
        try:
            cut = datetime.fromisoformat(f"{root.name}T{info['deadline_jst']}:00+09:00")
            if datetime.fromisoformat(p['cutoff']) != cut or not (
                    cut-timedelta(minutes=8) <= datetime.fromisoformat(p['calculated_at']) < cut
                    <= datetime.fromisoformat(result['fetched_at'])):
                continue
        except (KeyError, ValueError, TypeError):
            continue
        for mode in MODES:
            m = p['methods'].get(mode,{})
            is_provisional=(m.get('history_status')=='stale_reference' or m.get('probability_kind')=='unvalidated_raw_reference' or bool(m.get('weekly_reference_only')))
            if is_provisional!=provisional:continue
            combo = m.get('combination')
            if not combo:
                continue
            try:
                if not datetime.fromisoformat(m['recorded_at']) < cut:
                    continue
            except (KeyError, ValueError, TypeError):
                continue
            outcome = settle(combo,result)
            if outcome is not None:
                paid,hit,refund = outcome
                yield dict(key=key, mode=mode, combination=combo, stake=100, revenue=paid,
                           hit=hit, refund=refund, profit=paid-100)


@lru_cache(maxsize=4)
def monthly(parent, day):
    totals = defaultdict(Counter)
    labels = month_labels(day)
    for path in parent.glob('????-??-??'):
        if path.name >= str(day) or path.name[:7] not in labels:
            continue
        for x in scored(path):
            totals[x['key'][:2],x['mode'],path.name[:7]].update(
                bets=1, stake=100, revenue=x['revenue'], hits=x['hit'], refunds=x['refund'])
    return totals


def save(root, key, record, primary, quant, cutoff, now):
    path = root/'trifecta_reference'/key/f'{cutoff:%H%M}.json'
    old = read_json(path, {})
    if old.get('policy') == POLICY and all(m.get('combination') for m in old['methods'].values()):
        return old
    p = build(key, record, primary, quant, cutoff, now)
    if p is None:
        return old or None
    if old.get('policy') == POLICY and old.get('odds_at') != p['odds_at']:
        return old
    labels = month_labels(cutoff.date())
    for mode, m in p['methods'].items():
        prior = old.get('methods', {}).get(mode,{})
        if prior.get('combination'):
            p['methods'][mode] = prior
        elif m.get('combination'):
            counts = monthly(root.parent,cutoff.date())
            months = {}
            for label in labels:
                row = counts.get((key[:2],mode,label), {})
                stake = row.get('stake',0)
                months[label] = dict(roi=100*row['revenue']/stake if stake else None,
                                     stake=stake, bets=row.get('bets',0), revenue=row.get('revenue',0))
            m.update(recorded_at=now.isoformat(), monthly=dict(months=months, **trend(months)))
    if not old or p['methods'] != old.get('methods'):
        if old:
            p['calculated_at'] = old['calculated_at']
        write_json(path,p)
        return p
    return old


class QuantRef:
    """Read-only GitHub sidecar fetch, isolated from collector/ref and never blocking scoring."""
    def __init__(self, enabled):
        self.enabled=enabled
        self.next_at=0
        self.proc=None

    def refresh(self):
        if not self.enabled or time.monotonic() < self.next_at:
            return
        if self.proc is not None and self.proc.poll() is None:
            return
        self.next_at=time.monotonic()+30
        try:
            cmd=['timeout','12s','git','fetch','--quiet','--depth=1',
                '--no-write-fetch-head','origin',f'+refs/heads/quant-shadow-results:{REF}']
            if lock:=os.environ.get('BOATRACE_GIT_LOCK'):
                cmd=['flock','-n',lock,*cmd]
            self.proc=subprocess.Popen(cmd,
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError:
            pass

    def read(self, day, key, revision):
        if not self.enabled:
            return {}
        for folder in ('races','stale_races'):
            try:
                result=subprocess.run(['git','show',f'{REF}:shadow/{day}/{folder}/{key}-{revision}.json'],
                    capture_output=True,timeout=1,check=True,text=True)
                return json.loads(result.stdout)
            except (subprocess.SubprocessError,OSError,ValueError):
                continue
        return {}


def tick(root, quant, clock=lambda:datetime.now(JST)):
    entries=[]
    for key, r in read_json(root/'schedule.json', {}).get('races', {}).items():
        d=r.get('deadline_jst')
        if not d:
            continue
        try:
            cut=datetime.fromisoformat(f'{root.name}T{d}:00+09:00')
        except ValueError:
            continue
        now=clock()
        rev=cut.strftime('%H%M')
        path=root/'trifecta_reference'/key/f'{rev}.json'
        p=read_json(path)
        if (r.get('status') == 'scheduled' and cut-timedelta(minutes=12) <= now < cut
                and (not p or any(not p.get('methods',{}).get(m,{}).get('combination') for m in MODES[3:]))):
            quant.refresh()
        if r.get('status') == 'scheduled' and cut-timedelta(minutes=8) <= now < cut:
            rec=read_json(root/'timed'/key/f'{rev}-08.json',{})
            primary=read_json(root/'comparison_weather_free'/key/f'{rev}.json',{})
            q=quant.read(root.name,key,rev) if not p or any(
                not p['methods'][m].get('combination') for m in MODES[3:]) else {}
            p=save(root,key,rec,primary,q,cut,clock())
        if p:
            entries.append(p)
    target=root/'trifecta_latest.json'
    data=dict(date=root.name, policy=POLICY, slot=8, methods=list(MODES),
              races=sorted(entries,key=lambda p:(p['cutoff'],p['key'])))
    if read_json(target) != data:
        write_json(target,data)


def evaluation_coverage(root, rows, provisional_rows):
    """Audit missing predictions and compare methods only on identical settled races."""
    schedule=read(root/'schedule.json',{}).get('races',{})
    confirmed=set()
    for key in schedule:
        result=read(root/'results'/f'{key}.json',{})
        if result.get('status') in ('confirmed','cancelled'):
            confirmed.add(key)
    def cohort_metrics(items):
        stake=sum(x['stake'] for x in items)
        revenue=sum(x['revenue'] for x in items)
        return dict(settled=len(items),stake=stake,revenue=revenue,
                    hits=sum(x['hit'] for x in items),refunds=sum(x['refund'] for x in items),
                    roi=100*revenue/stake if stake else None)
    formal={m:{x['key']:x for x in rows if x['mode']==m} for m in MODES}
    provisional={m:{x['key']:x for x in provisional_rows if x['mode']==m} for m in MODES}
    pairs={}
    for i,m in enumerate(MODES):
        for n in MODES[i+1:]:
            shared=sorted(formal[m].keys() & formal[n].keys())
            pairs[f'{m}:{n}']=dict(shared=len(shared),
                metrics={k:cohort_metrics([formal[k][r] for r in shared]) for k in (m,n)})
    return dict(scheduled=len(schedule),results_confirmed=len(confirmed),
                by_method={m:dict(formal=len(formal[m]),provisional=len(provisional[m]),
                    confirmed_without_scored_prediction=len(confirmed-(formal[m].keys()|provisional[m].keys())),
                    confirmed_formal_coverage_pct=100*len(confirmed & formal[m].keys())/len(confirmed) if confirmed else None,
                    formal_by_venue=dict(Counter(k[:2] for k in formal[m]))) for m in MODES},
                formal_matched_pairs=pairs)


def score_to_file(root):
    rows=list(scored(root))
    totals={m:dict(settled=0,stake=0,revenue=0,hits=0,refunds=0) for m in MODES}
    for x in rows:
        a=totals[x['mode']]
        for k,v in dict(settled=1,stake=x['stake'],revenue=x['revenue'],
                        hits=x['hit'],refunds=x['refund']).items():
            a[k]+=v
    for a in totals.values():
        a.update(roi=100*a['revenue']/a['stake'] if a['stake'] else None,
                 profit=a['revenue']-a['stake'])
    p=root/'trifecta_backtest_day.json'
    provisional_rows=list(scored(root,provisional=True))
    data=dict(date=root.name, policy=POLICY, research_only=True, stake_per_candidate=100,
              metrics=totals, races=rows, provisional_races=provisional_rows,
              coverage=evaluation_coverage(root,rows,provisional_rows))
    if read(p) != data:
        write_json(p,data)
