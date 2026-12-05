"""Independent 10-minute comparison reference; never overwrite the 8-minute or formal records."""
from datetime import datetime, timedelta
import os

from .comparison import build, exact_record
from .runtime import JST, read, write_json, history_state
from .trifecta import MODES, SOURCE_MODELS, candidate, quant_sources, unavailable

POLICY = 'five-way-reference-10min-v1'


def compute(root, key, entry, record, selected, quant, cutoff, now, history, preview_record=None):
    if not exact_record(record, cutoff, now, slot=10):
        return None
    odds = record['pages']['odds3t']
    methods = {}
    try:
        primary = build(root, key, entry, record, selected, cutoff, history, now, slot=10, preview_record=preview_record) if entry.get('status') == 'saved' else None
    except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
        primary = None
        primary_reason = 'primary calculation unavailable: ' + type(exc).__name__
    else:
        primary_reason = 'entry or model candidate unavailable'
    sources = (primary or {}).get('methods', {})
    sources.update(quant_sources(quant, key, cutoff, now))
    for mode in MODES:
        src = sources.get(mode)
        try:
            if isinstance(src, dict) and (mode == 'quant_weekly' or src.get('model') == SOURCE_MODELS[mode]):
                at = quant['calculated_at'] if mode.startswith('quant_') else primary['calculated_at']
                ordered = candidate(mode, src, odds['odds'], at, 10)
                trio = {k: src.get(k) for k in ('combination','probability','observed_odds','expected_return','decision','reason','monthly','prior_method_monthly')}
                trio['model'] = SOURCE_MODELS[mode]
                if trio['combination']:
                    trio['observed_odds'] = record['pages']['odds3f']['odds'].get(trio['combination'])
                    if mode.startswith('quant_'):
                        trio['decision'] = 'hold'
                        trio['reason'] = 'research reference only'
                        trio['expected_return'] = None
                methods[mode] = dict(trio=trio, trifecta=ordered, status='available' if ordered.get('combination') else 'unavailable')
                continue
            reason = ((src or {}).get('reason') or primary_reason) if mode in MODES[:3] else 'verified quant candidate not yet available'
            if mode == 'quant_weekly':
                weekly = quant.get('weekly_prediction') or {}
                if sources.get('quant_fixed') is not None and isinstance(weekly, dict):
                    reason = 'weekly policy: ' + str(weekly.get('status') or 'plan/candidate not published')
            methods[mode] = dict(trio=unavailable(mode, reason), trifecta=unavailable(mode, reason), status='unavailable')
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            reason = 'method calculation unavailable: ' + type(exc).__name__
            methods[mode] = dict(trio=unavailable(mode, reason), trifecta=unavailable(mode, reason), status='unavailable')
    return dict(key=key, policy=POLICY, quality='reference', slot=10,
                cutoff=cutoff.isoformat(), calculated_at=now.isoformat(),
                odds_at=odds['fetched_at'], publisher_at=odds['publisher_at'], methods=methods)


def tick(root, quant, clock=lambda: datetime.now(JST)):
    entries = []
    selected = {x['key']: x for x in read(root/'research_venue_latest_v2.json', {}).get('races', [])}
    for key, race in read(root/'schedule.json', {}).get('races', {}).items():
        hhmm = race.get('deadline_jst')
        if not hhmm:
            continue
        try:
            cut = datetime.fromisoformat(f'{root.name}T{hhmm}:00+09:00')
        except ValueError:
            continue
        now = clock()
        rev = cut.strftime('%H%M')
        path = root/'five_way_10min'/key/f'{rev}.json'
        old = read(path, {})
        row = old
        if race.get('status') == 'scheduled' and cut-timedelta(minutes=12) <= now < cut:
            quant.refresh()
        if race.get('status') == 'scheduled' and cut-timedelta(minutes=10) <= now <= cut-timedelta(minutes=8, seconds=30):
            rec = read(root/'timed'/key/f'{rev}-10.json', {})
            if exact_record(rec, cut, now, slot=10) and not all(old.get('methods', {}).get(m, {}).get('status') == 'available' for m in MODES):
                entry = read(root/'morning_entries'/f'{key}.json', {})
                if entry.get('status') != 'saved':
                    entry = read(root/'recovery_entries'/f'{key}.json', {})
                if entry.get('status') != 'saved':
                    entry = rec.get('pages', {}).get('racelist', {})
                through, history = history_state(os.environ.get('BOATRACE_RAW'))
                if not through or through < cut.strftime('%Y%m%d'):
                    q = quant.read(root.name, key, rev)
                    fresh = compute(root, key, entry, rec, selected.get(key), q, cut, clock(), history,
                                    preview_record=read(root/'timed'/key/f'{rev}-20.json', {}))
                    if fresh and (not old or old.get('odds_at') == fresh['odds_at']):
                        for mode in MODES:
                            prev = old.get('methods', {}).get(mode, {})
                            if prev.get('status') == 'available':
                                fresh['methods'][mode] = prev
                            elif fresh['methods'][mode]['status'] == 'available':
                                fresh['methods'][mode]['recorded_at'] = fresh['calculated_at']
                        if not old or fresh['methods'] != old.get('methods'):
                            row = fresh
                            write_json(path, row)
        if row:
            entries.append(row)
    out = dict(date=root.name, policy=POLICY, quality='reference', slot=10,
               races=sorted(entries, key=lambda x: (x['cutoff'], x['key'])))
    target = root/'five_way_10min_latest.json'
    if read(target) != out:
        write_json(target, out)
