"""One saved trifecta per race. No training, network access or order placement."""
from datetime import datetime, timedelta, timezone
import json
import re

JST = timezone(timedelta(hours=9))
POLICY = 'adaptive-one-v1'
MODES = ('I', 'X20')
# Automatic switching is disabled. Keep the current production candidate fixed.
FIXED_MODE = 'I'
VENUES = {'05','07','09','10','17','20','23'}


def stamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError('missing timezone')
    return t.astimezone(JST)


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def sources(root):
    # Stable return shape for the X20 bridge; retired three-boat methods are
    # no longer live inputs.
    return {}, {}


def candidate(mode, x, indexes, limit, historical=False):
    cut = stamp(x['cutoff'])
    key = x['key']
    src = x
    if mode == 'I':
        src = x.get('optimized_i') or {}
        if src.get('policy') == 'x20-venue-first-v1':
            ticket = src['ticket']
        elif historical and x.get('production_axis8', {}).get('policy') == 'venue-2pp-zero-excluded-v1':
            # Only the original frequency-ordered basket has the same first ticket.
            src = x['production_axis8']
            ticket = src['tickets'][0]
        else:
            return None
    elif mode == 'X20':
        ticket = x['trifecta']
    else:
        src = indexes[0 if mode == 'odds_free' else 1].get(key, {})
        if not src.get('calculated_at') or stamp(src['cutoff']) != cut:
            return None
        ticket = (src['methods']['current']['combination'] if mode == 'odds_free'
                  else src['trifecta'])
    t = stamp(src['calculated_at'])
    ticket = ticket.replace('-', '')
    if (t.date() == cut.date() and t < cut and t <= limit
            and re.fullmatch('[1-6]{3}', ticket) and len(set(ticket)) == 3):
        return ticket, t.isoformat()


def settled(root, schedule, x, indexes, now):
    key = x['key']
    cut = stamp(x['cutoff'])
    if (x.get('status') != 'saved' or cut.date() != now.date() or cut >= now
            or schedule[key]['deadline_jst'] != cut.strftime('%H:%M')):
        return
    result = read(root / 'results' / (key + '.json'))
    if (result.get('status') != 'confirmed' or not cut <= stamp(result['fetched_at']) <= now
            or (int(result['venue']), int(result['race'])) != tuple(map(int, key.split('-')))):
        return
    tables = result['tables']
    if any(any(row) for table in tables if table and table[0] == ['返還'] for row in table[1:]):
        return
    wins = [r for table in tables for r in table if r and r[0] == '3連単']
    if len(wins) != 1:
        return
    winner = re.sub(r'\D', '', wins[0][1])
    paid = int(re.sub(r'\D', '', wins[0][2]))
    if not re.fullmatch('[1-6]{3}', winner) or len(set(winner)) != 3 or paid < 100:
        return
    tickets = [candidate(m, x, indexes, now, historical=True) for m in MODES]
    if all(tickets):
        return {m: paid if choice[0] == winner else 0 for m, choice in zip(MODES, tickets)}


def decide(rows, incumbent, paused=False):
    n = len(rows)
    metrics = {}
    for m in MODES:
        returns = [row[m] for row in rows]
        total = sum(returns)
        metrics[m] = dict(hits=sum(v > 0 for v in returns), profit=total-100*n,
                          roi=round(total/n, 3) if n else None,
                          trimmed=round((total-max(returns))/(n-1), 3) if n > 1 else None)
    if n < 20:
        return incumbent, metrics, 'pause' if paused else 'insufficient'
    rising = []
    for m, values in metrics.items():
        before = [r[m] for r in rows[-20:-10]]
        recent = [r[m] for r in rows[-10:]]
        delta = (sum(recent)-sum(before))/10
        trimmed = (sum(recent)-max(recent))/9
        hits = sum(v > 0 for v in recent)
        values.update(previous10=sum(before)/10, recent10=sum(recent)/10,
                      recent_hits=hits, recent_trimmed=round(trimmed, 3), gain=delta)
        if values['hits'] >= 3 and hits >= 2 and delta >= 10 and trimmed >= 100:
            rising.append(m)
    current = metrics[incumbent]
    if not paused:
        rising = [m for m in rising if m == incumbent or
                  metrics[m]['recent_trimmed'] >= current['recent_trimmed'] + 10]
    if rising:
        leader = max(rising, key=lambda m: (metrics[m]['recent_trimmed'], metrics[m]['profit']))
        return leader, metrics, 'resume_trend' if paused else 'uptrend'
    if paused:
        recovered = [m for m in MODES if metrics[m]['hits'] >= 3
                     and metrics[m]['trimmed'] >= 100 and metrics[m]['gain'] > 0]
        if recovered:
            return max(recovered, key=lambda m: metrics[m]['trimmed']), metrics, 'resume_daily'
        return incumbent, metrics, 'pause'
    if all(v['roi'] < 95 for v in metrics.values()):
        return incumbent, metrics, 'pause'
    if metrics[incumbent]['roi'] >= 95:
        return incumbent, metrics, 'hold'
    choices = [m for m in MODES if metrics[m]['hits'] >= 3
               and metrics[m]['trimmed'] >= 100 and metrics[m]['gain'] > 0
               and metrics[m]['trimmed'] >= metrics[incumbent]['trimmed'] + 10]
    if not choices:
        return incumbent, metrics, 'no_robust_leader'
    return max(choices, key=lambda m: (metrics[m]['trimmed'], metrics[m]['profit'])), metrics, 'switch'


def review(root, dest, schedule, prior, indexes, now, sha, put):
    folder = dest / 'adaptive_trend_reviews'
    slot = now.strftime('%H') + ('30' if now.minute >= 30 else '00')
    path = folder / (slot + '.json')
    if path.exists():
        return read(path)
    previous = sorted(p for p in folder.glob('????.json') if p.stem < slot)
    if not previous:
        previous = sorted(p for p in (dest / 'adaptive_reviews').glob('????.json') if p.stem <= slot)
    last = read(previous[-1]) if previous else {}
    incumbent = last.get('mode', 'I')
    scored = {}
    for key, x in prior.items():
        try:
            score = settled(root, schedule, x, indexes, now)
            if score:
                scored[key] = score
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            continue
    ordered = sorted(scored, key=lambda k: (stamp(prior[k]['cutoff']), k))
    # Keep the selected method fixed. Metrics are still recorded for monitoring,
    # but they never change the saved method or pause its output.
    _, metrics, _ = decide([scored[k] for k in ordered], FIXED_MODE, False)
    mode = FIXED_MODE
    reason = 'fixed_mode'
    report = dict(policy=POLICY, slot=slot, reviewed_at=now.isoformat(), source_sha=sha,
                  previous=FIXED_MODE, mode=mode, reason=reason, n=len(scored),
                  keys=ordered, paused=False, resumed_at=None, metrics=metrics,
                  automatic_switch=False, virtual_only=True)
    put(path, report, immutable=True)
    return read(path)


def freeze(row, report, indexes, sha):
    if row['key'][:2] not in VENUES or not report:
        return
    now = datetime.now(JST)
    cut = stamp(row['cutoff'])
    if not (stamp(report['reviewed_at']).date() == now.date() == cut.date()
            and stamp(report['reviewed_at']) <= now < cut and stamp(row['calculated_at']) <= now):
        return
    if report.get('paused'):
        row['adaptive_skip'] = 'pause'
        return
    mode = report['mode']
    try:
        pick = candidate(mode, row, indexes, now)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        pick = None
    if not pick:
        if report.get('n', 0) >= 20 and report['metrics']['I']['roi'] < 95:
            row['adaptive_skip'] = 'selected_unavailable'
            return
        mode = 'I'
        pick = candidate(mode, row, indexes, now)
    if pick:
        row['adaptive_one'] = dict(policy=POLICY, slot=report['slot'], mode=mode,
            selected=report['mode'], ticket=pick[0], source_at=pick[1], source_sha=sha,
            calculated_at=now.isoformat(), virtual_only=True)

