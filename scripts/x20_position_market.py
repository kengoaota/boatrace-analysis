"""Fixed paired retrospective study. No live ticket or eligibility writes."""
import hashlib
import itertools
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta

VERSION = 'x20-position-market-v1'
START = '2026-12-14'
T = [''.join(p) for p in itertools.permutations('123456', 3)]
BANDS = {'20_50': (20, 50), '50_100': (50, 100), '100_plus': (100, math.inf)}
stamp = datetime.fromisoformat


def choices(q, odds, boats, fixed, free):
    # Pool information across the 20 outcomes sharing a lane at each position.
    inv = [1 / v for v in odds]
    total = sum(inv)
    marginal = defaultdict(float)
    for ticket, v in zip(T, inv):
        for pos, lane in enumerate(ticket):
            marginal[pos, lane] += v / total
    position, form = [], []
    for ticket, prob in zip(T, q):
        market = math.prod(marginal[j, lane] for j, lane in enumerate(ticket))
        score = math.sqrt(prob * market)
        position.append(score)
        boost = 0
        for lane, w in zip(ticket, (1, .7, .4)):
            b = boats.get(lane)
            if b:
                boost += w * (.05 * (b['national3'] - 5) + .03 * (b['motor3'] - 5)
                              + .05 * (3.5 - b['ex_rank']) - .025 * b['st_bucket'])
        form.append(score * math.exp(boost))
    base = fixed[:1] if set(fixed) == set(free) else free if fixed[0] == free[0] else [fixed[0], free[0]]
    normal = {'base': base}
    pool = sorted(set(fixed + free))
    for name, scores in [('position', position), ('form', form)]:
        normal[name] = sorted(pool, key=lambda t: -scores[T.index(t)])[:len(base)]
    result = {'normal': normal}
    for band, (lo, hi) in BANDS.items():
        ids = [i for i, v in enumerate(odds) if lo <= v < hi]
        if len(ids) < 2:
            continue
        variants = {}
        for name, scores in [('base', q), ('position', position), ('form', form)]:
            ranked = [T[i] for i in sorted(ids, key=lambda i: -scores[i])]
            variants[name] = ranked[:2]
        first = ranked[0]
        second = next((t for t in ranked if t[0] != first[0]), ranked[1])
        variants['different_first'] = [first, second]
        result[band] = variants
    return result


def evaluate(row, replay, cache):
    if not replay or any(row[h] != replay[h] for h in ('prediction_sha256', 'result_sha256')):
        return {'skip': 'unpaired'}
    if not cache or not cache.get('market'):
        return {'skip': 'no_market'}
    m = cache['market']
    cut = stamp(cache['cutoff'])
    decision = cut - timedelta(minutes=9)
    if (cache['prediction_sha256'] != row['prediction_sha256']
            or not stamp(m['published_at']) <= stamp(m['odds_at']) <= decision
            or stamp(cache['forecast_at']) > decision or stamp(row['result_at']) < cut):
        return {'skip': 'source_or_time'}
    q, odds = row['q'], m['quotes']
    if (len(q) != 120 or len(odds) != 120 or abs(sum(q)-1) > 1e-6
            or any(not math.isfinite(v) or v <= 0 for v in odds)
            or any(not math.isfinite(v) or v < 0 for v in q)):
        return {'skip': 'invalid_vector'}
    src = replay['results']
    picks = choices(q, odds, row['boats'], src['A_fixed_2']['tickets'], src['E_unrestricted_2']['tickets'])
    refunds = set(map(str, row['refunded']))
    scores = {}
    for band, variants in picks.items():
        scores[band] = {}
        for name, tickets in variants.items():
            win = row['payout'] if row['actual'] in tickets else 0
            refund = 100 * sum(bool(refunds.intersection(t)) for t in tickets)
            scores[band][name] = [len(tickets)*100, win, refund, set(tickets) != set(variants['base'])]
    return dict(scores=scores, cutoff=cache['cutoff'], features=bool(row['boats']))


def metrics(rows):
    stake = sum(r[0] for r in rows)
    wins = sorted((r[1] for r in rows), reverse=True)
    paid = sum(wins) + sum(r[2] for r in rows)
    balance = peak = drawdown = streak = longest = 0
    for cost, win, refund, _ in rows:
        balance += win + refund - cost
        peak = max(balance, peak)
        drawdown = max(drawdown, peak - balance)
        if win:
            streak = 0
        elif refund < cost:
            streak += 1
        longest = max(longest, streak)
    return dict(n=len(rows), hits=sum(w > 0 for w in wins), changed=sum(r[3] for r in rows),
                stake=stake, paid=paid, profit=paid-stake, max_drawdown=drawdown, max_losses=longest,
                hit_pct=round(100*sum(w > 0 for w in wins)/len(rows), 2),
                roi_pct=round(100*paid/stake, 2),
                stress_roi_pct={str(k): round(100*(paid-sum(wins[:k]))/stake, 2) for k in (1, 3)})


def report(root, write):
    target = root / 'x20_position_market_v1.json'
    old = json.loads(target.read_text()) if target.exists() else {}
    version = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
    groups = defaultdict(lambda: defaultdict(list))
    coverage = {}
    for path in sorted(root.glob('20??-??-??/independent120_market_cache_v1.json')):
        folder, day = path.parent, path.parent.name
        files = [path, folder/'axis_candidate_replay_v1.json', folder/'independent120_rank_source_v1.json']
        if not all(f.exists() for f in files):
            coverage[day] = {'missing_input': True}
            continue
        index = folder/'x20_position_market_cache_v1.json'
        cache = json.loads(index.read_text()) if index.exists() else {}
        hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        if cache.get('version') != version:
            cache = {}
        if hashes != cache.get('hashes'):
            markets, replay, source = [json.loads(f.read_text())['races'] for f in files]
            by_key = {r['key']: r for r in replay}
            records = {}
            for row in source:
                k = row['key']
                args = row, by_key.get(k), markets.get(k)
                sha = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
                prior = cache.get('records', {}).get(k, {})
                if prior.get('sha') == sha:
                    records[k] = prior
                    continue
                try:
                    records[k] = dict(evaluate(*args), sha=sha)
                except (ValueError, KeyError, IndexError, TypeError, ArithmeticError):
                    records[k] = dict(skip='invalid_data', sha=sha)
            cache = dict(records=records, hashes=hashes, version=version)
            write(index, cache)
        counts = defaultdict(int)
        phase = 'exploration' if day < START else 'holdout'
        for key, r in sorted(cache['records'].items(), key=lambda item: (item[1].get('cutoff',''), item[0])):
            if 'skip' in r:
                counts[r['skip']] += 1
                continue
            counts['paired'] += 1
            counts['features'] += int(r['features'])
            for band, variants in r['scores'].items():
                for name, values in variants.items():
                    for group in (day, phase):
                        groups[group][band+'/'+name].append(values)
        coverage[day] = dict(counts)
    result = dict(policy=VERSION, version=version, holdout_start=START, retrospective=True,
                  research_only=True, production_eligible=False, coverage=coverage,
                  metrics={g:{k:metrics(v) for k,v in items.items()} for g,items in groups.items()})
    if result != old:
        write(target, result)
    return result


def selftest():
    odds = [50.] * 120
    odds[:3] = [20, 49, 100]
    picks = choices([1/120]*120, odds, {}, ['123','124'], ['124','123'])
    assert picks['normal']['base'] == ['123']
    assert '100_plus' not in picks
    for band in ('20_50','50_100'):
        for tickets in picks[band].values():
            lo, hi = BANDS[band]
            assert len(set(tickets)) == 2 and all(lo <= odds[T.index(t)] < hi for t in tickets)
    assert len({t[0] for t in picks['50_100']['different_first']}) == 2
    assert metrics([[200,0,200,False],[200,500,0,True]])['profit'] == 300
