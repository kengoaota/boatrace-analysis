"""Recognize a complete five-starter market using only a committed T-15 book."""
from datetime import datetime
from hashlib import sha256
from itertools import permutations, combinations
from math import isfinite
import json

LANES = '123456'
SPACES = {
    'odds3t': {'-'.join(t) for t in permutations(LANES, 3)},
    'odds3f': {'-'.join(t) for t in combinations(LANES, 3)},
    'odds2tf': {'-'.join(t) for t in combinations(LANES, 2)},
}
ROUTE = 'five-market-8-v1'


def five_market(raw, key, cut, saved, now):
    """Require complete ordered and unordered triple grids for the same five lanes."""
    try:
        sec = cut.timestamp()
        if not saved or not 0 < saved <= min(now, sec-300):
            return
        if raw['slot'] != 15 or datetime.fromisoformat(raw['deadline']) != cut:
            return
        minute = 8 if saved <= sec-480 else 5
        venue, race = key.split('-')
        absent = None
        proof = {}
        for market in ('odds3t','odds3f'):
            space = SPACES[market]
            p = raw['pages'][market]
            expected = (f'https://www.boatrace.jp/owpc/pc/race/{market}?hd={cut:%Y%m%d}'
                        f'&jcd={venue}&rno={int(race)}')
            if (p['page'] != market or p['source'] != expected or p['status'] != 'partial'
                    or p.get('closing') or datetime.fromisoformat(p['deadline']) != cut):
                return
            fetched = datetime.fromisoformat(p['fetched_at']).timestamp()
            pub = datetime.fromisoformat(p['publisher_at']).timestamp()
            if not (840 <= sec-fetched <= 960 and 840 <= sec-pub <= 1020 and pub <= fetched <= saved):
                return
            odds = p['odds']
            if odds.keys() != space or p['expected_quotes'] != len(space):
                return
            active = {t for t, v in odds.items() if v is not None}
            if (len(active) != p['valid_quotes'] or not all(
                    type(odds[t]) in (int, float) and isfinite(odds[t]) and odds[t] >= 1 for t in active)):
                return
            missing = set(LANES) - set(''.join(active))
            if len(missing) != 1:
                return
            lane = missing.pop()
            if (absent and absent != lane) or active != {t for t in space if lane not in t}:
                return
            absent = lane
            proof[market] = [fetched, pub, odds]
        # Pair prices are optional. An active quote for the excluded lane vetoes this route.
        pairs = raw['pages'].get('odds2tf') or {}
        if pairs:
            if pairs.get('closing') or any(absent in t and v is not None for t,v in pairs['odds'].items()):
                return
            proof['odds2tf'] = pairs['odds']
        book = {k.replace('-', ''): v for k,v in proof['odds3t'][2].items() if v is not None}
        picks = sorted(book, key=lambda t: (book[t],t))[:8]
        if len(book) != 60 or len(picks) != 8:
            return
        digest = sha256(json.dumps([key, saved, proof], sort_keys=True, allow_nan=False).encode()).hexdigest()
        return dict(route=ROUTE, excluded=absent, m=minute, p=picks, book=True,
                    odds={t:book[t] for t in picks}, ranks={t:i for i,t in enumerate(picks,1)},
                    hash=digest, observed=saved)
    except (AttributeError, KeyError, ValueError, TypeError, OverflowError, OSError):
        return
