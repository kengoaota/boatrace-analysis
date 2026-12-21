"""Permissioned secondary source, public rendered odds tables only.

Never synthesize odds or a capture timestamp; historical pages are not live input.
"""
from datetime import datetime, timedelta
from itertools import permutations, combinations
from math import isfinite
from time import monotonic
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo
import re

from early_odds_policy import quote_coverage

JST = ZoneInfo('Asia/Tokyo')
LABELS = {'odds3t': '3連単', 'odds3f': '3連複', 'odds2tf': '2連単・2連複'}
VENUES = ('桐生','戸田','江戸川','平和島','多摩川','浜名湖','蒲郡','常滑','津','三国','びわこ','住之江',
          '尼崎','鳴門','丸亀','児島','宮島','徳山','下関','若松','芦屋','福岡','唐津','大村')
PROVIDER = 'boatman-ai'
_blocked = False


def stamp(dt):
    return dt.isoformat(timespec='seconds')


def parse_ranked(rows, n, ordered):
    """Parse visible popularity table cells. Require every distinct combination."""
    expected = {'-'.join(x) for x in (permutations('123456', n) if ordered else combinations('123456', n))}
    book = {}
    for row in rows:
        if len(row) != 3 or not re.fullmatch(r'\d+', row[0].strip()):
            continue
        raw = re.sub(r'\s+', '', row[1]).removesuffix('当たり')
        sep = '-' if ordered else '='
        if not re.fullmatch(r'[1-6](?:' + re.escape(sep) + r'[1-6]){' + str(n-1) + '}', raw):
            raise ValueError('unexpected combination in ranked table')
        items = raw.split(sep)
        key = '-'.join(items if ordered else sorted(items))
        if key not in expected or key in book:
            raise ValueError('invalid or duplicate combination')
        v = re.sub(r'[\s,▲▼]', '', row[2])
        if not re.fullmatch(r'\d+(?:\.\d+)?', v):
            raise ValueError('non-numeric odds')
        price = float(v)
        if not isfinite(price) or price <= 0:
            raise ValueError('invalid odds')
        book[key] = price
    if set(book) != expected:
        raise ValueError(f'incomplete market: {len(book)}/{len(expected)}')
    return book


def published_at(text, day):
    # Only the market-level displayed clock; never a page refresh clock or a result.
    matches = re.findall(r'(?<![\d:])((?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?)\s*時点(?:\s*[（(]締切前[）)])?\s*のオッズ', text)
    if len(set(matches)) != 1:
        raise ValueError('missing or ambiguous market timestamp')
    clock = matches[0] if len(matches[0]) == 8 else matches[0]+':00'
    return datetime.fromisoformat(f'{day.isoformat()}T{clock}').replace(tzinfo=JST)


def eligible_times(received, published, deadline, planned=None, window=timedelta(seconds=55)):
    if not (published.tzinfo and received.tzinfo and deadline.tzinfo and published <= received < deadline):
        return False
    # Do not use a historical quote or an old quote presented as a current one.
    if planned is None:
        return received - published <= timedelta(minutes=2, seconds=55)
    return planned <= received <= planned + window and planned - timedelta(minutes=2) <= published


def observation(page, url, requested, received, published, deadline, planned, book, exacta=None):
    if not eligible_times(received, published, deadline, planned):
        raise ValueError('timestamp outside permitted current observation window')
    common = dict(fetched_at=stamp(received), publisher_at=stamp(published), deadline=stamp(deadline),
                  planned_at=stamp(planned) if planned else None, source=url, source_provider=PROVIDER, closing=False)
    coverage = quote_coverage(page, book)
    if not coverage['matrix_complete'] or coverage['valid_quotes'] != coverage['expected_quotes']:
        raise ValueError('incomplete odds book')
    value = dict(common, page=page, requested_at=stamp(requested), status='saved', odds=book,
                 seconds_to_deadline=(deadline-received).total_seconds(), **coverage)
    if planned:
        value['delay_seconds'] = (received-planned).total_seconds()
    if page == 'odds2tf':
        expected = {'-'.join(x) for x in permutations('123456', 2)}
        if not exacta or set(exacta) != expected or any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in exacta.values()):
            raise ValueError('incomplete exacta book')
        value['exacta'] = dict(common, status='saved', odds=exacta, matrix_complete=True,
                               expected_quotes=30, valid_quotes=30, missing_combinations=[])
    return value


def fetch(day, venue, race, market, deadline, planned=None, seconds=22):
    """One navigation per attempt, no retry, no access-control circumvention."""
    global _blocked
    requested = datetime.now(JST)
    url = f'https://boatman-a.com/race/{day:%Y%m%d}/{int(venue)}/{int(race)}#xodh'
    value = dict(page=market, source=url, source_provider=PROVIDER, requested_at=stamp(requested),
                 deadline=stamp(deadline), planned_at=stamp(planned) if planned else None, status='missing')
    if _blocked:
        return dict(value, reason='secondary source access paused', source_access_denied=True)
    stop = monotonic() + max(0, min(seconds, (deadline-requested).total_seconds(),
                                   ((planned+timedelta(seconds=55)-requested).total_seconds() if planned else seconds)))
    def budget():
        remaining = (stop-monotonic())*1000
        if remaining < 500:
            raise ValueError('secondary source observation budget exhausted')
        return int(remaining)
    try:
        if market not in LABELS or not (1 <= int(venue) <= 24 and 1 <= int(race) <= 12):
            raise ValueError('unexpected race identity')
        if requested >= deadline or (planned and requested < planned):
            raise ValueError('not in live observation window')
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, timeout=budget())
            try:
                context = browser.new_context(locale='ja-JP', timezone_id='Asia/Tokyo')
                tab = context.new_page()
                denied = []
                def on_response(response):
                    global _blocked
                    if urlsplit(response.url).hostname == 'boatman-a.com' and response.status in (401, 403, 429):
                        denied.append(response.status)
                        _blocked = True
                tab.on('response', on_response)
                response = tab.goto(url, wait_until='domcontentloaded', timeout=budget())
                if denied or (response and response.status in (401,403,429)):
                    _blocked = True
                    raise ValueError('secondary source denied or rate limited')
                if not response or response.status != 200 or urlsplit(tab.url).hostname != 'boatman-a.com' or urlsplit(tab.url).path != urlsplit(url).path:
                    raise ValueError('secondary source page identity mismatch')
                head = tab.locator('#head').inner_text(timeout=budget())
                h1 = tab.locator('#h1').inner_text(timeout=budget())
                # The canonical date/venue/race URL is verified above, and the
                # provider must show the official cutoff, race number and day.
                if ('終了' in head or '中止' in head or '結果待ち' in head or
                    VENUES[int(venue)-1] not in h1 or
                    not re.search(r'(?<!\d)'+str(int(race))+r'\s*R\b', h1) or
                    not re.search(r'(?<!\d)'+str(day.month)+r'\s*(?:/|月)\s*'+str(day.day)+r'(?!\d)', h1) or
                    not re.search(r'(?<!\d)'+re.escape(deadline.strftime('%H:%M'))+r'\s*締切', head)):
                    raise ValueError('race identity, cutoff or pre-race status mismatch')
                section = tab.locator('#xod')
                section.wait_for(state='visible', timeout=budget())
                # The explicit market selector and popularity order avoid
                # misreading a model probability, popularity rank or payout.
                market_toggle = section.get_by_role('checkbox', name=LABELS[market], exact=True)
                if not market_toggle.is_checked(timeout=budget()):
                    market_toggle.click(timeout=budget())
                sort = section.get_by_role('checkbox', name='人気順', exact=True)
                if not sort.is_checked(timeout=budget()):
                    sort.click(timeout=budget())
                if market == 'odds3t':
                    button=section.get_by_role('button',name=re.compile(r'全\s*120\s*通りを見る'))
                    # Popularity view initially has 30 rows plus the expansion button.
                    section.locator('table tr').nth(30).wait_for(timeout=budget())
                    if button.is_visible():
                        button.click(timeout=budget())
                tables = section.locator('table')
                sizes = (30, 15) if market == 'odds2tf' else (120,) if market == 'odds3t' else (20,)
                for i, count in enumerate(sizes):
                    tables.nth(i).locator('tr').nth(count).wait_for(timeout=budget())
                # Read the rendered section in one browser evaluation to avoid
                # mixing a timestamp from one refresh with odds from another.
                capture = section.evaluate("""node => ({text: node.innerText,
                    tables: Array.from(node.querySelectorAll('table')).filter(t => t.getClientRects().length)
                    .map(t => Array.from(t.rows).map(r => Array.from(r.cells).map(c => c.innerText)))})""", timeout=budget())
                received = datetime.now(JST)
                if denied:
                    _blocked = True
                    raise ValueError('secondary source denied or rate limited')
                if len(capture['tables']) != len(sizes):
                    raise ValueError('unexpected market table count')
                published = published_at(capture['text'], day)
                if market == 'odds2tf':
                    exacta = parse_ranked(capture['tables'][0], 2, True)
                    book = parse_ranked(capture['tables'][1], 2, False)
                else:
                    exacta = None
                    book = parse_ranked(capture['tables'][0], 3, market == 'odds3t')
                return observation(market, url, requested, received, published, deadline, planned, book, exacta)
            finally:
                browser.close()
    except Exception as exc:
        # Failure is an audit event only. Do not emit an apparent quote.
        return dict(value, reason=f'{type(exc).__name__}: {exc}'[:250], finished_at=stamp(datetime.now(JST)),
                    source_access_denied=_blocked)
