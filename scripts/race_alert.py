"""Build alerts only for eligible saved one-ticket picks with matching live deadlines."""
from datetime import datetime, timedelta, timezone
import json
import re
from pathlib import Path

JST = timezone(timedelta(hours=9))
NAMES = {'05':'多摩川','07':'蒲郡','09':'津','10':'三国','17':'宮島','20':'若松','23':'唐津'}
MODES = {'I':'最適化Ⅰ型','X20':'X20','odds_free':'オッズなし現行','exhibition14':'展示14'}


def alerts(index, schedule, now):
    day = now.date().isoformat()
    if index.get('date') != day or schedule.get('date') != day:
        return []
    report = index.get('adaptive_review')
    if not report or 'paused' not in report or report['paused']:
        return []
    out = {}
    for row in index['races']:
        try:
            key = row['key']
            venue, number = key.split('-')
            if venue not in NAMES or not re.fullmatch('0[1-9]|1[0-2]', number):
                continue
            race = schedule['races'][key]
            if race.get('status') != 'scheduled' or race.get('result_posted') or row.get('status') != 'saved':
                continue
            pick = row['adaptive_one']
            if row.get('adaptive_skip') or (report.get('resumed_at') and
                    datetime.fromisoformat(pick['calculated_at']) < datetime.fromisoformat(report['resumed_at'])):
                continue
            ticket = pick['ticket']
            if pick['policy'] != 'adaptive-one-v1' or not re.fullmatch('[1-6]{3}', ticket) or len(set(ticket)) != 3:
                continue
            cut = datetime.fromisoformat(row['cutoff']).astimezone(JST)
            saved = datetime.fromisoformat(pick['calculated_at'])
            if (cut != datetime.fromisoformat(f"{day}T{race['deadline_jst']}:00+09:00")
                    or not datetime.fromisoformat(row['calculated_at']) <= saved <= now < cut
                    or not datetime.fromisoformat(pick['source_at']) <= saved
                    or cut-now > timedelta(minutes=7)):
                continue
            title = f"{NAMES[venue]}{int(number)}R｜{cut:%H:%M}締切"
            body = f"{MODES[pick['mode']]}｜3連単 {'-'.join(ticket)}"
            out[day+'-'+key] = (cut,title,body)
        except (KeyError,TypeError,ValueError,AttributeError):
            continue
    return sorted(((cut,k,t,b) for k,(cut,t,b) in out.items()))


ISSUE = 'https://api.github.com/repos/kengoaota/boatrace-analysis/issues/43'


def api(url, body=None):
    from urllib.request import Request, urlopen
    import os
    data = json.dumps({'body': body}).encode() if body else None
    request = Request(url, data=data, headers={
        'Authorization': 'Bearer ' + os.environ['GH_TOKEN'],
        'Accept': 'application/vnd.github+json',
        'User-Agent': 'boatrace-saved-alerts'})
    with urlopen(request, timeout=6) as response:
        return json.load(response)


def send(due, cache, request=api, clock=lambda: datetime.now(JST)):
    import urllib.parse
    pending = [row for row in due if not (cache / row[1]).exists()]
    if not pending or request(ISSUE)['state'] != 'open':
        return
    since = (clock()-timedelta(days=1)).astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    seen = set()
    page = 1
    while True:
        query = urllib.parse.urlencode(dict(since=since, per_page=100, page=page))
        comments = request(ISSUE+'/comments?'+query)
        for c in comments:
            if c['user']['login'] == 'github-actions[bot]':
                seen.update(re.findall(r'<!-- race:(\d{4}-\d\d-\d\d-\d\d-\d\d) -->', c['body']))
        if len(comments) < 100:
            break
        page += 1
    cache.mkdir(exist_ok=True, parents=True)
    for cut, key, title, body in pending:
        if key not in seen:
            if not cut-timedelta(minutes=7) <= clock() < cut:
                continue
            msg = f'@kengoaota {title}｜{body}\n\n<!-- race:{key} -->'
            sent = request(ISSUE+'/comments', msg)
            print('Published saved alert', key, sent['html_url'])
            seen.add(key)
        (cache/key).touch()


if __name__ == '__main__':
    import sys
    live, out, cache = map(Path, sys.argv[1:])
    now = datetime.now(JST)
    day = now.date().isoformat()
    index = out/day/'x20_latest.json'
    schedule = live/day/'schedule.json'
    if index.is_file() and schedule.is_file():
        send(alerts(json.loads(index.read_bytes()), json.loads(schedule.read_bytes()), now),cache)
