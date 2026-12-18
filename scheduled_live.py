"""Collect nationwide observations around the published betting cutoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta
import json
import os
from pathlib import Path
import shlex
import subprocess
from time import sleep

from collect_live import CLOCK, JST, race_index, request, result, stamp, tables, unordered_odds, write_json
from race_pages import parse_odds, parse_preview
from exacta_odds import exacta_observation
from odds_metadata import odds_metadata
from early_odds_policy import quote_coverage, choose_timed_quote

ODDS_PAGE = os.environ.get('BOATRACE_ODDS_PAGE', 'odds2tf')
SLOTS = ({
    20: (ODDS_PAGE,), 15: (ODDS_PAGE,), 10: (ODDS_PAGE,), 8: (ODDS_PAGE,),
} if os.environ.get('BOATRACE_ODDS_ONLY') == '1' else {
    20: ('racelist', 'beforeinfo'),
    15: ('odds3f',),
    10: ('odds3f', 'beforeinfo'),
    8: ('odds3f', 'beforeinfo'),
})
WINDOW = timedelta(seconds=55)
OPTIONAL_PAGES = set()


def clock_at(day, value):
    return datetime.combine(day, time.fromisoformat(value), JST)


def race_key(venue, race):
    return f'{venue:02}-{race:02}'


def fetch_page(day, venue, race, page, deadline=None, planned=None, closing=False):
    value = {'page': page, 'requested_at': stamp(datetime.now(JST)),
             'deadline': stamp(deadline) if deadline else None,
             'planned_at': stamp(planned) if planned else None}
    try:
        soup, received, url = request(page, day, venue, race)
        value.update(fetched_at=stamp(received), source=url)
        if deadline:
            value['seconds_to_deadline'] = (deadline-received).total_seconds()
        if planned:
            value['delay_seconds'] = (received-planned).total_seconds()
        if page.startswith('odds'):
            is_final, updated = odds_metadata(soup)
            published = clock_at(day, updated) if updated else None
            value['publisher_at'] = stamp(published) if published else None
            if closing != is_final:
                raise ValueError('confirmed closing odds unavailable' if closing else 'closing odds are ineligible')
            if not closing and (deadline is None or received >= deadline or
                                published is None or published >= deadline or
                                published.replace(second=0) > received.replace(second=0, microsecond=0)):
                raise ValueError('pre-deadline time verification failed')
            if page == 'odds2tf':
                # Same HTTP response, two separately validated matrices. Legacy odds remains 2-place.
                value['exacta'] = exacta_observation(soup)
                value['exacta'].update(fetched_at=value['fetched_at'], publisher_at=value['publisher_at'],
                                      deadline=value['deadline'], planned_at=value['planned_at'], closing=closing, source=url)
            value['odds'] = unordered_odds(soup) if page == 'odds2tf' else parse_odds(soup, page)
            coverage = quote_coverage(page,value['odds'])
            value.update(coverage)
            if not coverage['matrix_complete']:
                raise ValueError('odds matrix incomplete or unexpected combinations')
            if coverage['valid_quotes'] != coverage['expected_quotes']:
                value.update(status='partial' if coverage['valid_quotes'] else 'unavailable',
                             reason='odds incomplete; retry within observation window',
                             finished_at=stamp(datetime.now(JST)))
                return value
        elif page == 'beforeinfo':
            if deadline is not None and received >= deadline:
                raise ValueError('preview arrived after cutoff')
            value['tables'] = tables(soup)[1:]
            value['preview'] = parse_preview(soup)
        else:
            if deadline is not None and received >= deadline:
                raise ValueError('race entry arrived after cutoff')
            value['tables'] = tables(soup)[1:]
            if not value['tables']:
                raise ValueError('race entry missing')
        value['status'] = 'saved'
    except (OSError, ValueError) as exc:
        value.update(status='missing', reason=str(exc), finished_at=stamp(datetime.now(JST)))
    return value


def fetch_exhibition(day, venue, race, deadline):
    """Flexible observation; missing ST does not invalidate six exhibition times."""
    from race_pages import clean
    import re
    from math import isfinite
    value={'page':'beforeinfo','requested_at':stamp(datetime.now(JST)),'deadline':stamp(deadline),'purpose':'flexible_exhibition'}
    try:
        if datetime.now(JST)>=deadline:raise ValueError('cutoff passed')
        doc,received,url=request('beforeinfo',day,venue,race)
        value.update(fetched_at=stamp(received),source=url)
        if received>=deadline:raise ValueError('preview arrived after cutoff')
        try:value['preview']=parse_preview(doc)
        except ValueError:
            times={}
            for tr in doc.select('tr'):
                cells=tr.find_all(['td','th'],recursive=False)
                if len(cells)<6:continue
                lane,raw=clean(cells[0]),clean(cells[4])
                if not re.fullmatch('[1-6]',lane) or not re.fullmatch(r'[5-8]\.\d{2}',raw):continue
                lane=int(lane);x=float(raw)
                if lane in times or not isfinite(x) or not 5<x<9:raise ValueError('invalid or duplicate exhibition time')
                times[lane]=x
            if set(times)!=set(range(1,7)):raise ValueError('six exhibition times not yet published')
            value['preview']={'boats':[{'boat':l,'exhibition_time':times[l]} for l in range(1,7)],'time_only':True}
        value['status']='saved'
    except (OSError,ValueError) as exc:value.update(status='missing',reason=str(exc),finished_at=stamp(datetime.now(JST)))
    return value


def schedule(root, day, previous):
    from race_timetable import enrich
    index, received, url = request('pay', day)
    races = race_index(index, day)
    # The first successful morning index is independent of later payout-only rows.
    morning = read(root/'schedule_morning.json', {}).get('races', {})
    found = {}
    for (venue, race), row in races.items():
        key = race_key(venue, race)
        old = previous.get(key, {})
        # The official payout index switches completed races from clock to payout.
        cutoff = enrich(root,day,key,row,old,morning.get(key,{}),received,read)
        found[key] = dict(row, **cutoff,
                          start_jst=None, start_status='official source only exposes betting cutoff',
                          status='result_posted' if row.get('result_posted') else 'scheduled')
    for key in previous.keys()-found.keys():
        found[key] = dict(previous[key], status='removed_from_official_index')
    payload = {'date': day.isoformat(), 'source': url, 'updated_at': stamp(received), 'races': found}
    if not (root/'schedule_morning.json').exists() and received.date() == day and received.time() < time(8):
        write_json(root/'schedule_morning.json', payload)
    if found != previous or not (root/'schedule.json').exists():
        write_json(root/'schedule.json', payload)
    return found


def collect_slot(root, day, key, row, slot, deadline, planned, page_pool=None):
    revision = deadline.strftime('%H%M')
    path = root/'timed'/key/f'{revision}-{slot:02}.json'
    if path.exists():
        previous = read(path, {})
        if previous.get('status') in {'complete', 'missed'}:
            return
    else:
        previous = {}
    now = datetime.now(JST)
    if now < planned:
        return
    if now > planned + WINDOW:
        if not previous:
            write_json(path, {'slot': slot, 'deadline': stamp(deadline), 'planned_at': stamp(planned),
                              'status': 'missed', 'recorded_at': stamp(now), 'pages': {}})
        return
    pages = previous.get('pages', {})
    page_types = SLOTS[slot]
    if (slot == 8 and read(root/'morning_entries'/f'{key}.json',{}).get('status')!='saved'
            and read(root/'recovery_entries'/f'{key}.json',{}).get('status')!='saved'):
        prior = read(root/'timed'/key/f'{revision}-20.json',{}).get('pages',{}).get('racelist',{})
        if prior.get('status') != 'saved':
            page_types = (*page_types,'racelist')
    attempts = previous.get('attempts',[])
    pending = [page for page in page_types
               if pages.get(page, {}).get('status') != 'saved' and datetime.now(JST) < deadline
               and not (page in OPTIONAL_PAGES and page in pages)]
    def fetch(page):
        # A queued request must not start after the slot window.
        if datetime.now(JST) > planned+WINDOW or datetime.now(JST) >= deadline:
            return {'page':page,'status':'missing','reason':'slot request window elapsed'}
        return fetch_page(day,row['venue'],row['race'],page,deadline,planned)
    if page_pool is None:
        observations = [(page,fetch(page)) for page in pending]
    else:
        futures = {page_pool.submit(fetch,page):page for page in pending}
        observations = [(futures[f],f.result()) for f in as_completed(futures)]
    for page,observation in observations:
        pages[page] = choose_timed_quote(pages.get(page,{}),observation,planned,deadline,WINDOW) if page.startswith('odds') else observation
        attempts.append({k:v for k,v in observation.items()
                         if k not in {'odds','tables','preview','exacta'}})
    required = [k for k in page_types if k not in OPTIONAL_PAGES]
    status = 'complete' if all(pages.get(k, {}).get('status') == 'saved' for k in required) else 'partial'
    record = {'slot': slot, 'deadline': stamp(deadline), 'planned_at': stamp(planned),
              'status': status, 'pages': pages, 'attempts': attempts,
              'required_pages': required, 'optional_pages': [k for k in page_types if k in OPTIONAL_PAGES],
              'page_status': {k: pages.get(k,{}).get('status','missing') for k in page_types}}
    if slot != 20:
        pair = [pages.get(k, {}) for k in ('odds3f', 'odds3t')]
        if all(p.get('status') == 'saved' and p.get('publisher_at') for p in pair):
            p, q = (datetime.fromisoformat(p['publisher_at']) for p in pair)
            record['publisher_skew_seconds'] = abs((p-q).total_seconds())
    write_json(path, record)


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def save_result_detail(root, day, key, row):
    """Save official final result independently of optional closing odds."""
    path = root/'results'/f'{key}.json'
    if not path.is_file():
        data = result(day, row['venue'], row['race'])
        if (data.get('venue'), data.get('race')) != (row['venue'], row['race']) or data.get('status') not in ('confirmed','cancelled'):
            raise ValueError('invalid result identity or status')
        write_json(path, data)
    return read(path, {})


def closing_pages(day):
    # Avoid overlapping the already-running historical December acquisition.
    return ('odds3f','odds3t','odds2tf') if day >= date(2026,12,14) else ('odds3f','odds3t')


def save_closing_page(root, day, key, row, page):
    """One independent closing-page request; do not repeat a saved page."""
    path=root/'closing'/key/f'{page}.json'
    if not path.is_file():
        observation=fetch_page(day,row['venue'],row['race'],page,closing=True)
        if observation['status']=='saved' or page=='odds2tf':
            write_json(path,observation)
    return read(path,{})


def save_closing_odds(root, day, key, row):
    for page in closing_pages(day):
        save_closing_page(root,day,key,row,page)


def save_result(root, day, key, row):
    # Compatibility for the older recovery collector.
    save_result_detail(root, day, key, row)
    save_closing_odds(root, day, key, row)


def recover_past(destination, today, days):
    from model.runtime import audit
    from model.score_day import write_day

    for offset in range(1, days+1):
        day = today-timedelta(days=offset)
        root = destination/day.isoformat()
        previous = read(root/'schedule.json', {}).get('races', {})
        errors = {}
        try:
            active = schedule(root, day, previous)
        except (OSError, ValueError) as exc:
            print(f'{day}: recovery index unavailable: {exc}', flush=True)
            continue
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {pool.submit(save_result,root,day,key,row):key for key,row in active.items()
                       if row['status']=='result_posted' and (
                           not (root/'results'/f'{key}.json').is_file() or any(
                               not (root/'closing'/key/f'{page}.json').is_file()
                               for page in ('odds3f','odds3t')))}
            for future,key in pending.items():
                try:
                    future.result()
                except (OSError, ValueError) as exc:
                    errors[key]=str(exc)
        write_day(root)
        write_json(root/'manifest_timed.json',audit(root,active,errors))
        print(f'{day}: recovery checked {len(active)} races, {len(errors)} errors',flush=True)
        if command := os.environ.get('BOATRACE_PUBLISH'):
            subprocess.run(shlex.split(command),check=True)


def has_window_work(active, day, now, end, venue=None):
    """Conservative idle guard: keep watching any race whose first slot
    could enter this window, including five minutes of schedule-change margin.
    Unresolved recent results and unknown cutoff times keep the monitor alive.
    """
    for row in active.values():
        if venue and row['venue'] != venue:
            continue
        if row.get('status') != 'scheduled':
            continue
        cutoff = row.get('deadline_jst')
        if not cutoff:
            return True
        deadline = clock_at(day, cutoff)
        if deadline >= now-timedelta(minutes=15) and deadline-timedelta(minutes=max(SLOTS)) <= end+timedelta(minutes=5):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--venue', type=int, choices=range(1, 25))
    parser.add_argument('--minutes', type=int, default=0, choices=range(0, 61))
    parser.add_argument('--morning', action='store_true')
    parser.add_argument('--economy', action='store_true', help='exit idle monitor windows after checking official schedule and saving results')
    parser.add_argument('--recover-days', type=int, default=0, choices=range(8))
    parser.add_argument('--date', type=date.fromisoformat)
    args = parser.parse_args()
    day = args.date or datetime.now(JST).date()
    if day != datetime.now(JST).date() and args.minutes:
        parser.error('monitoring requires the current JST date')
    root = args.destination/day.isoformat()
    start = datetime.now(JST)
    end = min(start + timedelta(minutes=args.minutes), datetime.combine(day+timedelta(days=1), time(0), JST))
    refresh = publish_at = start
    active = read(root/'schedule.json', {}).get('races', {})
    errors = {}
    finished = set()
    accounted = set()
    results_pending = {}
    entry_pending = {}
    entry_attempts = {}
    research_future=None
    research_at=start
    def refresh_research(races):
        from model.runtime import boat_data
        from model.venue_research import publish as publish_research
        publish_research(root,races,os.environ.get('BOATRACE_RAW'),read,write_json,
                         boat_data,datetime.now(JST),os.environ.get('BOATRACE_HISTORICAL_ODDS'),
                         clock=lambda:datetime.now(JST))
    with ThreadPoolExecutor(max_workers=6) as threads, ThreadPoolExecutor(max_workers=2) as results_pool, ThreadPoolExecutor(max_workers=6) as page_pool, ThreadPoolExecutor(max_workers=2) as entry_pool, ThreadPoolExecutor(max_workers=1) as research_pool:
        while True:
            now = datetime.now(JST)
            if now >= refresh:
                try:
                    active = schedule(root, day, active)
                    errors.pop('schedule', None)
                except (OSError, ValueError) as exc:
                    errors['schedule'] = str(exc)
                refresh = datetime.now(JST) + timedelta(seconds=80)
            now = datetime.now(JST)
            tasks = []
            due = []
            for key, row in sorted(active.items(),key=lambda x:x[1].get('deadline_jst') or '99:99'):
                if args.venue and row['venue'] != args.venue:
                    continue
                cutoff = row.get('deadline_jst')
                deadline = clock_at(day, cutoff) if cutoff else None
                if args.morning and start.date() == day and deadline and now < deadline and row['status'] == 'scheduled':
                    folder='morning_entries' if now.time()<time(8) else 'recovery_entries'
                    path = root/folder/f'{key}.json'
                    if read(path, {}).get('status') != 'saved':
                        def entry(p=path, r=row, d=deadline):
                            write_json(p, fetch_page(day, r['venue'], r['race'], 'racelist', d))
                        tasks.append((key, None, threads.submit(entry)))
                if row['status'] == 'scheduled' and deadline and not args.morning:
                    # Fetch absent entries ahead of the first odds slot on separate workers.
                    # Never call a late recovery a morning forecast.
                    if (now<deadline-timedelta(minutes=2) and len(entry_pending)<2
                        and key not in entry_pending
                        and now>=entry_attempts.get(key,start)
                        and read(root/'morning_entries'/f'{key}.json',{}).get('status')!='saved'
                        and read(root/'recovery_entries'/f'{key}.json',{}).get('status')!='saved'):
                        def recover_entry(k=key,r=row,d=deadline):
                            entry=fetch_page(day,r['venue'],r['race'],'racelist',d)
                            if entry.get('status')=='saved':
                                write_json(root/'recovery_entries'/f'{k}.json',entry)
                            return entry.get('status')
                        entry_pending[key]=entry_pool.submit(recover_entry)
                        entry_attempts[key]=now+timedelta(seconds=120)
                    for slot in SLOTS:
                        planned = deadline-timedelta(minutes=slot)
                        if planned <= now and (key, cutoff, slot) not in accounted:
                            path = root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json'
                            if read(path,{}).get('status') in {'complete','missed'}:
                                accounted.add((key, cutoff, slot))
                                continue
                            if now > planned + WINDOW:
                                accounted.add((key, cutoff, slot))
                            due.append((key,slot,row,deadline,planned))
                if (row['status'] == 'result_posted' and key not in finished
                        and not args.morning and len(results_pending)<4):
                    if not (root/'results'/f'{key}.json').exists() or any(
                        not (root/'closing'/key/f'{p}.json').exists() for p in ('odds3f', 'odds3t')
                    ):
                        results_pending[results_pool.submit(save_result, root, day, key, row)] = key
                    finished.add(key)
            # Prioritize current 8-minute forecasts, then other live snapshots;
            # mark expired slots without spending network worker capacity.
            for key,slot,row,deadline,planned in sorted(due,key=lambda x:(x[1]!=8,x[4])):
                if datetime.now(JST)>planned+WINDOW:
                    collect_slot(root,day,key,row,slot,deadline,planned)
                    accounted.add((key,row['deadline_jst'],slot))
                    continue
                tasks.append((key,slot,threads.submit(collect_slot,root,day,key,row,slot,deadline,planned,page_pool)))
            for future,key in list(results_pending.items()):
                if future.done():
                    try:
                        future.result()
                    except (OSError, ValueError) as exc:
                        errors[key] = str(exc)
                        finished.discard(key)
                    else:
                        errors.pop(key,None)
                    del results_pending[future]
            from model.runtime import publish_day
            for key,future in list(entry_pending.items()):
                if future.done():
                    try:
                        if future.result()=='saved':
                            publish_day(root,only_key=key)
                    except (OSError,ValueError) as exc:
                        errors[f'entry:{key}']=str(exc)
                    del entry_pending[key]
            completed_slots = {future: (key, slot) for key, slot, future in tasks}
            urgent = False
            for future in as_completed(completed_slots):
                key, slot = completed_slots[future]
                try:
                    future.result()
                except (OSError, ValueError) as exc:
                    errors[key] = str(exc)
                if slot in (8, 15):
                    # Compute as soon as this race's snapshot is available.
                    # Publish after all concurrent writers have finished.
                    publish_day(root, only_key=key)
                    urgent = True
            if urgent:
                # All snapshot writers have finished. Publish predictions before
                # the more expensive full-day settlement and audit.
                publish_day(root,summary_only=True)
                if command := os.environ.get('BOATRACE_PUBLISH'):
                    subprocess.run(shlex.split(command),check=True)
            research_ready=False
            if research_future is not None and research_future.done():
                try:
                    research_future.result()
                    errors.pop('venue_research',None)
                    research_ready=True
                except Exception as exc:
                    errors['venue_research']=f'{type(exc).__name__}: {exc}'
                    print('venue research unavailable:',errors['venue_research'],flush=True)
                research_future=None
                research_at=datetime.now(JST)+timedelta(seconds=60)
            if research_future is None and active and datetime.now(JST)>=research_at:
                research_future=research_pool.submit(refresh_research,dict(active))
            if tasks or research_ready or now >= publish_at:
                publish_day(root)
            if now >= publish_at or now >= end:
                from model.runtime import audit
                from model.score_day import write_day
                write_day(root)
                write_json(root/'manifest_timed.json', audit(root, active, errors))
                if command := os.environ.get('BOATRACE_PUBLISH'):
                    subprocess.run(shlex.split(command), check=True)
                publish_at = datetime.now(JST)+timedelta(seconds=45)
            now_after = datetime.now(JST)
            if now_after >= end:
                break
            if args.economy and not args.morning and 'schedule' not in errors:
                backlog = any(
                    row.get('status') == 'result_posted' and key not in finished
                    and (not args.venue or row['venue'] == args.venue)
                    for key, row in active.items()
                )
                if not backlog and not results_pending and not entry_pending and not has_window_work(
                        active, day, now_after, end, args.venue):
                    print(f'Economy: no eligible work in this window; leaving {max(0, (end-now_after).total_seconds()):.0f} seconds unused', flush=True)
                    break
            sleep(3)
    for future,key in results_pending.items():
        try:
            future.result()
        except (OSError, ValueError) as exc:
            errors[key] = str(exc)
    if not args.morning:
        from model.runtime import audit
        from model.score_day import write_day
        write_day(root)
        write_json(root/'manifest_timed.json', audit(root, active, errors))
        if command := os.environ.get('BOATRACE_PUBLISH'):
            subprocess.run(shlex.split(command), check=True)
    # The worker is joined by the executor. Flush selected-method output even
    # when a one-pass morning job finishes before the replay.
    if research_future is not None:
        try:
            research_future.result()
            from model.runtime import publish_day
            publish_day(root)
            if command := os.environ.get('BOATRACE_PUBLISH'):
                subprocess.run(shlex.split(command),check=True)
        except Exception as exc:
            print(f'venue research unavailable: {type(exc).__name__}: {exc}',flush=True)
    if args.recover_days:
        recover_past(args.destination, day, args.recover_days)
    print(f'{day}: {len(active)} races, {len(errors)} fetch issues')
    return 1 if 'schedule' in errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
