"""Network-free regression tests for JST scheduling, admission and bounded handoff."""
from datetime import date, datetime, timedelta
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collect
from scripts import live_session as session
from collection_timing import maintenance_allowed, protected_window, same_page_busy, timed_priority
import stable_transport as transport
from public_browser import RequestBudgetExpired

t = datetime(2026, 12, 16, 17, 25, tzinfo=session.JST)
night = t.replace(hour=23)
assert session.select_mode(t, 'schedule', session.NIGHT_CRON, '') == 'live'
assert session.select_mode(t, 'schedule', '0 18 * * *', '') == 'live'
assert session.select_mode(night, 'schedule', session.NIGHT_CRON, '') == 'recovery'
assert session.select_mode(night, 'workflow_dispatch', '', 'monitor') == 'skip'
assert session.select_mode(t, 'workflow_dispatch', '', 'once') == 'once'
assert session.select_mode(t, 'workflow_dispatch', '', 'legacy') == 'legacy'
assert maintenance_allowed(night, night)
assert maintenance_allowed(night + timedelta(minutes=90), night)
assert not maintenance_allowed(night + timedelta(minutes=100), night)
assert not maintenance_allowed(t, t)
assert not maintenance_allowed(t.replace(hour=2, minute=50), t.replace(hour=2, minute=45))

def race(hhmm):
    return {'deadline_jst': hhmm, 'status': 'scheduled'}

busy = {'01-03': race('12:08'), '02-03': race('12:10'), '03-03': race('12:15')}
start = t.replace(hour=7, minute=0)
end = session.session_end(start, busy)
assert start + timedelta(minutes=255) <= end <= start + timedelta(minutes=300)
assert end < start + timedelta(minutes=299)
assert session.still_needed(end, busy)
assert not session.still_needed(t, busy)
assert session.still_needed(t, {'01-03':race(None)})
assert session.session_end(t.replace(hour=22), busy).hour == 23
assert session.session_end(start, {}) == start + timedelta(minutes=300)
for slot in (9, 8, 15):
    for diff in (-22, 0, 26):
        assert protected_window(t + timedelta(seconds=diff), [t + timedelta(minutes=slot)])
    assert not protected_window(t + timedelta(seconds=28), [t + timedelta(minutes=slot)])
assert not protected_window(t, [t + timedelta(minutes=10)])

def item(slot, page, key):
    cutoff = t + timedelta(minutes=slot)
    ident = ('slot', key, cutoff, slot, page)
    return slot != 8, t, page == 'odds2tf', ident, {}, page, cutoff

retry = item(10, 'odds2tf', '04-02')
attempts = {retry[3]: 1}
pages = [retry, item(15,'odds3t','02-03'), item(8,'odds3f','01-03'),
         item(10,'odds2tf','02-03'), item(8,'odds3t','01-03'), item(8,'beforeinfo','01-03')]
ordered = sorted(pages, key=lambda row:timed_priority(row,attempts))
assert [r[5] for r in ordered[:2]] == ['odds3t', 'odds3f']
assert ordered[-1] == retry
for task, page in [(retry[3], 'odds2tf'), (('entry','04-02','morning_entries'), 'racelist'),
                   (('delayed','04-02',t,8,'odds3f'), 'odds3f'),
                   (('exhibition','04-02',t), 'beforeinfo'), (('reference','04-02','odds3t'), 'odds3t')]:
    assert same_page_busy({task}, '04-02', page)
    assert not same_page_busy({task}, '05-01', page)

env = {'GITHUB_REPOSITORY':'kengoaota/boatrace-analysis','GITHUB_REF':'refs/heads/main',
       'GITHUB_RUN_ID':'18','GH_TOKEN':'test'}
current = {'databaseId':18, 'status':'in_progress', 'event':'schedule','headBranch':'main'}
for status in ('queued', 'waiting', 'pending', 'in_progress', 'requested'):
    run = Mock(return_value=Mock(stdout=json.dumps([current, dict(current,databaseId=19,status=status)])))
    assert session.queue_successor(env, run) and run.call_count == 1
run = Mock(return_value=Mock(stdout=json.dumps([current])))
assert session.queue_successor(env, run) and run.call_count == 2
assert 'mode=monitor' in run.call_args.args[0]
run = Mock(return_value=Mock(stdout='[]'))
assert not session.queue_successor(env, run) and run.call_count == 1
run = Mock(side_effect=subprocess.TimeoutExpired('gh', 12))
with redirect_stdout(StringIO()):
    assert not session.queue_successor(env, run) and run.call_count == 1
assert not session.queue_successor(dict(env,GITHUB_REF='refs/heads/test'), run) and run.call_count == 1

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    status = root/'collector_status.json'
    assert not session.stale(status,100,249)
    assert session.stale(status,100,250)
    status.write_text('{}')
    stamp = status.stat().st_mtime
    assert not session.stale(status,stamp-200,stamp+149)
    assert session.stale(status,stamp-200,stamp+150)
    assert not session.stale(status,stamp+150,stamp+151)
    folder = root / str(t.date())
    folder.mkdir()
    (folder/'schedule.json').write_text(json.dumps({'races':{'a':race('18:30')}}))
    events = []
    def launch(*args, **kwargs):
        events.append('launch')
        assert kwargs['start_new_session'] and '--until' in args[0]
        return Mock(**{'poll.return_value':None, 'wait.return_value':-15})
    def stop(child):
        if child.poll() is None:
            events.append('stop')
            child.poll.return_value = -15
    with patch.object(session,'now',return_value=t), patch.object(session,'stale',return_value=True), \
         patch.object(session,'stop_child',side_effect=stop), patch.object(session.signal,'signal'), \
         patch.object(session.subprocess,'Popen',side_effect=launch), patch.object(session.time,'sleep') as sleep:
        with redirect_stdout(StringIO()):
            assert session.supervise(root) != 0
        assert events == ['launch','stop']*3
        assert [c.args[0] for c in sleep.call_args_list] == [15,45]
    raw = root/'raw'
    raw.mkdir()
    for day in (1,2,3,4,5,9,10,11,12,13,14,15):
        (raw/f'2026-12-{day:02}').mkdir()
    latest = date(2026,12,15)
    assert not collect.repair_candidates(raw,latest,t,{})
    gaps = collect.repair_candidates(raw,latest,night,{})
    assert gaps == [date(2026,12,d) for d in [6,7]]
    assert collect.repair_candidates(raw,latest,night,{'2026-12-07':2}) == [gaps[0]]
    with patch.object(collect.subprocess, 'run', return_value=Mock(returncode=22,stdout='429')) as request:
        try:
            collect.collect(raw, gaps[0])
        except collect.ArchiveRestricted:
            pass
        else:
            raise AssertionError('archive restriction ignored')
        assert request.call_count == 1 and not (raw / str(gaps[0])).exists()
    with patch.object(collect.subprocess, 'run', return_value=Mock(returncode=22,stdout='503')) as request, patch.object(collect,'sleep') as backoff:
        try:
            collect.collect(raw, gaps[1])
        except ValueError:
            pass
        else:
            raise AssertionError('unavailable archive accepted')
        assert request.call_count == 2 and not (raw / str(gaps[1])).exists()
        backoff.assert_called_once_with(10)

# Same limit of four. A simultaneous fourth admission waits 2.25s, never fails early.
with patch.object(transport,'_next_start',0), patch.object(transport.time,'monotonic',return_value=10), \
     patch.object(transport.time,'sleep') as wait:
    for _ in range(4):
        transport._admit()
    assert [c.args[0] for c in wait.call_args_list] == [0,.75,1.5,2.25]
    try:
        transport._admit()
    except transport.TemporaryFailure:
        pass
    else:
        raise AssertionError('admission backlog unlimited')
with patch.object(transport,'_failures',2), patch.object(transport,'_pause') as pause, \
     patch('public_browser.response_body',side_effect=RequestBudgetExpired('local deadline')):
    try:
        transport._browser('https://www.boatrace.jp/')
    except RequestBudgetExpired:
        pass
    else:
        raise AssertionError('local deadline swallowed')
    assert transport._failures == 2
    pause.assert_not_called()
print('PASS: late trigger, slot conflicts, handoff, heartbeat, archive gaps and unchanged source limits')

