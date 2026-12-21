"""Offline transport admission, access denial, and reference completeness checks."""
import sys
import itertools
from pathlib import Path
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stable_transport as t
from early_odds_policy import reference_class,choose_reference
from datetime import datetime,timezone
assert t.retry_after('120',0)==120
assert t.retry_after('bad',0)==0
with patch.object(t,'_loaded',True),patch.object(t,'_persist_locked'), \
     patch.object(t,'_pause_reason',''),patch.object(t,'_pause_until',0), \
     patch.object(t,'_browser_once',False),patch.object(t.time,'time',return_value=10000) as timer:
    t._deny_http(403,None)
    assert t.snapshot()['pause_until_epoch']==10300 and not t.allowed()
    timer.return_value=10001
    t._deny_http(403,None)
    assert t.snapshot()['pause_until_epoch']==10300  # concurrent denial
    timer.return_value=10301
    assert t.allowed() and t.recovery_required()
    t._deny_http(403,None)
    assert t.snapshot()['pause_until_epoch']==10601  # repeated 403: no hour-long wait
    timer.return_value=10602
    t.index_verified()
    t._deny_http(403,'600')
    assert t.snapshot()['pause_until_epoch']==11202  # no internal hour-long floor
    timer.return_value=11203
    t.index_verified()
    t._deny_http(403,'7200')
    assert t.snapshot()['pause_until_epoch']==18403  # server delay retained
    timer.return_value=18404
    t.index_verified()
    t._deny_http(429,None)
    assert t.snapshot()['pause_until_epoch']==22004
    timer.return_value=22005
    t.index_verified()
    t._deny_http(401,None)
    assert t.snapshot()['pause_until_epoch']==25605
print('PASS: no fixed one-hour HTTP 403 wait, including repeated denial; server Retry-After retained')
url='https://www.boatrace.jp/owpc/pc/race/pay?hd=20261204'
with patch.object(t,'_admit'),patch.object(t,'_http',return_value=b'complete') as http:
    assert t.fetch(url,lambda b:False)==b'complete'
    assert http.call_count==1
with patch.object(t,'_admit'),patch.object(t,'_http',side_effect=t.AccessPaused('403')),patch('public_browser.response_body') as browser:
    try:t.fetch(url,lambda b:True)
    except t.AccessPaused:pass
    else:raise AssertionError('access denial lost')
    browser.assert_not_called()
with patch.object(t,'_admit'),patch.object(t,'_http',side_effect=t.TemporaryFailure('timeout')),patch('public_browser.response_body') as browser:
    try:t.fetch(url,lambda b:True)
    except t.TemporaryFailure:pass
    else:raise AssertionError('timeout lost')
    browser.assert_not_called()
with patch.object(t,'_admit'),patch.object(t,'_http',return_value=b'html shell'),patch('public_browser.response_body',return_value=b'dom') as browser:
    assert t.fetch(url,lambda b:True)==b'dom'
    browser.assert_called_once()
with patch.object(t,'_admit'),patch.object(t,'_browser_preferred',return_value=False),patch.object(t,'allowed',return_value=True),patch.object(t,'_prefer_browser') as prefer,patch.object(t,'_http',side_effect=t.ConnectionFailure('network timeout')),patch('public_browser.response_body',return_value=b'dom') as browser:
    assert t.fetch(url,lambda b:False)==b'dom'
    prefer.assert_called_once()
    browser.assert_called_once()
with patch.object(t,'_admit'),patch.object(t,'_browser_preferred',return_value=False),patch.object(t,'allowed',return_value=False),patch.object(t,'_http',side_effect=t.ConnectionFailure('network timeout')),patch('public_browser.response_body') as browser:
    try:t.fetch(url,lambda b:False)
    except t.ConnectionFailure:pass
    else:raise AssertionError('shared pause bypassed')
    browser.assert_not_called()
with patch.object(t,'_admit'),patch.object(t,'_browser_preferred',return_value=True),patch.object(t,'_http') as http,patch('public_browser.response_body',return_value=b'dom') as browser:
    assert t.fetch(url,lambda b:False)==b'dom'
    http.assert_not_called()
    browser.assert_called_once()
with patch.object(t,'_admit',side_effect=t.AccessPaused('cooldown')),patch('public_browser.response_body') as browser:
    try:t.fetch(url,lambda b:False)
    except t.AccessPaused:pass
    else:raise AssertionError('cooldown bypassed')
    browser.assert_not_called()
keys=['-'.join(map(str,k)) for k in itertools.combinations(range(1,7),3)]
base={'page':'odds3f','status':'missing','reason':'odds incomplete; retry within observation window','fetched_at':'2026-12-04T08:00:30+09:00','publisher_at':'2026-12-04T08:00:00+09:00','deadline':'2026-12-04T10:00:00+09:00'}
a=dict(base,odds={k:(None if i==0 else 3.0) for i,k in enumerate(keys)})
assert reference_class(a)==('partial',19)
bad=dict(a,publisher_at='2026-12-04T09:00:00+09:00')
assert reference_class(bad)==('failed',0)
assert choose_reference(a,bad)['status']=='partial'
complete=dict(base,status='saved',odds={k:3.0 for k in keys})
assert choose_reference(a,complete)['status']=='saved'
assert choose_reference(complete,a)==complete
assert reference_class(dict(a,odds={k:None for k in keys}))==('unavailable',0)
assert reference_class(dict(a,odds={keys[0]:3.0}))==('failed',0)
print('PASS: HTTP priority, no fallback on access restriction; ordinary browser preference and network-failure fallback, partial odds and immutable complete capture')

# A successful ordinary browser observation resets the consecutive failure
# streak, without altering an explicit access cooldown.
with patch.object(t,'_failures',2),patch.object(t,'_pause_until',123456789),patch('public_browser.response_body',return_value=b'dom'):
    assert t._browser(url)==b'dom'
    assert t._failures==0 and t._pause_until==123456789
with patch.object(t,'_failures',2),patch.object(t,'_pause') as pause,patch('public_browser.response_body',side_effect=OSError('access restricted')):
    try:t._browser(url)
    except OSError:pass
    else:raise AssertionError('access denial lost')
    pause.assert_called_once_with(3600,'browser access restricted')
print('PASS: browser success resets failure streak; explicit cooldown preserved')
from public_browser import BrowserAccessDenied,BrowserDisabled
with patch.object(t,'_deny_http') as deny,patch('public_browser.response_body',side_effect=BrowserAccessDenied(403,'600')):
    try:t._browser(url)
    except t.AccessPaused:pass
    else:raise AssertionError('browser denial lost')
    deny.assert_called_once_with(403,'600')
with patch.object(t,'_deny_http') as deny,patch('public_browser.response_body',side_effect=OSError('public browser HTTP 403')):
    try:t._browser(url)
    except OSError:pass
    else:raise AssertionError('browser denial lost')
    deny.assert_called_once_with(403,None)
with patch.object(t,'_deny_http') as deny,patch('public_browser.response_body',side_effect=BrowserDisabled('already restricted')):
    try:t._browser(url)
    except t.TemporaryFailure:pass
    else:raise AssertionError('disabled browser allowed')
    deny.assert_not_called()
print('PASS: known browser 403 uses same bounded server-aware policy; disabled browser does not extend wait')

from datetime import timedelta
from delay_recovery import delayed_record,recovery_due
planned=datetime.fromisoformat('2026-12-16T10:00:00+09:00')
cut=planned+timedelta(minutes=8)
window=timedelta(seconds=55)
late=dict(complete,deadline=cut.isoformat(),fetched_at=(planned+timedelta(seconds=65)).isoformat(),publisher_at=planned.isoformat())
r=delayed_record(late,planned,cut,window,8)
assert r['quality']=='delayed_reference_only' and r['delay_seconds']==65 and r['missed_slot']==8
assert delayed_record(dict(late,fetched_at=planned.isoformat()),planned,cut,window,8) is None
assert delayed_record(dict(late,fetched_at=cut.isoformat()),planned,cut,window,8) is None
assert delayed_record(dict(late,publisher_at=cut.isoformat()),planned,cut,window,8) is None
assert not recovery_due(r,{},planned+window,cut)
assert recovery_due({}, {},planned+window,cut)
assert not recovery_due({}, {'attempts':2},planned+window,cut)
assert not recovery_due({}, {'attempts':1,'attempted_at':planned.isoformat()},planned+timedelta(seconds=20),cut)
assert not recovery_due({}, {},cut-timedelta(seconds=20),cut)
with patch('public_browser.response_body',return_value=b'dom') as browser:
    with t.request_budget(5):
        assert t._browser(url)==b'dom'
        assert 0<browser.call_args.kwargs['timeout_s']<=5
    assert getattr(t._local,'budget_end',None) is None
with t.request_budget(0):
    try:t.fetch(url,lambda b:False)
    except t.TemporaryFailure:pass
    else:raise AssertionError('expired local budget accepted')
print('PASS: delayed reference strictly separated, bounded retries and deadline budget')

# A connection failure temporarily selects Chromium for just this page.
# Healthy markets continue to use their existing HTTP sessions.
import os
book=url.replace('/pay?', '/odds2tf?')
with patch.dict(os.environ,BOATRACE_PREFER_BROWSER='0'), patch.object(t,'_admit'), \
     patch.object(t,'_browser_by_page',{}), patch.object(t,'_browser_until',0), \
     patch.object(t,'_persist_locked'), patch.object(t.time,'time',return_value=5000) as timer, \
     patch.object(t,'_http',side_effect=[t.ConnectionFailure('timeout'),b'other',b'recovered']) as direct, \
     patch.object(t,'_browser',return_value=b'dom') as browser:
    assert t.fetch(book,lambda body:False)==b'dom'
    assert t.fetch(book,lambda body:False)==b'dom'
    assert t.fetch(url,lambda body:False)==b'other'
    assert direct.call_count==2
    timer.return_value=5091
    assert t.fetch(book,lambda body:False)==b'recovered'
    assert browser.call_count==2 and direct.call_count==3
    with patch.object(t,'_pause_until',6000):
        try:t.fetch(book,lambda body:False)
        except t.AccessPaused:pass
        else:raise AssertionError('persisted pause bypassed')
    assert browser.call_count==2 and direct.call_count==3
workflow=(Path(__file__).resolve().parents[1]/'.github/workflows/collect-live.yml').read_text()
assert "BOATRACE_TRANSPORT: http_first" in workflow and "BOATRACE_PREFER_BROWSER: '0'" in workflow
assert "BOATRACE_PREFER_BROWSER: '1'" not in workflow
print('PASS: HTTP recovery by page type and binding site-wide cooldown')

from tempfile import TemporaryDirectory
import json
from model import next_races
with TemporaryDirectory() as tmp:
    root=Path(tmp)/'2026-12-17'
    root.mkdir()
    state=root/'http_transport_state.json'
    now=datetime.fromisoformat('2026-12-17T12:00:00+09:00')
    (root/'schedule.json').write_text(json.dumps(dict(date=root.name,races={
        '01-01':dict(status='scheduled',deadline_jst='13:20')})))
    with patch.dict(os.environ,BOATRACE_TRANSPORT_STATE=str(state)), patch.object(t,'_loaded',False), \
         patch.object(t,'_pause_until',0),patch.object(t,'_pause_reason',''), \
         patch.object(t.time,'time',return_value=now.timestamp()) as clock:
        t._pause(3600,'HTTP 403')
        t._loaded=False
        assert not t.allowed() and t.recovery_required()
        t.index_verified()
        assert not t.allowed()
        assert next_races.publish(root,now)
        packet=lambda:json.loads((root/'next_races.json').read_text())
        assert packet()['collection']['status']=='paused'
        assert not next_races.publish(root,now+timedelta(seconds=1))
        clock.return_value+=3601
        assert t.allowed() and t.recovery_required()
        assert next_races.publish(root,now+timedelta(seconds=3601))
        assert packet()['collection']['status']=='awaiting_index'
        t._pause(7200,'HTTP 429')
        t.index_verified()
        assert not t.allowed() and t.recovery_required()
        clock.return_value+=7201
        t.index_verified()
        t._loaded=False
        assert t.allowed() and not t.recovery_required()
        assert next_races.publish(root,now+timedelta(seconds=10802))
        assert 'collection' not in packet()
print('PASS: persisted denial, restart, index recovery, extended cooldown and compact status')

with patch.dict(os.environ,BOATRACE_PREFER_BROWSER='0'), patch.object(t,'_persist_locked'), \
     patch.object(t,'_pause_reason','HTTP 403'),patch.object(t,'_pause_until',5000), \
     patch.object(t,'_browser_by_page',{}),patch.object(t,'_browser_once',False), \
     patch.object(t.time,'time',return_value=4999) as timer,patch.object(t,'_admit'), \
     patch.object(t,'_http',return_value=b'http') as direct,patch.object(t,'_browser',return_value=b'dom') as browser:
    try:t.fetch(book,lambda body:False)
    except t.AccessPaused:pass
    else:raise AssertionError('denial bypassed')
    browser.assert_not_called()
    direct.assert_not_called()
    timer.return_value=5001
    assert t.fetch(url,lambda body:False)==b'http'
    assert not t.snapshot()['browser_once_pending']
    t.index_verified()
    assert t.snapshot()['browser_once_pending']
    assert t.fetch(book,lambda body:False)==b'dom'
    assert t.fetch(book,lambda body:False)==b'http'
    assert browser.call_count==1 and direct.call_count==2
    for reason in ('HTTP 401','HTTP 429','browser access restricted'):
        t._pause(5,reason)
        timer.return_value+=6
        t.index_verified()
        assert not t.snapshot()['browser_once_pending']
print('PASS: verified recovery, one browser request, automatic HTTP return')

with patch.dict(os.environ,BOATRACE_PREFER_BROWSER='0',BOATRACE_BROWSER_PAGES='pay,raceresult,beforeinfo,odds3t,odds2tf'), \
     patch.object(t,'_persist_locked'),patch.object(t,'_loaded',True), \
     patch.object(t,'_pause_reason','HTTP 403'),patch.object(t,'_pause_until',5000), \
     patch.object(t,'_browser_by_page',{}),patch.object(t,'_browser_until',0),patch.object(t,'_browser_once',False), \
     patch.object(t.time,'time',return_value=4999) as timer,patch.object(t,'_admit'), \
     patch.object(t,'_http',return_value=b'http') as direct,patch.object(t,'_browser',return_value=b'dom') as browser:
    try:t.fetch(url,lambda body:False)
    except t.AccessPaused:pass
    else:raise AssertionError('configured routing bypassed cooldown')
    browser.assert_not_called();direct.assert_not_called()
    timer.return_value=5001
    assert t.fetch(url,lambda body:False)==b'dom'
    t.index_verified()
    assert not t.snapshot()['browser_once_pending']
    for page in ('beforeinfo','odds3t','odds2tf','raceresult'):
        assert t.fetch('https://www.boatrace.jp/owpc/pc/race/'+page,lambda body:False)==b'dom'
    for page in ('racelist','odds3f'):
        assert t.fetch('https://www.boatrace.jp/owpc/pc/race/'+page,lambda body:False)==b'http'
    assert browser.call_count==5 and direct.call_count==2
    assert t.snapshot()['browser_configured_pages']==['beforeinfo','odds2tf','odds3t','pay','raceresult']
# Browser routing order is immaterial; the final trio lane is now included.
configured = next(line.split("'",2)[1] for line in workflow.splitlines() if "BOATRACE_BROWSER_PAGES:" in line)
assert set(configured.split(","))=={"pay","raceresult","beforeinfo","odds3t","odds2tf","odds3f"}
print('PASS: scoped browser-first production routes and verified schedule recovery without cooldown bypass')

with patch.object(t,'_page_stats',{}), patch.object(t.time,'monotonic',side_effect=[10,12,20,23]):
    assert t._measured_request('racelist','http',lambda url:b'ok',url)==b'ok'
    def denied(url):
        raise t.TemporaryFailure('official HTTP 403')
    try:
        t._measured_request('racelist','http',denied,url)
    except t.TemporaryFailure:
        pass
    else:
        raise AssertionError('access error was swallowed')
    metrics=t.snapshot()['page_transport']['racelist']['http']
    assert metrics=={'success':1,'error':0,'http_403':1,'seconds':5.0,'max_seconds':3}
print('PASS: per-page transport measurement preserves result and error')

