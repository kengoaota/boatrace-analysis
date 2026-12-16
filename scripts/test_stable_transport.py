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
