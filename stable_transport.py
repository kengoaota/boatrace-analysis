"""Bounded HTTP-first transport with explicitly selected browser-first pages.

Shared access cooldown always applies, regardless of the configured transport.
"""
import os
import json
import threading
from contextlib import contextmanager
import time
from pathlib import Path
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

_lock=threading.Lock()
_gate=threading.BoundedSemaphore(4)
_local=threading.local()
_next_start=0.0
_pause_until=0.0
_pause_reason=''
_loaded=False
_counts={}
_page_stats={}
_failures=0
_browser_until=0.0
_browser_by_page={}
_browser_once=False

class AccessPaused(OSError): pass
class TemporaryFailure(OSError): pass
class ConnectionFailure(TemporaryFailure): pass

@contextmanager
def request_budget(seconds):
    previous=getattr(_local,'budget_end',None)
    until=time.monotonic()+max(0,seconds)
    _local.budget_end=min(previous,until) if previous is not None else until
    try:yield
    finally:_local.budget_end=previous

def _remaining(default):
    until=getattr(_local,'budget_end',None)
    if until is None:return default
    remaining=until-time.monotonic()
    if remaining<=0:raise TemporaryFailure('local request time budget exhausted')
    return min(default,remaining)


def _inc(key):
    _counts[key]=_counts.get(key,0)+1

def _load_locked():
    global _loaded,_pause_until,_pause_reason,_browser_until
    if _loaded:return
    _loaded=True
    path=os.environ.get('BOATRACE_TRANSPORT_STATE')
    if path:
        try:
            state=json.loads(Path(path).read_text())
            _pause_until=float(state.get('pause_until_epoch',0))
            _pause_reason=str(state.get('reason',''))
            _browser_until=float(state.get('browser_until_epoch',0))
            for name,until in (state.get('browser_by_page') or {}).items():
                if isinstance(until,(float,int)) and until>time.time():
                    _browser_by_page[name]=until
        except (OSError,ValueError,TypeError):pass

def _persist_locked():
    path=os.environ.get('BOATRACE_TRANSPORT_STATE')
    if not path:return
    p=Path(path)
    try:
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps({'pause_until_epoch':_pause_until,'reason':_pause_reason,'browser_until_epoch':_browser_until,'browser_by_page':{k:v for k,v in _browser_by_page.items() if v>time.time()}}))
        tmp.replace(p)
    except OSError:pass

def retry_after(value,now):
    if not value:return 0
    try:return max(0,int(value))
    except (ValueError,TypeError):
        try:return max(0,parsedate_to_datetime(value).timestamp()-now)
        except (ValueError,TypeError,OverflowError):return 0

def _pause_locked(seconds,reason):
    global _pause_until,_pause_reason,_browser_once
    until=time.time()+seconds
    if until>=_pause_until:
        _browser_once=False
        _pause_until=until
        _pause_reason=reason
        _persist_locked()
    _inc('pause_events')

def _pause(seconds,reason):
    with _lock:
        _load_locked()
        _pause_locked(seconds,reason)

def _deny_http(code,header):
    """A 403 never imposes the internal one-hour cooldown; respect Retry-After."""
    with _lock:
        _load_locked()
        now=time.time()
        reason='HTTP '+str(code)
        delay=max(300 if code==403 else 3600,retry_after(header,now))
        if code==403:
            if not header and _pause_reason==reason and _pause_until>now:
                # Concurrent already-issued requests belong to the same denial.
                _inc('pause_events')
                return
        _pause_locked(delay,reason)

def _check_locked():
    _load_locked()
    if time.time()<_pause_until:
        _inc('deferred')
        raise AccessPaused('official source cooldown: '+_pause_reason)

def allowed():
    with _lock:
        _load_locked()
        return time.time()>=_pause_until

def recovery_required():
    with _lock:
        _load_locked()
        return _pause_until>0 and _pause_reason in ('HTTP 401','HTTP 403','HTTP 429','browser access restricted')

def _configured_browser_pages():
    return frozenset(s.strip() for s in os.environ.get('BOATRACE_BROWSER_PAGES','').split(',') if s.strip())

def index_verified():
    """A successful post-cooldown schedule refresh releases the live queue."""
    global _pause_until,_pause_reason,_browser_once
    with _lock:
        _load_locked()
        if _pause_until and time.time()>=_pause_until:
            _browser_once=(_pause_reason=='HTTP 403' and not _configured_browser_pages())
            _pause_until=0.0
            _pause_reason=''
            _persist_locked()
            _inc('index_recovered')

def snapshot():
    with _lock:
        _load_locked()
        return {'mode':'http_first','counts':dict(_counts),'paused':time.time()<_pause_until,
                'browser_once_pending':_browser_once,
                'pause_until_epoch':_pause_until,'reason':_pause_reason,'max_concurrent':4,
                'preferred_transport':'browser' if os.environ.get('BOATRACE_PREFER_BROWSER')=='1' or time.time()<_browser_until else 'http',
                'browser_configured_pages':sorted(_configured_browser_pages()),
                'browser_until_epoch':_browser_until,'browser_by_page':{k:v for k,v in _browser_by_page.items() if v>time.time()},
                'page_transport':{p:{mode:dict(values) for mode,values in modes.items()} for p,modes in _page_stats.items()}}

def _admit():
    global _next_start
    with _lock:
        _check_locked()
        now=time.monotonic()
        if _next_start-now>3*0.75:  # Four starts, still 750ms apart.
            raise TemporaryFailure('official request admission busy')
        start=max(now,_next_start)
        _next_start=start+0.75
    time.sleep(max(0,start-time.monotonic()))
    with _lock:_check_locked()

def _success():
    global _failures
    with _lock:
        _failures=0
        _inc('http_200')

def _temporary(reason,minimum=0):
    global _failures
    with _lock:
        _failures+=1
        n=_failures
        _inc('temporary_failure')
    if minimum or n>=3:
        _pause(max(minimum,min(120,15*2**min(n-3,3)) if n>=3 else 0),reason)

def _http(url):
    import requests
    import urllib3
    if not hasattr(_local,'session'):
        _local.session=requests.Session()
    try:
        # Leave part of a timed request's budget for rendering if necessary.
        timed=getattr(_local,'budget_end',None) is not None
        with _local.session.get(url,timeout=(_remaining(4 if timed else 5),_remaining(8 if timed else 16)),stream=True,allow_redirects=False) as r:
            code=r.status_code
            with _lock:_inc('http_'+str(code) if code!=200 else 'http_response')
            if code in (401,403,429):
                # HTTP 403 is handled by fetch() as a page-local browser fallback.
                # 401/429 remain explicit shared access denials.
                if code != 403:
                    _deny_http(code,r.headers.get('Retry-After'))
                    raise AccessPaused('official HTTP '+str(code)+'; no browser retry')
                raise TemporaryFailure('official HTTP 403')
            if code>=500:
                _temporary('HTTP '+str(code),retry_after(r.headers.get('Retry-After'),time.time()))
                raise TemporaryFailure('official HTTP '+str(code))
            if code!=200:raise OSError('official HTTP '+str(code))
            body=r.raw.read(2_000_001,decode_content=True)
            if len(body)>2_000_000:raise ValueError('response exceeded size limit')
            _success()
            return body
    except (requests.RequestException,urllib3.exceptions.HTTPError) as exc:
        _temporary(type(exc).__name__)
        raise ConnectionFailure('official HTTP transport: '+str(exc)) from exc

def _prefer_browser(page,seconds=90):
    # A broken page must not route every venue/market through Chromium.
    with _lock:
        _load_locked()
        _browser_by_page[page]=max(_browser_by_page.get(page,0),time.time()+seconds)
        _persist_locked()
        _inc('browser_switch')

def _browser_preferred(page):
    global _browser_once
    from public_browser import is_restricted
    with _lock:
        _check_locked()
        # Fixed page routing, never an alternate retry during an active denial.
        # After the cooldown, the selected schedule transport gets the one
        # index check; the live queue is released only if that check verifies.
        if page in _configured_browser_pages():return True
        if is_restricted():return False
        # The schedule probe must succeed through the original transport.
        if _pause_reason=='HTTP 403' and _pause_until:
            return False
        if _browser_once and page!='pay':
            _browser_once=False
            _browser_by_page.pop(page,None)
            _persist_locked()
            _inc('browser_once_started')
            return True
        return (os.environ.get('BOATRACE_PREFER_BROWSER')=='1' or
                time.time()<max(_browser_until,_browser_by_page.get(page,0)))

def _browser(url):
    global _failures
    from public_browser import BrowserAccessDenied, BrowserDisabled, RequestBudgetExpired, response_body
    try:
        budget=getattr(_local,'budget_end',None)
        body=response_body(url,timeout_s=_remaining(50)) if budget is not None else response_body(url)
    except (RequestBudgetExpired, TemporaryFailure):
        # A local deadline is independent of host failures or denials.
        with _lock:_inc('budget_expired')
        raise
    except BrowserAccessDenied as exc:
        _deny_http(exc.status,exc.retry_after)
        raise AccessPaused(str(exc)) from exc
    except BrowserDisabled as exc:
        # Browser stays disabled for this process; do not extend the site's cooldown.
        raise TemporaryFailure(str(exc)) from exc
    except OSError as exc:
        if 'HTTP 403' in str(exc) and not any('HTTP '+str(s) in str(exc) for s in (401,429)):
            _deny_http(403,None)
        elif 'access restricted' in str(exc) or any('HTTP '+str(s) in str(exc) for s in (401,429)):
            _pause(3600,'browser access restricted')
        else:
            _temporary('browser transport: '+str(exc))
        raise
    with _lock:
        # Browser success ends a consecutive transport-failure streak. It must
        # never shorten a persisted pause (including an explicit access denial).
        _failures=0
        _inc('browser_success')
    return body

def _measured_request(page,mode,request,url):
    started=time.monotonic()
    outcome='success'
    try:
        return request(url)
    except Exception as exc:
        outcome='http_403' if 'HTTP 403' in str(exc) else 'error'
        raise
    finally:
        elapsed=time.monotonic()-started
        with _lock:
            stats=_page_stats.setdefault(page,{}).setdefault(mode,{'success':0,'error':0,'http_403':0,'seconds':0.0,'max_seconds':0.0})
            stats[outcome]+=1
            stats['seconds']+=elapsed
            stats['max_seconds']=max(stats['max_seconds'],elapsed)

def fetch(url,needs_render):
    if urlsplit(url).scheme!='https' or urlsplit(url).hostname!='www.boatrace.jp':
        raise ValueError('unexpected public source')
    if not _gate.acquire(timeout=_remaining(3)):
        raise TemporaryFailure('official concurrency limit busy')
    try:
        _admit()
        _remaining(50)
        page=urlsplit(url).path.rsplit('/',1)[-1]
        if _browser_preferred(page):
            return _measured_request(page,'browser',_browser,url)
        try:
            body=_measured_request(page,'http',_http,url)
        except ConnectionFailure:
            # Transport failures only; never use an alternative to bypass explicit access denial.
            if not allowed():raise
            _prefer_browser(page)
            _admit()
            return _measured_request(page,'browser',_browser,url)
        except TemporaryFailure as exc:
            if str(exc) != 'official HTTP 403':
                raise
            # A plain HTTP 403 is page-local: switch this page to the ordinary
            # public browser immediately without pausing unrelated collectors.
            _prefer_browser(page,seconds=300)
            with _lock:_inc('http_403_browser_fallback')
            _admit()
            return _measured_request(page,'browser',_browser,url)
        if needs_render(body):
            _prefer_browser(page,seconds=300)
            _admit()
            return _measured_request(page,'browser',_browser,url)
        with _lock:_inc("http_direct")
        return body
    finally:
        _gate.release()

