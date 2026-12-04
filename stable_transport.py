"""Bounded HTTP-first transport for official public pages.

No identity changes or alternate transport after HTTP access denial.
Browser rendering is permitted only for a successful, recognizable public HTML shell.
"""
import os
import json
import threading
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
_failures=0

class AccessPaused(OSError): pass
class TemporaryFailure(OSError): pass

def _inc(key):
    _counts[key]=_counts.get(key,0)+1

def _load_locked():
    global _loaded,_pause_until,_pause_reason
    if _loaded:return
    _loaded=True
    path=os.environ.get('BOATRACE_TRANSPORT_STATE')
    if path:
        try:
            state=json.loads(Path(path).read_text())
            _pause_until=float(state.get('pause_until_epoch',0))
            _pause_reason=str(state.get('reason',''))
        except (OSError,ValueError,TypeError):pass

def _persist_locked():
    path=os.environ.get('BOATRACE_TRANSPORT_STATE')
    if not path:return
    p=Path(path)
    try:
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps({'pause_until_epoch':_pause_until,'reason':_pause_reason}))
        tmp.replace(p)
    except OSError:pass

def retry_after(value,now):
    if not value:return 0
    try:return max(0,int(value))
    except (ValueError,TypeError):
        try:return max(0,parsedate_to_datetime(value).timestamp()-now)
        except (ValueError,TypeError,OverflowError):return 0

def _pause(seconds,reason):
    global _pause_until,_pause_reason
    with _lock:
        _load_locked()
        until=time.time()+seconds
        if until>=_pause_until:
            _pause_until=until
            _pause_reason=reason
            _persist_locked()
        _inc('pause_events')

def _check_locked():
    _load_locked()
    if time.time()<_pause_until:
        _inc('deferred')
        raise AccessPaused('official source cooldown: '+_pause_reason)

def allowed():
    with _lock:
        _load_locked()
        return time.time()>=_pause_until

def snapshot():
    with _lock:
        _load_locked()
        return {'mode':'http_first','counts':dict(_counts),'paused':time.time()<_pause_until,
                'pause_until_epoch':_pause_until,'reason':_pause_reason,'max_concurrent':4}

def _admit():
    global _next_start
    with _lock:
        _check_locked()
        now=time.monotonic()
        if _next_start-now>2:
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
        with _local.session.get(url,timeout=(5,16),stream=True,allow_redirects=False) as r:
            code=r.status_code
            with _lock:_inc('http_'+str(code) if code!=200 else 'http_response')
            if code in (401,403,429):
                delay=max(3600,retry_after(r.headers.get('Retry-After'),time.time()))
                _pause(delay,'HTTP '+str(code))
                raise AccessPaused('official HTTP '+str(code)+'; no browser retry')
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
        raise TemporaryFailure('official HTTP transport: '+str(exc)) from exc

def fetch(url,needs_render):
    if urlsplit(url).scheme!='https' or urlsplit(url).hostname!='www.boatrace.jp':
        raise ValueError('unexpected public source')
    if not _gate.acquire(timeout=3):
        raise TemporaryFailure('official concurrency limit busy')
    try:
        _admit()
        body=_http(url)
        if needs_render(body):
            # Only successful recognized shell, never after denial, timeout or missing numerical quotes.
            _admit()
            from public_browser import response_body
            try:
                body=response_body(url)
            except OSError as exc:
                if 'access restricted' in str(exc) or any('HTTP '+str(s) in str(exc) for s in (401,403,429)):
                    _pause(3600,'browser access restricted')
                raise
            with _lock:_inc('browser_render')
        return body
    finally:
        _gate.release()
