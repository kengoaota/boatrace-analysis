"""Ordinary browser transport for public PC pages; no login, retries or access bypass."""
import asyncio
import atexit
import os
import threading
import time
from urllib.parse import urlsplit

_lock=threading.Lock()
_loop=None
_thread=None
_browser=None
_manager=None
_gate=None
_restricted=False
_lane_locks={}
_lane_contexts={}
_lane_pages={}

class RequestBudgetExpired(OSError):
    pass

class BrowserAccessDenied(OSError):
    def __init__(self,status,retry_after=None):
        super().__init__('public browser HTTP '+str(status))
        self.status=status
        self.retry_after=retry_after

class BrowserDisabled(OSError):
    pass

def is_restricted():
    return bool(_restricted)

def _lane(kind):
    if kind=='odds2tf': return 'exacta'
    if kind=='odds3t': return 'trifecta'
    if kind in ('odds3f','racelist'): return 'odds'
    return 'race'

async def _start():
    global _browser,_manager,_gate,_lane_locks
    from playwright.async_api import async_playwright
    _manager=await async_playwright().start()
    _browser=await _manager.chromium.launch(headless=True)
    _gate=asyncio.Semaphore(4)
    _lane_locks={name:asyncio.Lock() for name in ('exacta','trifecta','odds','race')}

def _run(loop):
    asyncio.set_event_loop(loop)
    loop.run_forever()

def _ensure():
    global _loop,_thread
    with _lock:
        if _loop is None:
            loop=asyncio.new_event_loop()
            th=threading.Thread(target=_run,args=(loop,),daemon=True)
            th.start()
            try:
                asyncio.run_coroutine_threadsafe(_start(),loop).result(timeout=25)
            except Exception:
                loop.call_soon_threadsafe(loop.stop)
                raise
            _loop,_thread=loop,th
        return _loop

def _exacta_render_quality(doc):
    """Rank a single rendered snapshot; never merge odds across observations."""
    from exacta_odds import exacta_observation
    from odds_metadata import odds_metadata
    final, updated = odds_metadata(doc)
    if not final and updated is None:
        return -1
    q = exacta_observation(doc)
    return q['valid_quotes'] if q['matrix_complete'] else -1


async def _body(url):
    global _restricted
    from playwright.async_api import TimeoutError as BrowserTimeout
    from urllib.parse import parse_qs
    from bs4 import BeautifulSoup
    from race_pages import parse_odds
    from odds_metadata import odds_metadata
    kind=urlsplit(url).path.rsplit('/',1)[-1]
    lane=_lane(kind)
    async with _gate, _lane_locks[lane]:
        if _restricted: raise BrowserDisabled('public browser unavailable after access denial')
        context=_lane_contexts.get(lane)
        page=_lane_pages.get(lane)
        if context is None or page is None or page.is_closed():
            context=await _browser.new_context(viewport={'width':1280,'height':900},locale='ja-JP',timezone_id='Asia/Tokyo')
            page=await context.new_page()
            _lane_contexts[lane]=context
            _lane_pages[lane]=page
            def response(r):
                global _restricted
                host=urlsplit(r.url).hostname or ''
                if (host=='boatrace.jp' or host.endswith('.boatrace.jp')) and r.status in (401,403,429):
                    _restricted=BrowserAccessDenied(r.status,r.headers.get('retry-after'))
            page.on('response',response)
        try:
            r=await page.goto(url,wait_until='domcontentloaded',timeout=22000)
            if _restricted: raise _restricted
            if r and r.status in (401,403,429):
                _restricted=BrowserAccessDenied(r.status,r.headers.get('retry-after'))
                raise _restricted
            if not r or r.status!=200: raise OSError('public browser HTTP '+str(r.status if r else None))
            if urlsplit(page.url).path!=urlsplit(url).path or parse_qs(urlsplit(page.url).query)!=parse_qs(urlsplit(url).query):
                raise ValueError('unexpected browser page identity')
            best_exacta=None
            best_quality=-1
            partial_seen=0
            for _ in range(14):
                if _restricted: raise _restricted
                raw=(await page.content()).encode('utf-8')
                if len(raw)>2_000_000: raise ValueError('response exceeded size limit')
                doc=BeautifulSoup(raw,'lxml')
                if doc.select_one('.contentsFrame1'):
                    if kind in ('odds3t','odds3f'):
                        try:
                            parse_odds(doc,kind)
                            final, updated=odds_metadata(doc)
                            if final or updated is not None:return raw
                        except ValueError: pass
                    elif kind=='odds2tf':
                        # The first table cell can appear before all 30 ordered
                        # quotes render. Observe the same page, not another request.
                        quality=_exacta_render_quality(doc)
                        if quality==30:return raw
                        if quality>=0:
                            if quality>best_quality:
                                best_exacta,best_quality=raw,quality
                            partial_seen+=1
                            if partial_seen>=4:return best_exacta
                    elif kind=='pay':
                        if doc.select('td[data-href]'):return raw
                    elif doc.select('.contentsFrame1 table tr td'):return raw
                await page.wait_for_timeout(1000)
            return best_exacta if best_exacta is not None else raw
        except BrowserTimeout as exc:
            if _restricted:raise _restricted from exc
            raise OSError('public browser page timed out') from exc

def _permit_index_recovery(url):
    """Retry a public index in the existing browser only after the 403 pause.

    The transport's persisted cooldown is binding; never reset 401/429,
    never retry before expiry, and never switch identity or browser context.
    The collector still requires a verified index before releasing other pages.
    """
    global _restricted
    if urlsplit(url).path.rsplit('/',1)[-1]!='pay':
        return
    from stable_transport import snapshot
    state=snapshot()
    until=float(state.get('pause_until_epoch') or 0)
    if state.get('reason')!='HTTP 403' or state.get('paused') or not until or time.time()<until:
        return
    with _lock:
        if isinstance(_restricted,BrowserAccessDenied) and _restricted.status==403:
            _restricted=False

def response_body(url,timeout_s=50):
    if urlsplit(url).scheme!='https' or urlsplit(url).hostname!='www.boatrace.jp':
        raise ValueError('unexpected public source')
    try:
        end=time.monotonic()+max(0,timeout_s)
        _permit_index_recovery(url)
        loop=_ensure()
        remaining=end-time.monotonic()
        if remaining<=0:
            if _restricted:raise BrowserDisabled('public browser unavailable after access denial')
            raise RequestBudgetExpired('public browser startup exceeded request budget')
        future=asyncio.run_coroutine_threadsafe(_body(url),loop)
        try: return future.result(timeout=remaining)
        except TimeoutError as exc:
            future.cancel()
            if _restricted:raise _restricted from exc
            if timeout_s<50:raise RequestBudgetExpired('public browser request budget exhausted') from exc
            raise OSError('public browser request timed out') from exc
    except (OSError,ValueError): raise
    except Exception as exc: raise OSError('public browser unavailable: '+str(exc)) from exc

@atexit.register
def _close():
    if _loop is None: return
    async def close():
        for context in list(_lane_contexts.values()):
            try: await context.close()
            except Exception: pass
        if _browser: await _browser.close()
        if _manager: await _manager.stop()
    try: asyncio.run_coroutine_threadsafe(close(),_loop).result(timeout=5)
    except Exception: pass
    _loop.call_soon_threadsafe(_loop.stop)
