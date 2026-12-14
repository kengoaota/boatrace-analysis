"""Archive permitted numerical history with source-relative labels; never infer timestamps."""
import json,re,math,itertools,time,urllib.robotparser,subprocess,datetime,os
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, TimeoutError as BrowserTimeout, Error as BrowserError
from email.utils import parsedate_to_datetime
BASE='https://kyoteibiyori.com'
AGENT='HistoricalOddsResearch/1.0'
EXPECTED={'tierce':set(itertools.permutations(range(1,7),3)),'trio':set(itertools.combinations(range(1,7),3))}
def lane(cell):
    m=re.fullmatch('course([1-6])',cell['cls'].strip())
    return int(m[1]) if m and cell['text'].strip()==m[1] else None
def parse(rows):
    first=second=None;headers=[];out={}
    for row in rows:
        if not row:continue
        if row[0]['colSpan']==2 and lane(row[0]) and any('分前' in c['text'] for c in row[1:]):
            first=lane(row[0]);second=None
            headers=[]
            for c in row[1:]:
                m=re.search(r'(30|20|15|10|5)\s*分前',c['text'])
                headers.append(int(m[1]) if m else None)
            if len({x for x in headers if x is not None})!=sum(x is not None for x in headers):raise ValueError('duplicate time labels')
            continue
        if first is None or not headers:continue
        n=0
        if len(row)>=2 and lane(row[0]) and row[0]['rowSpan']>1:
            second=lane(row[0]);n=1
        third=lane(row[n])
        if second is None or third is None or len(row[n+1:])!=len(headers):continue
        key=(first,second,third)
        if len(set(key))!=3:raise ValueError('duplicate lanes')
        for slot,c in zip(headers,row[n+1:]):
            if slot is None:continue
            try:value=float(c['text'].replace(',',''))
            except ValueError:continue
            if not math.isfinite(value) or value<1:continue
            z=out.setdefault(slot,{})
            if key in z:raise ValueError('duplicate combination')
            z[key]=value
    return out
class TemporaryFailure(Exception):pass
class Restricted(Exception):pass
class HistoryUnavailable(Exception):pass

# Require an explicit visible no-data message; an absent table alone is not evidence.
NO_HISTORY_MESSAGES={'オッズ履歴がありません','オッズ履歴がありません。','オッズ履歴データがありません','オッズ履歴データがありません。','オッズ履歴はありません','オッズ履歴はありません。'}
def explicit_no_history(lines):
    return any(x.strip() in NO_HISTORY_MESSAGES for x in lines)
def defer_key(target):
    return f"{target['date']}/{int(target['venue']):02d}-{int(target['race']):02d}"
def eligible_after(record,now):
    return not record or float(record['retry_after_epoch'])<=now

def target_priority(x,deferred):
    # A never-deferred race takes precedence over a previously failed race, even after cooldown.
    return (defer_key(x) not in deferred,)+priority(x)

def may_select(x,deferred,now,trial=False):
    record=deferred.get(defer_key(x))
    return not (trial and record) and eligible_after(record,now)
class RateLimited(Exception):
    def __init__(self,seconds):self.seconds=seconds

def retry_after(value,now=None):
    if value:
        try:return max(0.,float(value))
        except ValueError:
            try:
                t=parsedate_to_datetime(value)
                return max(0.,(t-(now or datetime.datetime.now(datetime.timezone.utc))).total_seconds())
            except (ValueError,TypeError,OverflowError):pass
    return 120.

class Pace:
    def __init__(self,floor):
        self.floor=floor;self.interval=floor;self.good=0
    def failed(self):
        self.good=0;self.interval=max(self.floor,min(60.,max(2.,self.interval*2)))
    def success(self,latency):
        if latency>8:
            self.failed()
        else:
            self.good+=1
            if self.good>=5:
                self.interval=max(self.floor,self.interval*.8);self.good=0
    def cooldown(self,attempt):
        return max(self.interval,15.*2**attempt)



def spread(source,state):
    # Keep priority within a venue. Start each round with a different venue.
    from collections import defaultdict
    turn=defaultdict(int)
    ordered=[]
    for n,x in enumerate(sorted(source,key=lambda x:target_priority(x,state),reverse=True)):
        venue=int(x['venue'])
        ordered.append((defer_key(x) in state,turn[venue],n,x))
        turn[venue]+=1
    return [x for _,_,_,x in sorted(ordered)]

def parse_exacta(rows):
    """Only a full set of 30 directed pairs with explicit relative time labels."""
    pairs=set(itertools.permutations(range(1,7),2))
    first=None
    labels=[]
    out={}
    for row in rows:
        if not row:continue
        boat=lane(row[0])
        if not boat:continue
        if any('分前' in c['text'] for c in row[1:]):
            first=boat
            labels=[]
            for c in row[1:]:
                m=re.fullmatch(r'(30|20|15|10|5)\s*分前',c['text'].strip())
                labels.append(m[1] if m else None)
            if len(set(labels)-{None})!=sum(s is not None for s in labels):return {}
            continue
        if not first or first==boat or len(row)!=len(labels)+1:continue
        key=(first,boat)
        for slot,c in zip(labels,row[1:]):
            if not slot:continue
            try:value=float(c['text'].replace(',',''))
            except ValueError:continue
            if not math.isfinite(value) or value<1:continue
            book=out.setdefault(slot,{})
            if key in book:return {}
            book[key]=value
    return {s:{f'{a}-{b}':v for (a,b),v in book.items()} for s,book in out.items() if set(book)==pairs}

def exacta_history(page,wait,check):
    # Do not navigate to other pages or treat quinella, final or tierce as exacta.
    pattern=re.compile(r'^\s*[2２二]連単(?:オッズ(?:履歴)?|履歴)?\s*$')
    tabs=page.locator('button:visible,[role=tab]:visible,a:visible,li:visible,label:visible,[onclick]:visible').filter(has_text=pattern)
    try:
        count=tabs.count()
        if count:
            # Collapse nested matches such as <li><a>2連単</a></li>.
            leaves=tabs.evaluate_all("ts=>ts.map((t,i)=>ts.some(u=>t!==u&&t.contains(u))?-1:i).filter(i=>i>=0)")
            if len(leaves)!=1:return 'multiple_exacta_controls',{}
            tab=tabs.nth(leaves[0])
            if not tab.evaluate("""el=>{const a=el.closest('a');const h=a&&a.getAttribute('href');
                return !h || h.startsWith('#') || h.startsWith('javascript:');}"""):
                return 'external_navigation_skipped',{}
            tab.click(timeout=4000)
        else:
            options=page.locator('select:visible option').filter(has_text=pattern)
            if options.count()>1:return 'multiple_exacta_options',{}
            if not options.count():
                labels=page.get_by_text(pattern).count()
                return ('exacta_label_without_control' if labels else 'no_exacta_label'),{}
            option=options.first
            value=option.get_attribute('value')
            if not value or not re.fullmatch(r'[a-zA-Z0-9_-]+',value):return 'unknown_exacta_option',{}
            option.locator('xpath=ancestor::select[1]').select_option(value=value,timeout=4000)
        wait()
        tables=page.locator('table.odds_table:visible').evaluate_all("""ts=>ts.map(t=>Array.from(t.rows,r=>Array.from(r.cells,c=>({text:c.innerText.trim(),cls:c.className}))))""")
        check()
        books=[parse_exacta(t) for t in tables if len(t)==36]
        if len(books)==1 and books[0]:return 'verified_relative',books[0]
        return ('incomplete_directed_matrix' if books else 'no_ordered_history_table'),{}
    except BrowserTimeout:
        check()
        return 'tab_timeout',{}

def collect(page,target,rp,pace,events):
    d,v,r=target['date'],target['venue'],target['race']
    url=f'{BASE}/race_shusso.php?hiduke={d.replace("-","")}&place_no={v}&race_no={r}&slider=6'
    if not rp.can_fetch(AGENT,url):raise Restricted('robots restriction')
    events.clear()
    started=time.monotonic()
    waited=0.
    def check():
        if any(x[0] in (401,403,451) for x in events):raise Restricted('explicit access denial')
        limited=[x for x in events if x[0]==429]
        if limited:raise RateLimited(max(retry_after(x[1]) for x in limited))
        if any(x[0]>=500 for x in events):raise TemporaryFailure('server error')
    def wait():
        nonlocal waited
        page.wait_for_timeout(int(pace.interval*1000));waited+=pace.interval;check()
    try:
        resp=page.goto(url,wait_until='domcontentloaded',timeout=30000)
        check()
        if resp is None:raise TemporaryFailure('no document response')
        if resp.status in (401,403,451):raise Restricted('document access denied')
        if resp.status==429:raise RateLimited(retry_after(resp.headers.get('retry-after')))
        if resp.status>=500:raise TemporaryFailure('document server error')
        if resp.status>=400:raise Restricted(f'unexpected HTTP {resp.status}; manual review')
        wait()
        for label in ('オッズ一覧','オッズ履歴'):
            check()
            loc=page.get_by_text(label,exact=True)
            if label=='オッズ履歴':
                try:loc.first.wait_for(state='visible',timeout=8000)
                except BrowserTimeout:
                    check();raise TemporaryFailure('history tab not ready')
            visible=[loc.nth(i) for i in range(loc.count()) if loc.nth(i).is_visible()]
            if visible:
                visible[0].click(timeout=10000);wait()
        try:
            page.wait_for_function(r"""() => Array.from(document.querySelectorAll('table.odds_table')).some(t=>t.getClientRects().length && t.rows.length===126 && /10\s*分前/.test(t.innerText))""",timeout=8000)
        except BrowserTimeout:
            check()
            # A loaded page without a table may be missing history or a layout change.
            # Only an explicit no-history message qualifies as unavailable.
            lines=page.locator('body').inner_text(timeout=3000).splitlines()
            meta=page.locator('table.odds_table:visible').evaluate_all("ts=>ts.map(t=>({rows:t.rows.length,has10:/10\\s*分前/.test(t.innerText)}))")
            print(json.dumps({'history_table_diagnostic':defer_key(target),'visible_tables':meta,'explicit_no_history':explicit_no_history(lines)},ensure_ascii=False),flush=True)
            if explicit_no_history(lines) and not meta:raise HistoryUnavailable('explicit no history message')
            raise TemporaryFailure('history table not ready or unavailable')
        check()
        tables=page.locator('table.odds_table:visible').evaluate_all("""ts=>ts.map(t=>Array.from(t.rows).map(r=>Array.from(r.cells).map(c=>({text:c.innerText.trim(),rowSpan:c.rowSpan,colSpan:c.colSpan,cls:c.className}))))""")
        check()
    except BrowserError as e:
        check()
        if isinstance(e,BrowserTimeout) or any(x in str(e) for x in ('ERR_CONNECTION','ERR_NETWORK','ERR_TIMED_OUT','ERR_NAME_NOT_RESOLVED','ERR_INTERNET_DISCONNECTED','ERR_EMPTY_RESPONSE')):
            raise TemporaryFailure(type(e).__name__) from e
        raise
    maps=[parse(rows) for rows in tables if len(rows)==126]
    maps=[x for x in maps if x]
    if len(maps)!=1:raise ValueError('history table ambiguous or invalid; manual review')
    obs=maps[0]
    result={'date':d,'venue':v,'race':r,'status':'parsed','market':'tierce','source':BASE,'source_url':url,'retrieved_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'requested_missing':target['missing_exact'],'slots':{str(slot):{'count':len(values),'complete':set(values)==EXPECTED['tierce'],'quality':'source_relative_label'} for slot,values in obs.items()},'odds':{str(slot):{'-'.join(map(str,k)):v for k,v in values.items()} for slot,values in obs.items()}}
    status,book=exacta_history(page,wait,check)
    result['exacta_history']={'status':status,'market':'exacta','quality':'source_relative_label_only',
        'odds':book,'retrieved_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    print(json.dumps({'exacta_history':status,'slots':list(book),'key':defer_key(target)}),flush=True)
    pace.success(max(0.,time.monotonic()-started-waited))
    return result

def priority(x):
    # Calendar day dominates: never select an older day ahead of a newer gap.
    missing10=any(y['slot']==10 and y['market']=='tierce' for y in x['missing_exact'])
    return (x['date'],missing10,int(x['venue']),int(x['race']))

def main():
    rp=urllib.robotparser.RobotFileParser(BASE+'/robots.txt');rp.read()
    floor=max(1.,float(rp.crawl_delay(AGENT) or rp.crawl_delay('*') or 0))
    rate=rp.request_rate(AGENT) or rp.request_rate('*')
    if rate:floor=max(floor,rate.seconds/rate.requests)
    if not rp.can_fetch(AGENT,BASE+'/race_shusso.php'):raise Restricted('robots unavailable or disallowed')
    pace=Pace(floor);started=time.monotonic()
    limit=min(480,max(1,int(os.environ.get('BIYORI_BATCH_LIMIT','240'))))
    budget=min(10800,max(60,int(os.environ.get('BIYORI_BUDGET_SECONDS','9000'))))
    print(json.dumps({'minimum_interval_seconds':floor,'batch_limit':limit,'time_budget_seconds':budget},ensure_ascii=False),flush=True)
    import gzip
    root=Path('biyori-odds')
    source=[json.loads(x) for x in gzip.decompress(Path('gap-input/annual_missing_slots.jsonl.gz').read_bytes()).decode().splitlines()]
    targets=[];seen=set()
    deferred_path=Path('biyori-deferred-targets.json')
    deferred_state=json.loads(deferred_path.read_text()) if deferred_path.exists() else {}
    if not isinstance(deferred_state,dict):raise ValueError('invalid deferred state')
    skipped_deferred=0
    def persist_deferred(target,reason,confirmed=False):
        k=defer_key(target);old=deferred_state.get(k,{})
        deferred_state[k]={'reason':reason,'confirmed_no_history':confirmed,'attempts':int(old.get('attempts',0))+1,'retry_after_epoch':time.time()+(7*86400 if confirmed else 86400),'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        tmp=deferred_path.with_suffix('.tmp');tmp.write_text(json.dumps(deferred_state,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,deferred_path)
        subprocess.run(['git','add','--',str(deferred_path)],check=True)
        subprocess.run(['git','commit','-m','Record deferred historical odds target'],check=True)
        subprocess.run(['git','push','origin','HEAD:refs/heads/biyori-odds-archive'],check=True)
    latest=(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).date()-datetime.timedelta(days=1)).isoformat()
    trial=os.environ.get('BIYORI_OTHER_RACE_TRIAL')=='1'
    trial_venues=set()
    candidates=[]
    for x in source:
        if not ('2026-01-01'<=x['date']<=latest):continue
        if not any(y['slot'] in (10,20) and y['market']=='tierce' for y in x['missing_exact']):continue
        dest=root/x['date']/f"{int(x['venue']):02d}-{int(x['race']):02d}.json"
        if dest.exists() or dest in seen:continue
        if not may_select(x,deferred_state,time.time(),trial):
            skipped_deferred+=1;continue
        seen.add(dest)
        candidates.append(x)
    for x in spread(candidates,deferred_state):
        dest=root/x['date']/f"{int(x['venue']):02d}-{int(x['race']):02d}.json"
        if trial and int(x['venue']) in trial_venues:continue
        trial_venues.add(int(x['venue']))
        targets.append((x,dest))
        if len(targets)>=limit:break
    print(json.dumps({'target_order':'never-deferred first; rotate venues then newest date then missing 10 minutes; trial uses distinct venues','latest_completed_date':latest,'targets_by_date':dict(__import__('collections').Counter(x['date'] for x,_ in targets)),'deferred_cooldown_skipped':skipped_deferred},ensure_ascii=False),flush=True)
    pending=[];report=[];deferred=[];unavailable=[]
    def flush():
        if not pending:return
        subprocess.run(['git','add','--',*map(str,pending)],check=True)
        subprocess.run(['git','commit','-m',f'Archive {len(pending)} Biyori races'],check=True)
        subprocess.run(['git','push','origin','HEAD:refs/heads/biyori-odds-archive'],check=True)
        pending.clear()
    if not targets:
        print('No remaining targets in range');return
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            for target,dest in targets:
                if time.monotonic()-started>=budget:
                    print('Time budget reached; saved checkpoints retained',flush=True);break
                limited_once=False
                for attempt in range(3):
                    events=[]
                    page=browser.new_page(user_agent=AGENT)
                    page.set_default_timeout(10000)
                    def on_response(resp):
                        if urlsplit(resp.url).hostname in ('kyoteibiyori.com','www.kyoteibiyori.com'):
                            if resp.status in (401,403,429,451) or (resp.status>=500 and resp.request.resource_type in ('document','xhr','fetch')):
                                events.append((resp.status,resp.headers.get('retry-after')))
                    page.on('response',on_response)
                    try:
                        result=collect(page,target,rp,pace,events)
                    except RateLimited as e:
                        pace.failed()
                        # Only one cooldown-based retry; never bypass a repeated limit.
                        delay=max(120.,e.seconds,pace.interval)
                        print(json.dumps({'rate_limit':429,'retry_after_seconds':delay,'attempt':attempt+1}),flush=True)
                        if limited_once or attempt==2 or delay>300:raise Restricted('rate limit requires manual review or longer server cooldown')
                        limited_once=True;page.close();flush();time.sleep(delay);continue
                    except HistoryUnavailable as e:
                        page.close();flush();persist_deferred(target,str(e),confirmed=True)
                        unavailable.append(defer_key(target))
                        print(json.dumps({'confirmed_no_history':defer_key(target),'retry_after_days':7}),flush=True)
                        time.sleep(pace.interval);break
                    except TemporaryFailure as e:
                        pace.failed()
                        print(json.dumps({'temporary_failure':str(e),'target':defer_key(target),'attempt':attempt+1,'interval_seconds':pace.interval}),flush=True)
                        page.close();flush()
                        # A missing table is race-specific or ambiguous; defer immediately instead of hammering it.
                        if attempt==2 or str(e) in ('history table not ready or unavailable','history tab not ready'):
                            deferred.append(str(dest));persist_deferred(target,str(e));time.sleep(pace.interval);break
                        time.sleep(pace.cooldown(attempt));continue
                    finally:
                        if not page.is_closed():page.close()
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dest.with_suffix('.tmp')
                    tmp.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
                    os.replace(tmp,dest);pending.append(dest);report.append(result)
                    if len(pending)>=6:flush()
                    print(json.dumps({'date':result['date'],'venue':result['venue'],'race':result['race'],'slots':result['slots'],'next_interval_seconds':pace.interval},ensure_ascii=False),flush=True)
                    # Preserve the interval even when browser contexts are recreated.
                    time.sleep(pace.interval)
                    break
                if len(deferred)>=3:raise TemporaryFailure('three deferred races; stop this batch')
            browser.close()
    finally:flush()
    print(json.dumps({'saved':len(report),'complete10':sum(bool(x['slots'].get('10',{}).get('complete')) for x in report),'deferred':deferred,'explicit_unavailable':unavailable,'elapsed_seconds':round(time.monotonic()-started,2),'final_interval_seconds':pace.interval},ensure_ascii=False))
    if trial and not any(x['slots'].get('10',{}).get('complete') for x in report):
        raise TemporaryFailure('reviewed alternate-race trial saved no complete 10-minute matrix')
    if deferred and not report:raise TemporaryFailure('deferred races remain; no successful race')
    if deferred and any(not x['slots'].get('10',{}).get('complete') for x in report):
        raise TemporaryFailure('deferred races remain and saved matrix incomplete')
if __name__=='__main__':
    try:main()
    except TemporaryFailure as e:
        print(str(e),flush=True);raise SystemExit(75)
    except Restricted as e:
        print(str(e),flush=True);raise SystemExit(77)
