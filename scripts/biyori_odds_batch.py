"""Archive permitted numerical history with source-relative labels; never infer timestamps."""
import json,re,math,itertools,time,urllib.robotparser,subprocess,datetime,os
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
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
def main():
    rp=urllib.robotparser.RobotFileParser(BASE+'/robots.txt');rp.read()
    interval=max(1.,float(rp.crawl_delay(AGENT) or rp.crawl_delay('*') or 0))
    rate=rp.request_rate(AGENT) or rp.request_rate('*')
    if rate:interval=max(interval,rate.seconds/rate.requests)
    print(json.dumps({'requested_interval_seconds':1,'effective_minimum_interval_seconds':interval},ensure_ascii=False),flush=True)
    started=time.monotonic()
    # Input is the prior verified archive gap list, already published as metadata.
    # Choose distinct dates and venues from known scheduled races, never repeat earlier probes.
    import gzip
    lines=Path('gap-input/annual_missing_slots.jsonl.gz')
    if lines.exists():
        source=[json.loads(x) for x in gzip.decompress(lines.read_bytes()).decode().splitlines()]
        targets=[]
        root=Path('biyori-odds')
        # Do not refetch saved or previously attempted races in this archive.
        for x in sorted(source,key=lambda x:(x['date'],x['venue'],x['race']),reverse=True):
            if not ('2026-11-01'<=x['date']<='2026-12-10'):continue
            if not any(y['slot'] in (10,20) and y['market']=='tierce' for y in x['missing_exact']):continue
            path=root/x['date']/f"{int(x['venue']):02d}-{int(x['race']):02d}.json"
            if not path.exists():targets.append(x)
            if len(targets)>=24:break
        if not targets:
            print('No remaining targets in range');return
    else:raise SystemExit('verified gap list missing; no blind requests')
    report=[]
    pending=[]
    def flush():
        if not pending:return
        subprocess.run(['git','add','--',*map(str,pending)],check=True)
        subprocess.run(['git','commit','-m',f'Archive {len(pending)} Biyori races'],check=True)
        subprocess.run(['git','push','origin','HEAD:refs/heads/biyori-odds-archive'],check=True)
        pending.clear()
    # User confirmed both automated collection and public storage permission.
    # Numerical odds only; never store HTML, participant data, or cookies.
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            page=browser.new_page(user_agent=AGENT)
            page.set_default_timeout(10000)
            denied=[]
            page.on('response',lambda r:denied.append(r.status) if urlsplit(r.url).hostname in ('kyoteibiyori.com','www.kyoteibiyori.com') and r.status in (401,403,429) else None)
            for target in targets:
                d,v,r=target['date'],target['venue'],target['race']
                url=f'{BASE}/race_shusso.php?hiduke={d.replace("-","")}&place_no={v}&race_no={r}&slider=6'
                if not rp.can_fetch(AGENT,url):raise SystemExit('robots restriction')
                response=page.goto(url,wait_until='domcontentloaded',timeout=30000)
                page.wait_for_timeout(int(interval*1000))
                if not response or response.status>=400 or denied:raise SystemExit('Source denied; stop')
                for label in ('オッズ一覧','オッズ履歴'):
                    # The history tab can appear asynchronously; do not treat an
                    # unfinished page as missing historical data after just one second.
                    if label=='オッズ履歴':
                        try:
                            page.get_by_text(label,exact=True).first.wait_for(state='visible',timeout=8000)
                        except Exception:
                            pass
                    loc=page.get_by_text(label,exact=True)
                    visible=[loc.nth(i) for i in range(loc.count()) if loc.nth(i).is_visible()]
                    if visible:
                        visible[0].click(timeout=5000)
                        page.wait_for_timeout(int(interval*1000))
                    if denied:raise SystemExit('Source denied; stop')
                try:
                    page.wait_for_function("""() => Array.from(document.querySelectorAll('table.odds_table')).some(t=>t.getClientRects().length && t.rows.length===126 && /10\\s*分前/.test(t.innerText))""",timeout=8000)
                except Exception:
                    pass
                if denied:raise SystemExit('Source denied; stop')
                tables=page.locator('table.odds_table:visible').evaluate_all("""ts=>ts.map(t=>Array.from(t.rows).map(r=>Array.from(r.cells).map(c=>({text:c.innerText.trim(),rowSpan:c.rowSpan,colSpan:c.colSpan,cls:c.className}))))""")
                result={'date':d,'venue':v,'race':r,'status':'not_available','slots':{},'requested_missing':target['missing_exact']}
                result['market']='tierce'
                result['source']=BASE
                result['source_url']=url
                result['retrieved_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
                result['odds']={}
                for rows in tables:
                    if len(rows)!=126:continue
                    try:
                        obs=parse(rows)
                        result['slots']={str(slot):{'count':len(values),'complete':set(values)==EXPECTED['tierce'],'quality':'source_relative_label'} for slot,values in obs.items()}
                        result['odds']={str(slot):{'-'.join(map(str,k)):v for k,v in values.items()} for slot,values in obs.items()}
                        result['status']='parsed' if obs else 'schema_unresolved'
                    except ValueError as e:result['status']='schema_unresolved';result['error']=str(e)
                # Three-fecta only; no fabricated 15-minute or trio quote.
                report.append(result)
                dest=root/d/f'{int(v):02d}-{int(r):02d}.json'
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
                if denied:raise SystemExit('Source denied; stop')
                os.replace(tmp,dest)
                pending.append(dest)
                if len(pending)>=6:flush()
                print(json.dumps({k:v for k,v in result.items() if k!='odds'},ensure_ascii=False),flush=True)
                # The navigation or last click already waited the full permitted interval.
            browser.close()
    finally:
        flush()
    print(json.dumps({'attempted':len(report),'parsed':sum(x['status']=='parsed' for x in report),'complete10':sum(bool(x['slots'].get('10',{}).get('complete')) for x in report),'elapsed_seconds':round(time.monotonic()-started,2),'effective_minimum_interval_seconds':interval},ensure_ascii=False))
if __name__=='__main__':main()
