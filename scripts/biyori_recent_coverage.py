"""Read visible odds-history tables and validate full three-boat combinations.
Never export third-party numerical odds to the public repository.
This bounded pilot only writes coverage and structural validation results.
"""
import json,re,math,itertools,time,urllib.robotparser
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
            if not math.isfinite(value) or value<=0:continue
            z=out.setdefault(slot,{})
            if key in z:raise ValueError('duplicate combination')
            z[key]=value
    return out
def main():
    rp=urllib.robotparser.RobotFileParser(BASE+'/robots.txt');rp.read()
    interval=max(10.,float(rp.crawl_delay(AGENT) or rp.crawl_delay('*') or 0))
    rate=rp.request_rate(AGENT) or rp.request_rate('*')
    if rate:interval=max(interval,rate.seconds/rate.requests)
    # Input is the prior verified archive gap list, already published as metadata.
    # Choose distinct dates and venues from known scheduled races, never repeat earlier probes.
    import gzip
    lines=Path('gap-input/annual_missing_slots.jsonl.gz')
    if lines.exists():
        source=[json.loads(x) for x in gzip.decompress(lines.read_bytes()).decode().splitlines()]
        targets=[]
        # Bounded coverage collection of recent, distinct scheduled races only.
        # Prefer races with both 10- and 20-minute trifecta gaps.
        for day in ('2026-11-01','2026-11-10','2026-11-20','2026-11-30','2026-12-03','2026-12-05'):
            choices=[x for x in source if x['date']==day and any(y['slot']==10 and y['market']=='tierce' for y in x['missing_exact'])]
            choices.sort(key=lambda x:(-int(any(y['slot']==20 and y['market']=='tierce' for y in x['missing_exact'])),x['venue'],x['race']))
            if choices:
                targets.append(choices[0])
                others=[x for x in choices if x['venue']!=choices[0]['venue']]
                if others:targets.append(others[len(others)//2])
        if not targets:raise SystemExit('no matching gaps')
    else:raise SystemExit('verified gap list missing; no blind requests')
    report=[]
    # Permission for collection reported by the user; public redistribution not established.
    # Save only coverage metadata, never numerical odds or HTML.
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page(user_agent=AGENT)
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
                loc=page.get_by_text(label,exact=True)
                visible=[loc.nth(i) for i in range(loc.count()) if loc.nth(i).is_visible()]
                if visible:
                    visible[0].click(timeout=5000)
                    page.wait_for_timeout(int(interval*1000))
                if denied:raise SystemExit('Source denied; stop')
            tables=page.locator('table.odds_table:visible').evaluate_all("""ts=>ts.map(t=>Array.from(t.rows).map(r=>Array.from(r.cells).map(c=>({text:c.innerText.trim(),rowSpan:c.rowSpan,colSpan:c.colSpan,cls:c.className}))))""")
            result={'date':d,'venue':v,'race':r,'status':'not_available','slots':{},'requested_missing':target['missing_exact']}
            for rows in tables:
                if len(rows)!=126:continue
                try:
                    obs=parse(rows)
                    result['slots']={str(slot):{'count':len(values),'complete':set(values)==EXPECTED['tierce'],'quality':'source_relative_label'} for slot,values in obs.items()}
                    result['status']='parsed' if obs else 'schema_unresolved'
                except ValueError as e:result['status']='schema_unresolved';result['error']=str(e)
            # Three-fecta only; no fabricated 15-minute or trio quote.
            report.append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            page.wait_for_timeout(int(interval*1000))
        browser.close()
    Path('biyori_recent_coverage.json').write_text(json.dumps({'source':BASE,'observations':report,'policy':'metadata only; raw values not redistributed; source-relative minute labels not exact timestamps; trio history not established'},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
