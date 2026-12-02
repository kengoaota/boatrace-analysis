"""One-off research import of numerical odds; no recurring schedule.

Use the same public page endpoint and parameters as the verified two-race
probe. No concurrent requests, retries after denial, login, proxies, or
invented values. Preserve source times separately from official cutoff.
"""
import datetime as dt
import gzip, hashlib, json, pathlib, subprocess, sys, time
import urllib.error, urllib.parse, urllib.request, urllib.robotparser

HOST='https://kyoteiodds.com'
AGENT='HistoricalOddsResearch/1.0'
ROOT=pathlib.Path('historical-odds')
EXPECTED={'tanpuku':6,'huku':6,'wide':15,'umaren':15,'umatan':30,'trio':20,'tierce':120}
TRACKS={'桐生':1,'戸田':2,'江戸川':3,'平和島':4,'多摩川':5,'浜名湖':6,'蒲郡':7,'常滑':8,'津':9,'三国':10,'びわこ':11,'住之江':12,'尼崎':13,'鳴門':14,'丸亀':15,'児島':16,'宮島':17,'徳山':18,'下関':19,'若松':20,'芦屋':21,'福岡':22,'唐津':23,'大村':24}
LAST=0.0
def fetch(url,accept='application/json'):
    global LAST
    time.sleep(max(0,4-(time.monotonic()-LAST)))
    req=urllib.request.Request(url,headers={'User-Agent':AGENT,'Accept':accept,'Referer':HOST+'/'})
    try:
        with urllib.request.urlopen(req,timeout=30) as r:
            raw=r.read(10_000_001)
            if len(raw)>10_000_000:raise RuntimeError('Response too large; stop')
            return raw
    finally:
        LAST=time.monotonic()

rp=urllib.robotparser.RobotFileParser()
rp.set_url(HOST+'/robots.txt')
try:
    rp.parse(fetch(HOST+'/robots.txt','text/plain').decode('utf-8',errors='replace').splitlines())
except urllib.error.HTTPError as e:
    if e.code!=404:raise
    rp.parse([])
delay=rp.crawl_delay(AGENT) or rp.crawl_delay('*') or 0

def data(params):
    url=HOST+'/odds?'+urllib.parse.urlencode(params)
    if not rp.can_fetch(AGENT,url):raise RuntimeError('robots.txt prohibits requested path; stop')
    if delay>4:time.sleep(delay-4)
    # Any refusal, throttling, or network error stops the import.
    return json.loads(fetch(url))

def clean(v):
    # Store odds only, not other site contents or participant information.
    if not isinstance(v,dict):return {}
    return {str(k):x for k,x in v.items() if isinstance(x,(int,float,str,list)) and not isinstance(x,bool)}

def get_race(day,track,no):
    p=dict(race_kind='br',race_date=day,race_track=track,race_no=no,page=1,display_times=24,date_limit=4)
    d=data(p)
    for r in d.get('br_info',{}).get('race_info') or []:
        ri=r.get('race_info',{})
        if str(ri.get('race_date'))!=day or ri.get('track')!=track or str(ri.get('race'))!=str(no):continue
        oi=r.get('odds_info',{})
        series={}
        for k,n in EXPECTED.items():
            ts=(oi.get('time_odds_times') or {}).get(k,[])
            os=(oi.get('time_pops') or {}).get(k,[])
            if not isinstance(ts,list) or not isinstance(os,list) or len(ts)!=len(os):
                series[k]={'status':'missing_or_misaligned','expected':n,'observations':[]}
                continue
            observations=[]
            for label,v in zip(ts,os):
                values=clean(v)
                observations.append({'time':label,'final':label=='最終','odds':values,'count':len(values)})
            series[k]={'expected':n,'observations':observations,'status':'present' if observations else 'missing'}
        return {'date':day,'venue':TRACKS[track],'race':no,'source_race_time':ri.get('race_time'),'series':series}
    return None

def run_day(day):
    ROOT.mkdir(exist_ok=True)
    manifest=ROOT/(day+'.manifest.json')
    gz=ROOT/(day+'.json.gz')
    if manifest.exists() and gz.exists():
        m=json.loads(manifest.read_text())
        if m['sha256']!=hashlib.sha256(gz.read_bytes()).hexdigest():raise RuntimeError('Saved checkpoint hash mismatch')
        print(day,'already saved',flush=True)
        return
    if manifest.exists() or gz.exists():raise RuntimeError('Incomplete checkpoint')
    index=data(dict(race_kind='br',race_date=day,page=1,display_times=24,date_limit=4))
    bi=index.get('br_info',{})
    if bi.get('race_date')!=day:raise RuntimeError('Date mismatch')
    tracks=bi.get('track_info')
    if not isinstance(tracks,list) or any(t not in TRACKS for t in tracks):raise RuntimeError('Unexpected venue list')
    races=[];missing=[]
    for track in tracks:
        for no in range(1,13):
            r=get_race(day,track,no)
            if r is None:missing.append([TRACKS[track],no])
            else:races.append(r)
    meta={'source':HOST,'date':day,'venues':tracks,'requested_races':len(tracks)*12,'saved_races':len(races),'missing_races':missing,
          'retrieved_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
          'limitations':'max 24 reported time points; 3-trifecta may be top 50 only; final is not pre-race; source race_time not verified cutoff; no imputation'}
    raw=json.dumps({'metadata':meta,'races':races},ensure_ascii=False,separators=(',',':')).encode()
    compressed=gzip.compress(raw,mtime=0)
    gz.write_bytes(compressed)
    meta['sha256']=hashlib.sha256(compressed).hexdigest()
    meta['coverage']={k:{'observations':sum(len(r['series'][k]['observations']) for r in races),
                          'complete_observations':sum(o['count']==EXPECTED[k] for r in races for o in r['series'][k]['observations'])} for k in EXPECTED}
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    subprocess.run(['git','add',str(gz),str(manifest)],check=True)
    subprocess.run(['git','commit','-m','Archive one-time historical odds '+day],check=True)
    subprocess.run(['git','push','origin','HEAD:odds-history-import'],check=True)
    print(day,meta['saved_races'],'/',meta['requested_races'],flush=True)

start,end=map(dt.date.fromisoformat,sys.argv[1:])
if not dt.date(2026,9,1)<=start<=end<=dt.date(2026,12,2):raise ValueError('Outside approved one-time date range')
while start<=end:
    run_day(start.isoformat())
    start+=dt.timedelta(days=1)
