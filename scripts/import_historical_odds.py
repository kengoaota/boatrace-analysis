"""One-off research import of numerical odds; no recurring schedule.

Use the same public page endpoint and parameters as the verified two-race
probe. No concurrent requests, retries after denial, login, proxies, or
invented values. Preserve source times separately from official cutoff.
"""
import datetime as dt
import gzip, hashlib, json, pathlib, subprocess, sys, time
import urllib.error, urllib.parse, urllib.robotparser
import requests
from requests.adapters import HTTPAdapter

HOST='https://kyoteiodds.com'
AGENT='HistoricalOddsResearch/1.0'
ROOT=pathlib.Path('historical-odds')
EXPECTED={'tanpuku':6,'huku':6,'wide':15,'umaren':15,'umatan':30,'trio':20,'tierce':120}
TRACKS={'桐生':1,'戸田':2,'江戸川':3,'平和島':4,'多摩川':5,'浜名湖':6,'蒲郡':7,'常滑':8,'津':9,'三国':10,'びわこ':11,'住之江':12,'尼崎':13,'鳴門':14,'丸亀':15,'児島':16,'宮島':17,'徳山':18,'下関':19,'若松':20,'芦屋':21,'福岡':22,'唐津':23,'大村':24}
LAST=0.0
MIN_INTERVAL=0.0
REQUESTS=0
BATCH_SUPPORTED=None
SAVE_BATCH=3
SESSION=requests.Session()
SESSION.headers.update({'User-Agent':AGENT,'Referer':HOST+'/'})
SESSION.mount('https://',HTTPAdapter(pool_connections=1,pool_maxsize=1,max_retries=0,pool_block=True))
def fetch_once(url,accept='application/json'):
    global LAST, REQUESTS
    REQUESTS+=1
    remaining=MIN_INTERVAL-(time.monotonic()-LAST)
    if remaining>0:time.sleep(remaining)
    try:
        with SESSION.get(url,headers={'Accept':accept},timeout=(10,45),stream=True,allow_redirects=False) as r:
            if r.status_code!=200:
                raise urllib.error.HTTPError(url,r.status_code,r.reason,r.headers,None)
            chunks=[]
            size=0
            for chunk in r.iter_content(chunk_size=65536):
                size+=len(chunk)
                if size>10_000_000:raise RuntimeError('Response too large; stop')
                chunks.append(chunk)
            return b''.join(chunks)
    finally:
        LAST=time.monotonic()

def fetch(url,accept='application/json'):
    # Retry only transient connection/read timeouts, with bounded backoff.
    # HTTP refusals, rate limits, redirects, TLS errors and invalid data
    # remain fatal; no parallel requests or circumvention.
    for attempt in range(3):
        try:
            return fetch_once(url,accept)
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ReadTimeout) as exc:
            if attempt == 2:
                raise
            pause = (30, 60)[attempt]
            print('TRANSIENT_TIMEOUT',type(exc).__name__,'retry',attempt+1,'wait',pause,flush=True)
            time.sleep(pause)

rp=urllib.robotparser.RobotFileParser()
rp.set_url(HOST+'/robots.txt')
try:
    rp.parse(fetch(HOST+'/robots.txt','text/plain').decode('utf-8',errors='replace').splitlines())
except urllib.error.HTTPError as e:
    if e.code!=404:raise
    rp.parse([])
delay=rp.crawl_delay(AGENT) or rp.crawl_delay('*') or 0
rate=rp.request_rate(AGENT) or rp.request_rate('*')
MIN_INTERVAL=max(4.0,float(delay),rate.seconds/rate.requests if rate and rate.requests>0 else 0.0)
print('Site-required interval seconds:',MIN_INTERVAL,flush=True)

def data(params):
    url=HOST+'/odds?'+urllib.parse.urlencode(params)
    if not rp.can_fetch(AGENT,url):raise RuntimeError('robots.txt prohibits requested path; stop')
    # Refusal/throttling remain fatal; isolated timeouts get bounded retry.
    return json.loads(fetch(url))

def clean(v):
    # Store odds only, not other site contents or participant information.
    if not isinstance(v,dict):return {}
    return {str(k):x for k,x in v.items() if isinstance(x,(int,float,str,list)) and not isinstance(x,bool)}

def parse_race(r,day,track):
    ri=r.get('race_info',{})
    if str(ri.get('race_date'))!=day or ri.get('track')!=track:return None
    try:no=int(ri.get('race'))
    except (ValueError,TypeError):return None
    if not 1<=no<=12:return None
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

def request_races(day,track,page=1,no=None):
    params=dict(race_kind='br',race_date=day,race_track=track,page=page,display_times=24,date_limit=4)
    if no is not None:params['race_no']=no
    d=data(params)
    races={}
    for item in d.get('br_info',{}).get('race_info') or []:
        r=parse_race(item,day,track)
        if r and any(x['observations'] for x in r['series'].values()):
            races[r['race']]=r
    return races

def get_venue(day,track):
    global BATCH_SUPPORTED
    result={}
    before=REQUESTS
    if BATCH_SUPPORTED is not False:
        result.update(request_races(day,track))
        BATCH_SUPPORTED=len(result)>1
        if BATCH_SUPPORTED:
            for page in range(2,13):
                if len(result)==12:break
                new=request_races(day,track,page)
                if not (set(new)-set(result)):break
                result.update(new)
        print('BATCH',day,track,'supported',BATCH_SUPPORTED,'races',len(result),flush=True)
    for no in range(1,13):
        if no not in result:
            r=request_races(day,track,no=no)
            if no in r:result[no]=r[no]
    print('VENUE',day,track,len(result),'/12','requests',REQUESTS-before,flush=True)
    return [result[k] for k in sorted(result)]

def checkpoint_commit(paths,message):
    subprocess.run(['git','add','--']+[str(x) for x in paths],check=True)
    subprocess.run(['git','commit','-m',message],check=True)
    subprocess.run(['git','push','origin','HEAD:backfill-2026-odds'],check=True)


def official_tracks(day):
    # Only for the five known empty venue-index days. Verify pinned official
    # B archive hash and manifest date before querying the existing odds API.
    prefix='origin/boatrace-data:raw/'+day+'/'
    meta=json.loads(subprocess.check_output(['git','show',prefix+'manifest.json']))
    b=meta['files']['B']
    if meta['date']!=day or b['filename']!='B'+day[2:].replace('-','')+'.lzh':
        raise RuntimeError('Official B manifest date mismatch')
    raw=subprocess.check_output(['git','show',prefix+b['filename']])
    if hashlib.sha256(raw).hexdigest()!=b['sha256']:
        raise RuntimeError('Official B hash mismatch')
    inv={v:k for k,v in TRACKS.items()}
    ids=b['venues']
    if not ids or len(set(ids))!=len(ids) or any(v not in inv for v in ids):
        raise RuntimeError('Invalid official venue list')
    return [inv[v] for v in ids]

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
    fallback=False
    if tracks==[] and '2026-04-24'<=day<='2026-04-28':
        if any(obj.get(k) for obj in (index,bi) for k in ('error','errors','denied','rate_limited')):
            raise RuntimeError('Source restriction; stop')
        tracks=official_tracks(day)
        fallback=True
        print('OFFICIAL_VENUE_INDEX',day,tracks,flush=True)
    # Only a date-matched, successful JSON response with an invalid venue
    # index may be deferred. Transport, access, date and checkpoint errors
    # remain fatal; never invent venue names or mark deferred days complete.
    deferred=ROOT/'deferred'/(day+'.json')
    if not isinstance(tracks,list) or not tracks or any(not isinstance(t,str) or t not in TRACKS for t in tracks):
        if any(obj.get(k) for obj in (index,bi) for k in ('error','errors','denied','rate_limited')):
            raise RuntimeError('Source reports an error or access restriction; stop')
        reason=('not_a_list' if not isinstance(tracks,list) else
                'empty_list' if not tracks else 'unknown_venue')
        detail={'date':day,'status':'deferred','reason':reason,
                'track_info_type':type(tracks).__name__,
                'track_info': [repr(t)[:100] for t in tracks[:30]] if isinstance(tracks,list) else None}
        payload=json.dumps(detail,ensure_ascii=False,indent=2)+'\n'
        print('DEFERRED',json.dumps(detail,ensure_ascii=False),flush=True)
        deferred.parent.mkdir(parents=True,exist_ok=True)
        if not deferred.exists() or deferred.read_text(encoding='utf-8')!=payload:
            deferred.write_text(payload,encoding='utf-8')
            checkpoint_commit([deferred],'Record deferred venue index '+day)
        return
    races=[];missing=[]
    partial=ROOT/'partial'/day
    partial.mkdir(parents=True,exist_ok=True)
    checkpoints=[]
    pending=[]
    try:
        for track in tracks:
            v=TRACKS[track]
            cp=partial/(f'{v:02}.json.gz')
            if cp.exists():
                payload=json.loads(gzip.decompress(cp.read_bytes()))
                if payload['date']!=day or payload['venue']!=v:raise RuntimeError('Invalid venue checkpoint')
                subset=payload['races']
            else:
                subset=get_venue(day,track)
            if any(r['date']!=day or r['venue']!=v for r in subset):raise RuntimeError('Race identity mismatch')
            found={r['race'] for r in subset}
            if len(found)!=len(subset) or not found<=set(range(1,13)):raise RuntimeError('Invalid race identity')
            if not cp.exists() and (not fallback or len(found)==12):
                tmp=cp.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(json.dumps({'date':day,'venue':v,'races':subset},ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
                tmp.replace(cp)
                pending.append(cp)
            if cp.exists():checkpoints.append(cp)
            races.extend(subset)
            missing.extend([v,no] for no in range(1,13) if no not in found)
            print('CHECKPOINT',day,track,len(subset),'/12',flush=True)
            if len(pending)>=SAVE_BATCH:
                checkpoint_commit(pending,f'Checkpoint historical odds {day} ({len(pending)} venues)')
                pending.clear()
    except (requests.RequestException,urllib.error.URLError,RuntimeError,ValueError):
        if pending:
            checkpoint_commit(pending,f'Preserve completed venues before stop {day}')
        raise
    if pending:
        checkpoint_commit(pending,f'Checkpoint historical odds {day} ({len(pending)} venues)')
        pending.clear()

    if fallback and missing:
        detail={'date':day,'status':'deferred','reason':'official_index_recovery_incomplete',
                'requested_races':len(tracks)*12,'saved_races':len(races),'missing_races':missing,
                'venue_source':'verified_official_B_manifest'}
        deferred.parent.mkdir(parents=True,exist_ok=True)
        payload=json.dumps(detail,ensure_ascii=False,indent=2)+'\n'
        if not deferred.exists() or deferred.read_text(encoding='utf-8')!=payload:
            deferred.write_text(payload,encoding='utf-8')
            checkpoint_commit([deferred],'Record incomplete official index recovery '+day)
        print('INCOMPLETE',day,len(races),'/',len(tracks)*12,flush=True)
        return
    meta={'venue_index_source':'verified_official_B_manifest' if fallback else 'external_index','source':HOST,'date':day,'venues':tracks,'requested_races':len(tracks)*12,'saved_races':len(races),'missing_races':missing,
          'retrieved_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
          'limitations':'max 24 reported time points; 3-trifecta may be top 50 only; final is not pre-race; source race_time not verified cutoff; no imputation'}
    raw=json.dumps({'metadata':meta,'races':races},ensure_ascii=False,separators=(',',':')).encode()
    compressed=gzip.compress(raw,mtime=0)
    gz.write_bytes(compressed)
    meta['sha256']=hashlib.sha256(compressed).hexdigest()
    meta['coverage']={k:{'observations':sum(len(r['series'][k]['observations']) for r in races),
                          'complete_observations':sum(o['count']==EXPECTED[k] for r in races for o in r['series'][k]['observations'])} for k in EXPECTED}
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    for cp in checkpoints:cp.unlink()
    if deferred.exists():
        deferred.unlink()
        checkpoints.append(deferred)
    checkpoint_commit([gz,manifest]+checkpoints,'Archive one-time historical odds '+day)
    print(day,meta['saved_races'],'/',meta['requested_races'],flush=True)

start,end=map(dt.date.fromisoformat,sys.argv[1:])
if not dt.date(2026,1,1)<=start<=end<=min(dt.date(2026,12,31),dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date()-dt.timedelta(days=1)):raise ValueError('Outside approved one-time date range')
while start<=end:
    run_day(start.isoformat())
    start+=dt.timedelta(days=1)
