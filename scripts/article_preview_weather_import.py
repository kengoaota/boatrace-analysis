"""Historical exhibition evidence: day-level collection, identity validation, isolated research."""
import json,sqlite3,sys,time,hashlib,urllib.request,urllib.error
from datetime import date,datetime,timedelta,timezone
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import isfinite

BASE='https://boatraceopenapi.github.io/api/v1'
START=date(2026,1,1)
END=date(2026,12,6)
def fetch(day):
    u=f'{BASE}/{day.year}/{day:%Y%m%d}.json'
    for attempt in range(3):
        try:
            req=urllib.request.Request(u,headers={'User-Agent':'boatrace-research-coverage-audit/1.0','Accept':'application/json'})
            with urllib.request.urlopen(req,timeout=25) as response:
                raw=response.read(25*1024*1024+1)
            if len(raw)>25*1024*1024:raise ValueError('oversize')
            doc=json.loads(raw)
            if not isinstance(doc.get('programs',{}).get('stadiums'),dict):raise ValueError('schema')
            time.sleep(.3)
            return day,doc,u,hashlib.sha256(raw).hexdigest(),None
        except urllib.error.HTTPError as e:
            if e.code==404:return day,None,u,None,'http_404'
            if e.code in (401,403,429):return day,None,u,None,'http_'+str(e.code)
            reason='http_'+str(e.code)
        except (OSError,ValueError,TypeError) as e:reason=type(e).__name__
        time.sleep(1+attempt)
    return day,None,u,None,reason

def normalize(day,v,r,race):
    # Only the preview section supplies exhibition features. Result is never read.
    if (race.get('date'),int(race.get('stadium_number',0)),int(race.get('race_number',0)))!=(day,v,r):
        raise ValueError('race_identity')
    p=race.get('preview')
    if not isinstance(p,dict):raise ValueError('missing_preview')
    if (p.get('date'),int(p.get('stadium_number',0)),int(p.get('race_number',0)))!=(day,v,r):
        raise ValueError('preview_identity')
    b=p.get('racers');e=race.get('racers')
    if not isinstance(b,dict) or not isinstance(e,dict) or set(b)!=set('123456') or set(e)!=set('123456'):
        raise ValueError('six_boats')
    out=[]
    for k in '123456':
        x=b[k];y=e[k]
        if int(x['entry_number'])!=int(k) or int(y['entry_number'])!=int(k):raise ValueError('lane')
        reg=int(y['number']);t=float(x['exhibition_time']);c=int(x['course_number'])
        if not (1000<=reg<=9999 and isfinite(t) and 5<t<9 and 1<=c<=6):raise ValueError('value')
        s=x.get('start_timing')
        if s is not None:
            s=float(s)
            if not isfinite(s) or not -.5<=s<=1:raise ValueError('start_range')
        out.append((int(k),reg,t,c,s))
    if sorted(a[3] for a in out)!=list(range(1,7)):raise ValueError('course_permutation')
    return out

def main():
    src=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
    dst=sqlite3.connect(sys.argv[2])
    dst.executescript("""CREATE TABLE IF NOT EXISTS exhibition(
      day TEXT,venue INTEGER,race INTEGER,lane INTEGER,registration INTEGER,exhibition_time REAL,
      exhibition_course INTEGER,exhibition_st REAL,source_url TEXT,source_sha256 TEXT,
      retrieved_at TEXT,PRIMARY KEY(day,venue,race,lane));
      CREATE TABLE IF NOT EXISTS preview_weather(day TEXT,venue INTEGER,race INTEGER,wind REAL,direction INTEGER,wave REAL,weather INTEGER,air REAL,water REAL,PRIMARY KEY(day,venue,race));
      CREATE TABLE IF NOT EXISTS source_days(day TEXT PRIMARY KEY,url TEXT,sha256 TEXT,status TEXT);
    """)
    # Resolve registration identities using independently saved official entries.
    entries=defaultdict(dict); conflicts=set()
    for d,v,r,l,reg in src.execute('SELECT DISTINCT day,venue,race,lane,registration FROM entries'):
        k=(d,int(v),int(r)); l=int(l);reg=int(reg)
        if l in entries[k] and entries[k][l]!=reg:conflicts.add(k)
        entries[k][l]=reg
    valid={k:x for k,x in entries.items() if k not in conflicts and set(x)==set(range(1,7)) and START.isoformat()<=k[0]<=END.isoformat()}
    paired=set((d,int(v),int(r)) for d,v,r in src.execute("SELECT day,venue,race FROM payouts WHERE market IN ('３連単','3連単') GROUP BY day,venue,race HAVING COUNT(DISTINCT combination)=1"))
    reject=Counter(); status=Counter(); months=defaultdict(Counter); venues=defaultdict(Counter); day_status={}
    for k in valid:months[k[0][:7]]['eligible_entries']+=1;venues[k[1]]['eligible_entries']+=1
    days=[START+timedelta(days=i) for i in range((END-START).days+1)]
    checked=set();matched=set();complete_st=set(); usable=set()
    # Bounded two-worker downloads; stop on access denial or rate limit.
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i in range(0,len(days),2):
            batch=list(ex.map(fetch,days[i:i+2]))
            denied=False
            for day,doc,u,sha,err in batch:
                d=day.isoformat();status[err or 'ok']+=1
                day_status[d]={'status':err or 'ok','sha256':sha,'source':u}
                dst.execute('INSERT OR REPLACE INTO source_days VALUES(?,?,?,?)',(d,u,sha,err or 'ok'))
                if err:
                    if err in ('http_401','http_403','http_429'):denied=True
                    continue
                count=0
                for vs,stadium in doc['programs']['stadiums'].items():
                    for rs,race in stadium.get('races',{}).items():
                        try:
                            v,r=int(vs),int(rs)
                            if not (1<=v<=24 and 1<=r<=12):raise ValueError('key_range')
                            k=(d,v,r)
                            if k in checked:raise ValueError('duplicate_key')
                            checked.add(k)
                            if k not in valid:raise ValueError('no_official_entry')
                            b=normalize(d,v,r,race)
                            if any(valid[k][l]!=reg for l,reg,*_ in b):raise ValueError('registration_mismatch')
                        except (ValueError,TypeError,KeyError,AttributeError) as e:
                            reject[str(e) if isinstance(e,ValueError) else type(e).__name__]+=1;continue
                        at=datetime.now(timezone.utc).isoformat()
                        dst.executemany('INSERT OR IGNORE INTO exhibition VALUES(?,?,?,?,?,?,?,?,?,?,?)',[(d,v,r,l,reg,t,c,s,u,sha,at) for l,reg,t,c,s in b])
                        p=race['preview']
                        def numeric(key,lo,hi,integer=False):
                            try:
                                x=float(p[key])
                                if not isfinite(x) or not lo<=x<=hi or (integer and x!=int(x)):return None
                                return int(x) if integer else x
                            except (KeyError,ValueError,TypeError):return None
                        dst.execute('INSERT OR IGNORE INTO preview_weather VALUES(?,?,?,?,?,?,?,?,?)',(d,v,r,numeric('wind_speed',0,25),numeric('wind_direction_number',0,32,True),numeric('wave_height',0,100),numeric('weather_number',0,20,True),numeric('air_temperature',-20,50),numeric('water_temperature',-5,40)))
                        matched.add(k); count+=1
                        months[d[:7]]['matched_preview']+=1;venues[v]['matched_preview']+=1
                        if all(a[4] is not None for a in b):
                            complete_st.add(k);months[d[:7]]['all_six_st_present']+=1;venues[v]['all_six_st_present']+=1
                        if k in paired:
                            usable.add(k);months[d[:7]]['matched_result']+=1;venues[v]['matched_result']+=1
                day_status[d]['matched']=count
                dst.commit()
            if denied:break
    integrity=dst.execute('PRAGMA integrity_check').fetchone()[0]
    count=dst.execute('SELECT COUNT(*) FROM exhibition').fetchone()[0]
    if integrity!='ok' or count!=6*len(matched):raise RuntimeError('integrity or duplicate mismatch')
    report=dict(research_only=True,source=BASE,start=START.isoformat(),end=END.isoformat(),days_target=len(days),days_attempted=len(day_status),
       day_status_counts=dict(status),official_entry_races=len(valid),api_races_seen=len(checked),
       matched_preview_races=len(matched),matched_result_races=len(usable),all_six_st_present=len(complete_st),
       all_six_st_and_result=len(complete_st&usable),exhibition_rows=count,integrity_check=integrity,
       missing_preview_races=len(set(valid)-matched),monthly={k:dict(v) for k,v in sorted(months.items())},
       venues={str(k):dict(v) for k,v in sorted(venues.items())},rejected=dict(reject),days=day_status,
       limitations=['Unofficial historical source; retrieval time is not live prediction availability','Only preview fields used, result and final ST never used as features','Missing ST remains NULL; negative flying ST preserved','No raw external data uploaded or committed; normalized sidecar exists only during this job','No model training or production change'])
    with open(sys.argv[3],'w') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ('days','venues')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
