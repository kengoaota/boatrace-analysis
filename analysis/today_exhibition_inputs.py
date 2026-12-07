"""Construct today's read-only retrospective inputs from saved official live snapshot."""
import json,re,unicodedata,sys,urllib.request,urllib.error,time
from pathlib import Path
from datetime import date,datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from historical_exhibition_import import fetch,normalize
DAY='2026-12-07'
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def entry(raw,cut):
    try:
        if raw.get('source_kind')=='official_B_program':
            if raw.get('status')!='saved':return {}
            b={int(i):tuple(x) for i,x in raw['archive_boats'].items()}
        else:
            if raw.get('status')!='saved' or not datetime.fromisoformat(raw['fetched_at'])<cut:return {}
            b={}
            for row in raw.get('tables',[[]])[0]:
                if len(row)<8 or not re.fullmatch('[1-6]',unicodedata.normalize('NFKC',row[0])):continue
                m=re.match(r'\s*(\d{4})\s*/\s*([AB][12])\b',row[2])
                if not m:continue
                b[int(row[0])]=(int(m[1]),m[2],float(row[4].split()[0]),float(row[5].split()[0]),float(row[6].split()[1]),float(row[7].split()[1]))
        if set(b)!=set(range(1,7)) or len({z[0] for z in b.values()})!=6:return {}
        if not all(len(z)==6 and z[1] in ('A1','A2','B1','B2') and all(isfinite(float(q)) for q in z[2:]) for z in b.values()):return {}
        return b
    except (KeyError,TypeError,ValueError,IndexError):return {}
def payout(raw):
    if raw.get('status')!='confirmed':return None
    p=set()
    for table in raw.get('tables',[]):
        active=False
        for row in table:
            if len(row)<3:continue
            if row[0]:active=unicodedata.normalize('NFKC',row[0])=='3連単'
            if not active:continue
            a=re.findall('[1-6]',unicodedata.normalize('NFKC',row[1]))
            b=re.sub('[^0-9]','',unicodedata.normalize('NFKC',row[2]))
            if len(a)==3 and len(set(a))==3 and b and int(b)>0:p.add(('-'.join(a),int(b)))
    return next(iter(p)) if len(p)==1 else None
def valid_times(boats):
    try:
        t={int(b['boat']):float(b['exhibition_time']) for b in boats}
        return t if len(boats)==6 and set(t)==set(range(1,7)) and all(isfinite(v) and 5<v<9 for v in t.values()) else {}
    except (TypeError,KeyError,ValueError):return {}
def collect(root,code):
    sys.path.insert(0,str(code))
    from race_pages import parse_preview
    schedule=read(root/'schedule.json').get('races',{})
    stats=Counter(); races={};sources={}; missing=[]
    for key,r in sorted(schedule.items()):
        raw=read(root/'results'/f'{key}.json')
        if raw.get('status')!='confirmed':continue
        stats['confirmed']+=1
        p=payout(raw)
        if not p:stats['non_single_payout']+=1;continue
        try:cut=datetime.fromisoformat(f"{DAY}T{r['deadline_jst']}:00+09:00")
        except (ValueError,KeyError,TypeError):stats['missing_cutoff']+=1;continue
        records=[read(f) for f in sorted((root/'timed'/key).glob('*.json'),reverse=True)]
        records=[z for z in records if z.get('deadline')==cut.isoformat()]
        choices=[read(root/f/f'{key}.json') for f in ('morning_entries','recovery_entries')]+[z.get('pages',{}).get('racelist',{}) for z in records]
        b=next((b for a in choices if (b:=entry(a,cut))),{})
        if not b:stats['missing_entry']+=1;continue
        v,n=map(int,key.split('-')); k=(DAY,v,n)
        races[k]=(b,p,{})
        candidates=[]
        for z in records:
            a=z.get('pages',{}).get('beforeinfo',{})
            try:
                if a.get('status')!='saved' or not datetime.fromisoformat(a['fetched_at'])<cut:continue
                t=valid_times(a['preview']['boats'])
                if t:candidates.append((a['fetched_at'],t))
            except (KeyError,ValueError,TypeError):continue
        if candidates:
            races[k]=(b,p,max(candidates)[1]);sources[k]='saved_predeadline'
        else:missing.append(k)
    # A public day file may not yet be released on the race date.
    if missing:
        day,doc,u,sha,err=fetch(date.fromisoformat(DAY))
        stats['public_day_available']=int(doc is not None)
        if doc:
            for k in missing[:]:
                _,v,n=k;b,p,_=races[k]
                try:
                    race=doc['programs']['stadiums'][str(v)]['races'][str(n)]
                    a=normalize(DAY,v,n,race)
                    if any(b[l][0]!=reg for l,reg,*_ in a):continue
                    races[k]=(b,p,{l:t for l,reg,t,c,s in a});sources[k]='retrospective_public_preview';missing.remove(k)
                except (ValueError,KeyError,TypeError):pass
    # Read only the official exhibition page, never the result page, for remaining settled races.
    def official(k):
        _,v,n=k; u=f'https://www.boatrace.jp/owpc/pc/race/beforeinfo?hd=20261207&jcd={v:02}&rno={n}'
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'boatrace-exhibition-research/1.0'}),timeout=15) as r:raw=r.read(2*1024*1024)
            t=valid_times(parse_preview(raw)['boats'])
            time.sleep(.4)
            return k,t,None
        except urllib.error.HTTPError as e:return k,{},'http_'+str(e.code)
        except (OSError,ValueError,TypeError) as e:return k,{},type(e).__name__
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i in range(0,len(missing),2):
            batch=list(ex.map(official,missing[i:i+2]))
            for k,t,err in batch:
                if t:
                    b,p,_=races[k];races[k]=(b,p,t);sources[k]='retrospective_official_preview'
                else:stats['preview_'+str(err)]+=1
            if any(err in ('http_401','http_403','http_429') for _,_,err in batch):break
    stats['complete_entry_and_result']=len(races)
    stats.update(Counter(sources.values()))
    stats['missing_preview']=len(races)-len(sources)
    return races,sources,dict(stats)
