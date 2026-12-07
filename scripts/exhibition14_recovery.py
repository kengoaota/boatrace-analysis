"""Recover historical exhibition TIME only. Never consume result or actual ST."""
import re,unicodedata,time,urllib.request,urllib.error
from collections import Counter
from math import isfinite
from concurrent.futures import ThreadPoolExecutor
from race_pages import soup,clean,grid
def time_only(day,v,r,race,ids):
    if (race.get('date'),int(race.get('stadium_number',0)),int(race.get('race_number',0)))!=(day,v,r):raise ValueError('race_identity')
    p=race.get('preview') or {}
    if (p.get('date'),int(p.get('stadium_number',0)),int(p.get('race_number',0)))!=(day,v,r):raise ValueError('preview_identity')
    b=p.get('racers');e=race.get('racers')
    if not isinstance(b,dict) or not isinstance(e,dict) or set(b)!=set('123456') or set(e)!=set('123456'):raise ValueError('six_boats')
    out=[]
    for k in '123456':
        x=b[k];y=e[k];l=int(k);reg=int(y['number']);t=float(x['exhibition_time'])
        if int(x['entry_number'])!=l or int(y['entry_number'])!=l or ids[l]!=reg:raise ValueError('registration_mismatch')
        if not isfinite(t) or not 5<t<9:raise ValueError('time_range')
        out.append((l,reg,t))
    return out
def index_day(doc):
    out={}
    if not doc:return out
    for vs,stadium in doc['programs']['stadiums'].items():
        for rs,race in stadium.get('races',{}).items():
            try:k=(int(vs),int(rs))
            except (ValueError,TypeError):continue
            if k in out:raise ValueError('duplicate race key in source')
            out[k]=race
    return out
def official_times(raw,ids):
    # A registration number must be explicit in the racer cell or its profile URL.
    # Do not infer it from the frame number, name similarity, or actual race result.
    doc=soup(raw);out={}
    for tr in doc.select('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        if len(cells)<6:continue
        l=unicodedata.normalize('NFKC',clean(cells[0]));t=unicodedata.normalize('NFKC',clean(cells[4]))
        if not re.fullmatch('[1-6]',l) or not re.fullmatch(r'[5-8]\.\d{2}',t):continue
        l=int(l);t=float(t)
        racer=cells[2]
        regs=set(int(n) for n in re.findall(r'(?<!\d)([1-9]\d{3})(?!\d)',unicodedata.normalize('NFKC',clean(racer))))
        for a in racer.select('a[href]'):
            regs.update(int(n) for n in re.findall(r'(?:[?&](?:toban|racer_number|regno)=)(\d{4})(?:&|$)',a['href'],re.I))
        if regs!={ids[l]}:raise ValueError('official_registration_unverified')
        if not 5<t<9 or l in out:raise ValueError('official_time_invalid')
        out[l]=(l,ids[l],t)
    if set(out)!=set(range(1,7)):raise ValueError('official_preview_incomplete')
    return [out[l] for l in range(1,7)]
def fetch_official(day,k,ids):
    v,r=k;url=f'https://www.boatrace.jp/owpc/pc/race/beforeinfo?hd={day.replace("-","")}&jcd={v:02}&rno={r}'
    for attempt in range(2):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'boatrace-exhibition-research/1.0'})
            with urllib.request.urlopen(req,timeout=15) as res:
                raw=res.read(2*1024*1024+1)
                if len(raw)>2*1024*1024:raise ValueError('oversize')
                if res.geturl().split('?')[-1]!=url.split('?')[-1]:raise ValueError('unexpected_redirect')
            a=official_times(raw,ids);time.sleep(.4);return k,a,None
        except urllib.error.HTTPError as e:
            reason='http_'+str(e.code)
            if e.code in (401,403,404,429):break
        except ValueError as e:reason=str(e);break
        except OSError as e:reason=type(e).__name__
        time.sleep(1)
    return k,None,reason
def recover_official(day,missing,ids):
    out={};errors=Counter();denied=False
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i in range(0,len(missing),2):
            batch=list(ex.map(lambda k:fetch_official(day,k,ids[k]),missing[i:i+2]))
            for k,a,err in batch:
                if a:out[k]=a
                else:errors[err]+=1
                if err in ('http_401','http_403','http_429'):denied=True
            if denied:break
    return out,dict(errors),denied
