"""Research only. Water conditions recorded before the selected decision."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json, re, sys, unicodedata, math
JST=timezone(timedelta(hours=9))

def instant(x):
    try:
        d=datetime.fromisoformat(x)
        if d.tzinfo:return d.timestamp()
    except (TypeError,ValueError):
        pass

def parse(raw,day,k,commit):
    p=raw.get('pages',{}).get('beforeinfo') or {}
    cut=instant(p.get('deadline'))
    at=instant(p.get('fetched_at'))
    if not (cut and at and commit and p.get('status')=='saved' and not p.get('closing')):return
    if raw.get('deadline') and instant(raw['deadline'])!=cut:return
    if not cut-3600<=at<cut or commit>=cut:return
    dt=datetime.fromtimestamp(at,JST)
    if dt.date().isoformat()!=day:return
    v=p.get('preview') or {}
    w=v.get('weather') or {}
    wind,wave=w.get('wind_m_s'),w.get('wave_cm')
    if not all(type(n) in (int,float) and math.isfinite(n) and n>=0 for n in (wind,wave)):return
    label=unicodedata.normalize('NFKC',str(v.get('weather_source_label','')))
    tm=re.search(r'(\d{1,2}):(\d{2})\s*現在',label)
    rn=re.search(r'(\d{1,2})\s*R\s*時点',label)
    if tm:
        h,m=map(int,tm.groups())
        if h>=24 or m>=60:return
        then=dt.replace(hour=h,minute=m,second=0,microsecond=0).timestamp()
        if not 0<=at-then<=3600:return
        mark=f'{h:02d}:{m:02d}'
    elif rn and 1<=int(rn[1])<int(k[-2:]) and int(k[-2:])-int(rn[1])<=2:
        mark=rn[1]+'R'
    else:return
    return [cut,at,commit,wind,wave,mark,v.get('weather_timestamp_verified') is True]

def extract(root,day,commits):
    rows={}
    for path in sorted((root/'live'/day/'exhibition_live').glob('*/*.json')):
        k=path.parent.name
        if not re.fullmatch(r'\d\d-\d\d',k):continue
        ts=commits.get(path.relative_to(root).as_posix())
        if not ts:continue
        try:r=parse(json.loads(path.read_bytes()),day,k,ts)
        except (ValueError,TypeError,AttributeError):continue
        if r:rows.setdefault(k,[]).append(r)
    return rows

def latest(rows,cut,at):
    return max((r for r in rows if r[0]==cut and max(r[1],r[2])<=at),key=lambda r:(r[1],r[2]),default=None)

if __name__=='__main__':
    from x20_forward_audit_v1 import seen
    root,lo,hi=sys.argv[1:]
    commits=seen('weather-history.txt')
    out=Path('water')
    out.mkdir(exist_ok=True)
    counts={}
    for n in range(int(lo),int(hi)+1):
        day=f'2026-12-{n:02d}'
        a=extract(Path(root),day,commits)
        counts[day]=len(a)
        (out/(day+'.json')).write_text(json.dumps(a,sort_keys=True,separators=(',',':')))
    print('REP surface_'+lo,json.dumps(counts))
