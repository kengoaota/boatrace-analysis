"""Official B-program reference fallback; never a live odds or cutoff observation."""
from datetime import datetime,date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import re

from collect_live import JST,stamp,write_json
from model.archives import text,program,DIGITS
from collect import SOURCE

def parse_program(source,day):
    lines=source.translate(DIGITS).splitlines()
    if not lines or lines[0]!='STARTB' or lines[-1]!='FINALB':
        raise ValueError('incomplete B program')
    venues=set()
    active=None
    valid_date=False
    deadlines={}
    for raw in lines[1:-1]:
        marker=re.fullmatch(r'(\d{2})B(BGN|END)',raw)
        if marker:
            v=int(marker[1])
            if marker[2]=='BGN':
                if active is not None or v in venues or not 1<=v<=24:
                    raise ValueError('invalid venue start')
                active=v
                valid_date=False
            else:
                if active!=v or not valid_date:
                    raise ValueError('venue date or end mismatch')
                venues.add(v)
                active=None
            continue
        if active is None:
            continue
        header=re.search(r'(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日',raw)
        if header:
            if date(*map(int,header.groups()))!=day:
                raise ValueError('B program date mismatch')
            valid_date=True
        match=re.match(r'^(\d{1,2})R\b.*締切予定\s*((?:[01]\d|2[0-3]):[0-5]\d)',raw.strip())
        if match:
            key=(active,int(match[1]))
            if not 1<=key[1]<=12 or key in deadlines:
                raise ValueError('invalid duplicate race')
            deadlines[key]=match[2]
    if active is not None or not venues:
        raise ValueError('B program venue block incomplete')
    boats=program(source)
    if not deadlines or set(deadlines)!=set(boats) or {v for v,r in deadlines}!=venues:
        raise ValueError('B program race identities do not match')
    return deadlines,boats

def ensure_archive_schedule(root,day):
    # This is a separate officially published data product, not a retry
    # using another identity or a proxy to the refused live page.
    target=root/'archive_schedule.json'
    if target.exists():
        return
    url=f'{SOURCE}/B/{day:%Y%m}/b{day:%y%m%d}.lzh'
    try:
        with TemporaryDirectory() as d:
            path=Path(d)/'program.lzh'
            with urlopen(url,timeout=20) as response:
                raw=response.read(2_000_001)
            received=datetime.now(JST)
            if len(raw)>2_000_000 or received.date()!=day:
                raise ValueError('invalid program size or day')
            path.write_bytes(raw)
            deadlines,boats=parse_program(text(path),day)
        digest=sha256(raw).hexdigest()
        rows={}
        for (v,r),cutoff in sorted(deadlines.items()):
            key=f'{v:02}-{r:02}'
            end=datetime.fromisoformat(f'{day}T{cutoff}:00+09:00')
            rows[key]={'venue':v,'race':r,'deadline_jst':cutoff,
                       'deadline_source':url,'deadline_status':'archive_scheduled_cutoff',
                       'deadline_observed_at':stamp(received),'start_jst':None,
                       'status':'scheduled' if received<end else 'archive_elapsed'}
            if received<end and set(boats[v,r])==set(range(1,7)):
                entry=root/'archive_entries'/f'{key}.json'
                if not entry.exists():
                    write_json(entry,{'page':'racelist','status':'saved','source':url,
                                      'source_kind':'official_B_program','fetched_at':stamp(received),
                                      'sha256':digest,
                                      'archive_boats':{str(i):[x[0],*x[2:]] for i,x in boats[v,r].items()}})
        write_json(target,{'date':str(day),'source':url,'sha256':digest,'updated_at':stamp(received),
                           'quality':'reference','races':rows})
        write_json(root/'archive_fallback_status.json',{'status':'saved','source':url,
                   'at':stamp(received),'races':len(rows)})
    except Exception as exc:
        write_json(root/'archive_fallback_status.json',{'status':'missing','source':url,
                   'at':stamp(datetime.now(JST)),'reason':f'{type(exc).__name__}: {exc}'})
        raise
