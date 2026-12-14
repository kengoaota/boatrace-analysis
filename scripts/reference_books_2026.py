"""Import only public daily snapshots. No imputation or live use."""
import datetime as dt
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from collections import Counter, defaultdict

MARKETS = {'exacta': 2, 'trifecta': 3}
EXPECTED = {name: list(itertools.permutations('123456', size)) for name, size in MARKETS.items()}
POLICY = dict(quality='untimed_public_reference', observation_at=None, live_eligible=False,
              pre_cutoff_verified=False, research_only=True)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def unique(items):
    data = {}
    for k,v in items:
        if k in data:
            raise ValueError('duplicate json key')
        data[k] = v
    return data

def quotes(book, name):
    out = {}
    for key in EXPECTED[name]:
        value = book
        for lane in key:
            value = value.get(lane) if isinstance(value,dict) else None
        if type(value) in (int,float) and math.isfinite(value) and value >= 1:
            out['-'.join(key)] = value
    return out

def parse(raw, day):
    rows = json.loads(raw,object_pairs_hook=unique)['odds']
    if not isinstance(rows,list):raise ValueError('bad daily list')
    records, blocked = {}, set()
    totals = Counter(days_present=1,source_rows=len(rows))
    for r in rows:
        if not isinstance(r,dict) or r.get('date') != day:
            totals['invalid_identity']+=1
            continue
        v,n = r.get('stadium_number'),r.get('number')
        if type(v)!=int or type(n)!=int or not (1<=v<=24 and 1<=n<=12):
            totals['invalid_identity']+=1
            continue
        key = f'{v:02}-{n:02}'
        if key in records or key in blocked:
            records.pop(key,None)
            blocked.add(key)
            continue
        books={m:quotes(r.get(m+'_odds'),m) for m in MARKETS}
        books['complete']={m:len(books[m])==len(EXPECTED[m]) for m in MARKETS}
        records[key]=books
    totals['duplicate_keys']=len(blocked)
    totals['races']=len(records)
    for book in records.values():
        for m in MARKETS:
            totals[m+'_complete']+=int(book['complete'][m])
            totals[m+'_partial']+=int(0<len(book[m])<len(EXPECTED[m]))
            totals[m+'_empty']+=int(not book[m])
        totals['both_complete']+=int(all(book['complete'].values()))
    return records,totals

def save(path, data, pretty=False):
    raw=(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,
                    indent=2 if pretty else None,separators=None if pretty else (',',':'))+'\n').encode()
    if path.exists() and path.read_bytes()!=raw:
        raise RuntimeError('immutable output conflict '+str(path))
    if not path.exists():path.write_bytes(raw)
    if digest(path.read_bytes())!=digest(raw):raise RuntimeError('verification failed')
    return digest(raw)

def main(src,sha,out):
    start,end=dt.date(2026,1,1),dt.date(2026,12,14)
    out.mkdir(parents=True,exist_ok=True)
    days,missing,errors={},[],{}
    monthly=defaultdict(Counter)
    total=Counter()
    for i in range((end-start).days+1):
        day=(start+dt.timedelta(days=i)).isoformat()
        rel='docs/v3/2026/'+day.replace('-','')+'.json'
        file=src/rel
        if not file.is_file():
            missing.append(day)
            monthly[day[:7]]['days_missing']+=1
            total['days_missing']+=1
            continue
        raw=file.read_bytes()
        try:
            races,counts=parse(raw,day)
        except (ValueError,TypeError,KeyError) as exc:
            errors[day]=str(exc)[:90]
            continue
        info=dict(date=day,source_path=rel,source_sha256=digest(raw),counts=counts)
        check=save(out/(day+'.json'),dict(**POLICY,**info,source_commit=sha,races=races))
        days[day]=dict(**info,output_sha256=check)
        monthly[day[:7]].update(counts)
        total.update(counts)
    if not total['exacta_complete'] or not total['trifecta_complete']:raise RuntimeError('no valid matrices')
    summary=dict(**POLICY,source='lamrongol/BoatraceOdds',source_commit=sha,
                 range=[str(start),str(end)],totals=total,monthly=monthly,missing_dates=missing,invalid_dates=errors)
    save(out/'manifest.json',days,True)
    save(out/'summary.json',summary,True)
    (out/'LICENSE.source').write_bytes((src/'LICENSE').read_bytes())
    print(json.dumps(dict(totals=total,missing=missing,errors=errors)))
    assert len(days)+len(missing)+len(errors)==348
    assert sum(i['counts']['races'] for i in days.values())==total['races']

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
