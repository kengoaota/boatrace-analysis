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

def secondary(raw,day):
    stadiums=json.loads(raw,object_pairs_hook=unique)['programs']['stadiums']
    rows=[]
    for v,venue in stadiums.items():
        for n,r in venue['races'].items():
            o=r.get('odds')
            if not isinstance(o,dict):continue
            if not all((obj.get('date'),obj.get('stadium_number'),obj.get('race_number'))==(day,int(v),int(n)) for obj in (r,o)):
                continue
            rows.append(dict(date=day,stadium_number=int(v),number=int(n),
                        exacta_odds=o.get('exacta'),trifecta_odds=o.get('trifecta')))
    return parse(json.dumps({'odds':rows}),day)[0]

def main(src,sha,out):
    base=out.parent/'2026'
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((base/'manifest.json').read_text())
    monthly=defaultdict(Counter)
    total=Counter()
    index={}
    errors={}
    missing=[]
    for i in range(348):
        day=(dt.date(2026,1,1)+dt.timedelta(days=i)).isoformat()
        races={}
        if day in manifest:
            orig=(base/(day+'.json')).read_bytes()
            assert digest(orig)==manifest[day]['output_sha256']
            races=json.loads(orig)['races']
        rel='docs/v1/2026/'+day.replace('-','')+'.json'
        file=src/rel
        extra={}
        info={}
        counts=Counter()
        if file.is_file():
            raw=file.read_bytes()
            try:
                candidates=secondary(raw,day)
            except (KeyError,ValueError,TypeError,AttributeError) as e:
                errors[day]=str(e)[:90]
                candidates={}
            for key,item in candidates.items():
                old=races.get(key)
                if old and all(old['complete'].values()):continue
                if old and not all(item['complete'].values()):continue
                if not any(item[m] for m in MARKETS):continue
                counts['replaced_incomplete' if old else 'added_races']+=1
                extra[key]=item
            if extra:
                meta=dict(date=day,source_path=rel,source_sha256=digest(raw),source_commit=sha)
                info['extra_sha256']=save(out/(day+'.json'),dict(**POLICY,**meta,races=extra))
                races.update(extra)
        if not races:
            missing.append(day)
            continue
        counts.update(days_present=1,races=len(races))
        for item in races.values():
            for m in MARKETS:counts[m+'_complete']+=int(item['complete'][m])
            counts['both_complete']+=int(all(item['complete'].values()))
        total.update(counts)
        monthly[day[:7]].update(counts)
        index[day]=dict(counts=counts,base_sha256=manifest.get(day,{}).get('output_sha256'),**info)
    assert total['added_races']>0 and len(index)+len(missing)==348
    summary=dict(**POLICY,base='reference-books/2026',supplement='turnmark/api',source_commit=sha,
                 merge='Load base races if present. Update by whole race key from supplement on matching dates. Never combine quotes.',
                 range=['2026-01-01','2026-12-14'],totals=total,monthly=monthly,missing_dates=missing,invalid_secondary_dates=errors)
    save(out/'manifest.json',index,True)
    save(out/'summary.json',summary,True)
    (out/'LICENSE.source').write_bytes((src/'LICENSE').read_bytes())
    print(json.dumps(dict(totals=total,missing=missing,errors=errors)))

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
