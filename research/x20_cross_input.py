"""Read other complete T-15 grids at the same snapshot as the racer & exhibition features."""
from collections import defaultdict,Counter
from pathlib import Path
from datetime import datetime,timezone,timedelta
from itertools import permutations,combinations
from math import isfinite
import gzip,json,subprocess
from x20_turn_input import inputs,valid,ts,quotes
from x20_scene_source import encode,digest
from x20_prior_test import slate,racers
from x20_prior_scenario import scenario,judge
from x20_replay_cash import settle,summary

PIN='1e3f128a322fd062d2035c1eccf5de8d1d273e12'
SPACES={kind:{'-'.join(t) for t in perm('123456',n)} for kind,perm,n in
        [('pair',permutations,2),('trio',combinations,3),('duo',combinations,2)]}
cache=Path('cross-books/fixed.gz')

def secondaries(doc,k,cut,at,saved,book):
    if not (book and saved and 0<saved<=at.timestamp() and doc.get('slot')==15 and ts(doc.get('deadline'))==cut):
        return {}
    p=doc.get('pages') or {}
    if quotes(p.get('odds3t',{}),cut,at)!=book:return {}
    extras={}
    for kind,grid in SPACES.items():
        key='odds3f' if kind=='trio' else 'odds2tf'
        page=p.get(key) or {}
        if kind=='pair':page=page.get('exacta') or {}
        url=f'https://www.boatrace.jp/owpc/pc/race/{key}?hd={cut:%Y%m%d}&jcd={k[:2]}&rno={int(k[-2:])}'
        if not valid(page,cut,at) or page.get('source')!=url:continue
        try:
            fetch,pub=ts(page['fetched_at']),ts(page['publisher_at'])
            odds=page['odds']
            if not (840<=(cut-fetch).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and
                    pub<=fetch and fetch.timestamp()<=saved and odds.keys()==grid and
                    all(type(v) in (int,float) and isfinite(v) and v>=1 for v in odds.values())):continue
            extras[kind]={t.replace('-',''):v for t,v in odds.items()}
        except (KeyError,TypeError,ValueError,AttributeError):continue
    return extras

def collect(rows):
    root=Path('rosters')
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args],text=True)
    assert git('rev-parse','HEAD').strip()==PIN
    paths=['live/'+d+'/timed/*/*-15.json' for d in ('2026-12-*','2027-01-01')]
    git('fetch','--no-tags','-q','--filter=blob:none','--shallow-since=2026-12-07T00:00:00+09:00','origin','boatrace-live')
    assert git('rev-parse','HEAD^').strip()
    git('sparse-checkout','set','--no-cone',*['/'+p for p in paths])
    stamps={}
    for s in git('log','--first-parent','--format=@%ct','--name-only','--no-renames','--',*paths).splitlines():
        if s.startswith('@'):stamp=int(s[1:])
        elif s:stamps.setdefault(s,stamp)
    raw=inputs()
    jan=json.loads(Path('published/2027-01-01/wall8.json').read_bytes())['races']
    data={}
    for d,k,_,q,_,_ in rows:
        tag=d+'/'+k
        x=jan[k] if d=='2027-01-01' else raw[d][k][0]
        cut=datetime.fromtimestamp(x['cut'],timezone(timedelta(hours=9)))
        at=cut-timedelta(minutes=x['m'])
        assert x['m'] in (5,8)
        if d<'2027-01-01':
            assert x['at']==at.timestamp() and x['book']==q['x']['book']
        rel=f'live/{d}/timed/{k}/{cut:%H%M}-15.json'
        doc=json.loads((root/rel).read_bytes()) if rel in stamps else {}
        data[tag]=secondaries(doc,k,cut,at,stamps.get(rel),q['x']['book'])
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(gzip.compress(encode([digest(rows),data]),mtime=0))

def load():
    rows=slate()
    if not cache.exists():collect(rows)
    check,data=json.loads(gzip.decompress(cache.read_bytes()))
    assert digest(rows)==check and len(data)==len(rows)
    return rows,data

def audit():
    rows,data=load()
    stats=defaultdict(Counter)
    bets=defaultdict(list)
    for d,k,base,q,_,y in rows:
        period='dec' if d<'2027' else 'jan'
        grid=data[d+'/'+k]
        g=stats[period+'-source']
        g.update(n=1,tri=bool(q['x']['book']),**{key:1 for key in grid})
        if not y.get('w'):continue
        w=y['w']
        cash=settle(dict(y,day=d,v=k[:2]),base)
        bets[period].append(cash)
        s=scenario(q['f'],q['a'])
        cases=['all']
        if racers(y) and y.get('style'):
            main,rank=judge(s,w,y['style'])
            if main:cases+=['main','escape' if s['move']=='逃げ' else 'overtake']
            if rank==1:cases+=['attack']
            if rank:cases+=['top3']
        for label in cases:
            c=stats[period+'-'+label]
            c['n']+=1
            c['ticket' if w in base else 'third' if any(t[:2]==w[:2] for t in base)
              else 'second' if any(t[0]==w[0] for t in base) else 'first']+=1
            if w not in base:
                c['flip23']+=(w[0]+w[2]+w[1]) in base
                c['flip12']+=(w[1]+w[0]+w[2]) in base
    for tag,v in stats.items():print('LOSS',tag,dict(v))
    for key,bag in bets.items():print('CASH',key,summary(bag))
    assert summary(bets['dec'])[:2]==[3755,1781]
    print('CHECK grids',digest(data))
if __name__=='__main__':audit()
