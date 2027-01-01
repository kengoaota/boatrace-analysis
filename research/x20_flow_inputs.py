"""Time-locked course, racer and market data. No orders or production writes."""
from collections import Counter,defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import gzip,json
import x20_scene_source as src
import x20_turn_input as turn
from x20_wall8_engine import Engine
from x20_net_audit import DAY,JST,LIVE_REF,settle,summary,slate
from x20_prior_slate import predict
from x20_prior_archive import parse,unpack
from x20_card_restore import restore,parse_card

CACHE=Path('flow-inputs')
def dump(name,obj):
    (CACHE/name).write_bytes(gzip.compress(src.encode(obj),compresslevel=3,mtime=0))

def fetch(name):
    return json.loads(gzip.decompress((CACHE/name).read_bytes()))

def training():
    out=[]
    days=[]
    for path in sorted(Path('history/raw').glob('2026-*/K*.lzh')):
        d=path.parent.name
        if d>='2026-12-01':continue
        try:
            f=src.read(path.with_name('manifest.json'))
            meta=f['files']['K']
            if (d!=f['date'] or path.name!=meta['filename'] or path.name!='K'+d.replace('-','')[2:]+'.lzh'
                or sha256(path.read_bytes()).hexdigest()!=meta['sha256']):continue
            raw=unpack(path)
        except (KeyError,OSError,AssertionError):continue
        days.append(d)
        for v,m,field in parse(raw):
            out.append([v,m,[field[j][0] for j in range(1,7)],[field[j][1] for j in range(1,7)]])
    print('RAW',len(days),len(out),Counter(m for v,m,*_ in out).most_common(8),flush=True)
    assert len(out)==17138 and max(days)<'2026-12-01'
    dump('history.gz',out)

def jan():
    root=src.LIVE=turn.LIVE=Path('closing')
    stamps=src.snapshot(root,LIVE_REF,[DAY])
    live=src.read(Path('decisions')/DAY/'wall8.json')
    sch=src.read(root/'live'/DAY/'schedule.json')['races']
    state=Path('published/wall8-state/current.json.gz')
    engine=Engine.read(state)
    assert engine.day==DAY and sha256(state.read_bytes()).hexdigest()==live['model']
    check=Counter()
    result=[]
    for k,z in sorted(live['races'].items()):
        if k in live['cancelled'] or not z.get('result'):continue
        cut=datetime.fromtimestamp(z['cut'],JST)
        q=None
        if z.get('route'):
            check['five']+=1
        else:
            x=turn.capture(DAY,k,cut,sch,stamps)
            if z.get('card') is False:
                desc=set()
                for folder in ('morning_entries','recovery_entries'):
                    path=f'live/{DAY}/{folder}/{k}.json'
                    if path not in stamps:continue
                    doc=src.read(root/path)
                    if stamps[path]>z['cut']-z['m']*60:desc.add('late')
                    elif doc.get('status')!='saved':desc.add('bad_status')
                    elif src.ts(doc.get('deadline'))!=cut:desc.add('deadline')
                    else:
                        try:desc.add('parsed' if parse_card(doc)[0] else 'malformed')
                        except Exception:desc.add('error')
                check['entry-'+('+'.join(sorted(desc)) or 'absent')]+=1
            if src.digest(x)==z['hash']:
                view=restore(x,DAY,k,cut,sch[k],stamps,root) if z.get('cardSource') else x
                if not z.get('readingHash') or src.digest(view)==z['readingHash']:
                    q,_=predict(engine,DAY,k,view)
                    if view is x:assert q['p']==z['p']
                    assert round(q['f']['rows'][z['inside']]['win'],7)==z['insideProb']
                    check['matched']+=1
            if q is None:check['frozen_only']+=1
        y=src.outcome(DAY,k,cut,stamps)
        r=settle(dict(y,day=DAY,v=k[:2]),z['p'])
        assert z['win']==y['w'] and [int(r[4]>0),r[2],r[3]]==z['result']
        result.append([DAY,k,z['p'],q,z.get('cardSource'),y,z.get('insideProb')])
    print('SOURCE',dict(check),flush=True)
    assert len(result)==143
    dump('jan.gz',result)
    dump('status.gz',check)

def rows():
    for d,k,b,q,info,y in slate():
        if d<DAY:
            yield d,k,b,q,info,y,round(q['f']['rows'][q['line'][0]]['win'],7)
    yield from fetch('jan.gz')

def depth(b,w):
    return max(i for i in range(4) if any(t[:i]==w[:i] for t in b))

def diagnostics():
    bags=defaultdict(list)
    counts=defaultdict(Counter)
    for d,k,b,q,info,y,ip in rows():
        if not y.get('w'):continue
        g='jan' if d==DAY else 'dec'
        groups=['all','five' if ip is None else 'weak' if ip<.4 else 'mid' if ip<.6 else 'solid']
        if q:
            groups.append('card' if q['x']['entry'] else 'no_card')
            if info:groups.append('restored')
        if '1' not in y['w']:groups.append('off')
        if y['w'][0]!='1':groups.append('otherWin')
        if y.get('style')=='まくり' and y['w'][0]!='1':groups.append('sweep')
        r=settle(dict(y,day=d,v=k[:2]),b)
        for group in groups:
            bags[g,group].append(r)
            c=counts[g,group]
            c[depth(b,y['w'])]+=1
            c['profitable']+=r[3]>800
            c['all1']+=all('1' in t for t in b)
            c['off']+='1' not in y['w']
            c['off0']+=('1' not in y['w'] and all('1' in t for t in b))
    for (g,key),rs in sorted(bags.items()):
        c=counts[g,key]
        v=summary(rs)
        print('DIAG',g,key,v[0],*(c[i] for i in [0,1,2,3,'profitable','off','all1','off0']),v[6],v[5])
    assert summary(bags['dec','all'])[:6]==[3755,1781,47.43,3004000,2381960,-622040]
    assert summary(bags['jan','all'])[:6]==[143,58,40.56,114400,75740,-38660]
    print('LOCK',len(fetch('history.gz')),fetch('status.gz'),src.digest(fetch('jan.gz')),flush=True)

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    if not (CACHE/'history.gz').exists():training()
    if not (CACHE/'jan.gz').exists():jan()
    diagnostics()
