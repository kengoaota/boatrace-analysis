"""Use direct archived third-place decisions, plus the fixed 4001-race ledger."""
from x20_box_input import src,rows,read,current,turn,ROOT,DAY,scenario,runner,JST
from x20_flow_inputs import fetch
from x20_flow_model import Courses
from x20_turn_model import E,O
from collections import Counter
from pathlib import Path
from datetime import datetime
from itertools import chain,permutations
from math import exp
import subprocess,gzip,json
PIN='4e16ca12679dc7005e2bab3b979e32e638f174b3'
FILE=Path('joined/locked.gz')
def legacy():
    def git(*a):return subprocess.check_output(['git','-C','old-third',*a],text=True)
    assert git('rev-parse','HEAD').strip()==PIN
    git('fetch','--no-tags','--filter=blob:none','--shallow-since=2026-12-07T00:00:00Z','origin',PIN)
    paths=[s+'/predictions/*/*/G_independent_positions.json' for s in ('2026-12-*','2027-01-0*')]
    git('sparse-checkout','set','--no-cone',*['/'+s for s in paths])
    times={}
    for s in git('log','--first-parent','--no-renames','--format=@%ct','--name-only','--',*paths).splitlines():
        if s.startswith('@'):at=int(s[1:])
        elif s:times.setdefault(s,at)
    print('GFILES',len(times),flush=True)
    return times
def oldpick(d,k,cut,times):
    rev=datetime.fromtimestamp(cut,JST).strftime('%H%M')
    rel=f'{d}/predictions/{k}/{rev}/G_independent_positions.json'
    if rel not in times:return [],'absent'
    g=src.read(Path('old-third')/rel)
    if g.get('key')!=k or g.get('status') in ('error','failed','rejected','cancelled') or g.get('retrospective')!=False:return [],'invalid'
    if not g.get('cutoff') or src.ts(g['cutoff']).timestamp()!=cut:return [],'cut'
    if not g.get('calculated_at') or not 0<src.ts(g['calculated_at']).timestamp()<=times[rel]+1 or times[rel]>=cut-120:return [],'late'
    policy=g.get('odds_used') or g.get('inputs',{}).get('market_odds_used') or str(g.get('selection_mode')).startswith('roi_')
    r=(g.get('roi_ranked_boats') or g.get('balanced_ranked_boats')) if policy else []
    source='roi'
    p=g.get('probabilities')
    if not r and isinstance(p,dict) and all(float(p.get(a,0))>0 for a in '123456'):
        r=sorted('123456',key=lambda a:(-float(p[a]),a));source='prob'
    if not r:
        r=g.get('ranked_boats') or g.get('candidates') or []
        source='saved'
    t=list(dict.fromkeys(str(a) for a in r if str(a) in list('123456')))
    return (t[:3],source) if len(t)>=2 else ([], 'short')
def traits(q,v,p,courses):
    x=q['x']
    line=q['line']
    idx={a:j for j,a in enumerate(line)}
    fs=q['f']['rows']
    ident={a:x['entry'][a][0] if x.get('entry') else None for a in line}
    moves={a:fs[a]['moves']['player'] if idx[a] else {E:.94,O:.06} for a in line}
    best={a:max(moves[a],key=moves[a].get) for a in line}
    weights={}
    for c in '123456':
        if c in p:continue
        for perm in permutations(p+c):
            t=''.join(perm)
            a,b,h=t
            i,j,l=map(idx.get,t)
            style,venue=courses.factors(v,i,j,l,moves[a])
            follow=courses.form(ident[b],j,best[a],2)+courses.form(ident[h],l,best[a],3)
            weights[t]=[q['dist'][t],(x.get('book') or {}).get(t),round(exp(style+.4*venue),8),round(exp(.4*follow),8)]
    assert len(weights)==24
    return weights,bool(x.get('entry'))
def build():
    times=legacy()
    hist=Courses(fetch('history.gz'))
    data={(e['d'],e['k']):e for e in read()}
    old=turn.inputs()
    wall={p.parent.name:src.read(p)['races'] for p in ROOT.glob('*/wall8.json')}
    output=[]
    for d,k,b,q,_,y,_ in chain(rows(),current()):
        if (d,k) not in data:continue
        e=data[d,k]
        cut=wall[d][k]['cut'] if d>=DAY else old[d][k][0]['cut']
        plan=scenario(q['f'],q['a'])
        assert e['pair']==plan['boat']+runner(plan,q['a'],q['dist'])['boat'] and e['b']==b
        legacy3,source=oldpick(d,k,cut,times)
        w,entry=traits(q,k[:2],e['pair'],hist)
        output.append([d,k,w,legacy3,source,plan['move'],entry])
    assert len(output)==4001
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(gzip.compress(src.encode(output),compresslevel=3,mtime=0))
def features():return json.loads(gzip.decompress(FILE.read_bytes()))
if __name__=='__main__':
    if not FILE.exists():build()
    saved=features()
    data={(e['d'],e['k']):e for e in read()}
    print('SNAP',len(saved),src.digest(saved),Counter(s for d,k,w,t,s,m,x in saved),Counter(m for d,k,w,t,s,m,x in saved))
    print('ENTRY',sum(r[-1] for r in saved))
    print('TYPES',Counter((len(data[d,k]['x'].get('third',[])),len(t)) for d,k,w,t,*_ in saved))
    for d in sorted(set(r[0] for r in saved)):
        a=[(t,data[day,k]['x'].get('third')) for day,k,_,t,*_ in saved if day==d]
        print('JOIN',d,len(a),sum(bool(t) for t,h in a),sum(bool(h) for t,h in a),sum(bool(t and h) for t,h in a))
