"""Fixed split. Fit on Dec 9-18 only, screen on Dec 19-24, reserve Dec 25-30."""
from x20_attack_read import *
from x20_wall_review import make,alternatives
from x20_wall_model import racers,branch
from x20_replay_cash import settle,summary
from x20_scene_source import encode,digest
from collections import Counter
from pathlib import Path
from datetime import datetime
from math import log
import gzip,json
TAGS=('market','race','blend')
def load():
    root=Path('attack-archive')
    root.mkdir(exist_ok=True)
    path=root/'v1.json.gz'
    if path.exists():return json.loads(gzip.decompress(path.read_bytes()))
    data,truth,f,choices,_,_=make()
    rows=[]
    for d,items in sorted(choices.items()):
        for k,p in sorted(items.items()):
            forecast=f[d][k]
            alternatives(p,forecast)
            r=data[d][k]
            y=truth[d][k]
            x=r['x']
            assert max(max(v) for v in x['provenance'].values())<=x['at']
            x={a:x.get(a) for a in ['book','weather','ex']}
            rows.append([d,k,forecast,x,p['picks']['both'],r['dist'],y])
    assert sum(d<="2026-12-30" for d,*_ in rows)==3556
    path.write_bytes(gzip.compress(encode(rows),compresslevel=2,mtime=0))
    return rows

def label(f,y):
    if not racers(y) or not y.get('style'):return
    a=y['w'][0]
    return a+(IN if a==f['line'][0] else branch(y))

def fit(rows,stop):
    at=datetime.fromisoformat(stop+'T00:00:00+09:00').timestamp()
    models={}
    for d,k,f,x,old,dist,y in rows:
        if d>=stop or not y.get('known') or y['known']>=at:continue
        target=label(f,y)
        if not target:continue
        h,m=features(f,x)
        def train(tag,frame,winner,ridge):
            if tag not in models:models[tag]=Choice(len(next(iter(frame.values()))[1]),ridge=ridge)
            models[tag].add(frame,winner)
        train('head',h,target[0],160)
        if target[1:]!=IN:
            for tag in TAGS:
                train(tag,form(m[target[0]],tag),target[1:],100)
    for z in models.values():z.finish()
    return {k:m.beta for k,m in models.items()}

def measure(pr,truth):
    a=truth[0]
    rivals=[t for t in pr if not t.endswith(IN)]
    ordered=sorted(rivals,key=lambda t:(-pr[t],t))
    leaders=sorted(pr,key=lambda t:(-pr[t],t))
    stats=Counter(n=1,bs=1-2*pr[truth]+sum(v*v for v in pr.values()),ll=-log(pr[truth]),
                  top=leaders[0]==truth,two=truth in leaders[:2],three=truth in leaders[:3],
                  lead=ordered[0]==truth,both=truth in ordered[:2])
    if truth in rivals:
        cond=norm({t:p for t,p in pr.items() if t[0]==a})
        stats.update(out=1,style=max(cond,key=cond.get)==truth,
                     cond=1-2*cond[truth]+sum(v*v for v in cond.values()))
    for mode in (M,S,Z):
        best=max((t for t in rivals if t[1:]==mode),key=pr.get)
        stats[mode]+=int(best==truth)
        stats['obs'+mode]+=int(truth[1:]==mode)
    return stats

def report(groups):
    for tag,g in groups.items():
        n=g['n']
        print('SCORE',tag,n,*[round(g[z]/n,6) for z in ('bs','ll')],*[g[z] for z in ('top','two','three','lead','both','out','style')],
              round(g['cond']/max(1,g['out']),6),*[str(g[m])+'/'+str(g['obs'+m]) for m in (M,S,Z)])

def screen():
    rows=load()
    models=fit(rows,'2026-12-19')
    by={k:Counter() for k in ['current']+list(TAGS)+[t+'+' for t in ('current',*TAGS)]}
    cash=[]
    for d,k,f,x,old,dist,y in rows:
        if not '2026-12-19'<=d<='2026-12-24':continue
        if y.get('w'):cash.append(settle(dict(y,day=d,v=k[:2]),old))
        ans=label(f,y)
        if not ans:continue
        frames=features(f,x)
        for name,g in by.items():
            tag=name.rstrip('+')
            pr=predict(f,frames,tag,models.get(tag,()),models['head'] if name.endswith('+') else ())
            g.update(measure(pr,ans))
    print('CHECK',len(rows),digest(models),'8 picks',summary(cash))
    report(by)
if __name__=='__main__':screen()
