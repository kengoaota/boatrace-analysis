"""Exact production function and frozen old forecasts. Primary and secondary scored separately."""
from x20_prior_scenario import scenario,judge
from x20_prior_test import slate,racers
from collections import Counter,defaultdict
from x20_turn_model import E
from x20_scene_source import digest
from random import Random
from pathlib import Path
import json
def run():
    raw=slate()
    cases=[]
    sets=defaultdict(Counter)
    w=json.loads(Path('published/2027-01-01/wall8.json').read_text())['races']
    for d,k,tickets,q,info,y in raw:
        original=digest([q,tickets])
        a=q['a']
        z=scenario(q['f'],a)
        assert digest([q,tickets])==original and z['ranked'][0]==a['paths'][0]
        assert len(set(tuple(row[:2]) for row in z['ranked']))==3
        if not racers(y) or not y.get('style'):continue
        win,style=y['w'],y['style']
        truth=[win[0],style]
        hit,rank=judge(z,win,style)
        old=any(t[:2]==truth for t in a['paths'])
        inside=truth==[q['line'][0],E]
        fav=truth==['1',E]
        diff=z['move']!=E
        assert (rank==1)==(truth==[a['boat'],a['move']])
        st=Counter(n=1,boat1=fav,inside=inside,main=hit,changed=diff,gained=hit and not inside,
                   lost=inside and not hit,first=rank==1,prior=old,top=rank>0,add=rank>0 and not old,drop=not rank and old)
        games=['jan'] if d.startswith('2027') else ['dec','early' if d<'2026-12-19' else 'mid' if d<'2026-12-25' else 'late',d,k[:2]]
        if games==['jan'] and isinstance(w[k].get('attackMatch'),bool):
            games.append('replay28')
            if w[k]['attack']==a:games.append('same_inputs')
        for label in games:sets[label].update(st)
        cases.append([d,k,z])
    assert sets['dec']['n']==3654 and sets['dec']['first']==420 and sets['dec']['main']==2037 and sets['dec']['top']==870
    print('CHECK slate',len(raw),len(cases),digest(cases))
    for name,z in sorted(sets.items()):
        if not name.startswith('2026'):
            print('METRIC',name,' '.join(str(z[i]) for i in 'n boat1 inside main changed gained lost first prior top add drop'.split()))
    for base,new in [('inside','main'),('prior','top')]:
        daily=[(z['n'],z[new]-z[base]) for name,z in sets.items() if name.startswith('2026')]
        rnd=Random(20270101)
        def draw():
            n,total=map(sum,zip(*rnd.choices(daily,k=len(daily))))
            return round(100*total/n,3)
        boot=sorted(draw() for i in range(10000))
        print('RANGE',new,boot[249],boot[9749])
if __name__=='__main__':run()
