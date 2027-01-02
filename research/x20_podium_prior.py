"""Reproduce the previous tickets, residual inputs and Jan 2 dawn state once."""
from pathlib import Path
from collections import defaultdict
import gzip,json
from x20_flow_inputs import rows,fetch,settle,summary,DAY,src
from x20_flow_model import Follow,Courses
from x20_flow_guard import make
from x20_flow_weather import wind_codes
from x20_wall8_engine import dawn
from x20_wall_model import racers

ORIGIN='2027-01-02'
FILE=Path('podium-prior/history.gz')

def choices(model,base,q,ip,k):
    if not q:return {},base,None
    pools,fields,mix=model.predict(q,k[:2])
    opened=make(base,q,ip,pools,mix)[0]['open']
    return pools['joint'],opened,fields

def history():
    data=defaultdict(list)
    for d,k,b,q,_,y,ip in rows():
        assert d<ORIGIN
        data[d].append((k,b,q,y))
    wind=wind_codes(data)
    model=Follow(Courses(fetch('history.gz')))
    pending=[]
    compare=defaultdict(list)
    bykey={}
    for d in sorted([*data,ORIGIN]):
        later=[]
        for when,known,frame in pending:
            if known<dawn(d):
                assert when<d
                model.observe(frame)
            else:later.append((when,known,frame))
        pending=later
        model.finish()
        if d==ORIGIN:break
        for k,b,q,y in data[d]:
            joint,alt,fields=choices(model,b,q,round(q['f']['rows'][q['line'][0]]['win'],7) if q else None,k)
            bykey[d+'/'+k]=[wind.get((d,k)),joint,alt]
            if fields and racers(y) and y.get('known'):
                w=y['w']
                pending.append((d,y['known'],[(fields[j-1][w[:j]],w[j]) for j in [1,2]]))
            if y.get('w'):compare[d==DAY].append(settle(dict(y,day=d,v=k[:2]),alt))
    assert summary(compare[False])[:2]==[3755,1783] and summary(compare[False])[5]==-621840
    assert summary(compare[True])[:2]==[143,59] and summary(compare[True])[5]==-34540
    state=[[a.n,a.beta,a.info] for a in model.fits]
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(gzip.compress(src.encode([bykey,state]),compresslevel=3,mtime=0))

def load():
    return json.loads(gzip.decompress(FILE.read_bytes()))

def resume(state):
    model=Follow(Courses(fetch('history.gz')))
    for a,(n,beta,info) in zip(model.fits,state):
        a.n,a.beta,a.info=n,beta,info
    return model

if __name__=='__main__':
    if not FILE.exists():history()
    known,state=load()
    assert len(known)==3914 and state[0][0]>=3654
    print('PRIOR',len(known),state[0][0],src.digest([known,state]))
