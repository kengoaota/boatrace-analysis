"""Check new reporting code against frozen historical studies without adding historical forecasts."""
from copy import deepcopy
from itertools import groupby
from x20_trio_history import records,emit,read,digest
from x20_trio_check import inputs
from x20_pair_budget import prepare
from x20_trio_gate import choose
from x20_stability_watch import (spread_forward,spread_batch,spread_summary,exact_summary,
    pair_forward,pair_day,robust,START,CURRENT)
from x20_spread_guard import score

def main():
    data=inputs();z=records();trials=[];out={}
    for e in z:
        p=e['t'] if e['alert'] else {}
        arm=choose(p,e['price'])[0] if p else 'paired'
        trials.append((dict(e,ref=e['t']['ref'][0],protect=e['t']['protect'][0],source=e['src']),p,arm))
    assert START=='2026-12-31'
    spread_forward(trials,lambda k,v:out.update({k:v}))
    pair_forward(list(data.values()),{k[0]:{} for k in data},lambda k,v:out.update({k:v}))
    assert not out
    v=[];hashes={}
    for d,g in groupby(trials,key=lambda t:t[0]['day']):
        local=list(g)
        before=digest([[e['k'],e['protect'],p,a] for e,p,a in local])
        h,b=spread_batch(local);hashes[d]=h;v.extend(b)
        assert before==digest([[e['k'],e['protect'],p,a] for e,p,a in local])
    assert len(v)==len(z)==2868 and len(hashes)==21
    assert spread_summary(v)['new']==[2868,416,14.5,420300,618250,197950,147.1,131.54,21,4900,115.42]
    assert spread_summary(v)['gate']==[2868,410,14.3,420300,605620,185320,144.09,128.53,21,4900,112.64]
    assert spread_summary(v)['comparison']['gate']==[6,0,12630,8430,8430,8430,320]
    assert spread_summary([e for e in v if e['source']==CURRENT])['new'][6]==156.29
    assert spread_summary([])['new'][6] is None
    a=robust(v,'gate',['ref'])
    assert a['day']['roi']==[110.55,187.88] and a['v']['roi']==[122.19,174.15]
    case=next(t for t in trials if t[2]=='fit0')
    na=dict(case[0],trio=None)
    assert not spread_batch([(na,case[1],case[2])])[1]
    assert score(dict(na,w='123',refund='6'),(['652'],[],['62']))[3:]==(200,0,200)
    emit('matchedSpreadHashes',hashes)
    # Reproduce the final historical day without that day's label inputs.
    d='2026-12-29';prep=prepare(data)
    size,h,g=pair_day(prep,data,d)
    assert exact_summary(g)['new']==[216,178,82.41,195200,195460,260,100.13,86.61,1,3800,73.65]
    assert size==2659 and exact_summary(g)['fit10'][6]==83.46
    changed={k:(r if k[0]<d else dict(r,w='123',pay=0,pay2=0,refund='')) for k,r in data.items()}
    assert pair_day(prepare(changed),changed,d)[1]==h
    assert not exact_summary([])['passBoth']
    emit('matchedMass80',dict(graded=len(g),train=size,hash=h,sameWithLabelsReplaced=True))
    emit('complete',True)
if __name__=='__main__':main()
