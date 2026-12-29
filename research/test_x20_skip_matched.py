"""Offline unit checks for the diagnostic controls. No prediction records are created."""
import x20_skip_matched as m
from x20_skip_control import tickets,tail
from x20_skip_signal import models,decide

def run():
    params=m.profile()
    frozen=models()
    high=dict.fromkeys(tickets(),55.)
    low=dict.fromkeys(tickets(),20.)
    assert tail({}) is None and tail({'123':99}) is None
    assert tail(dict(high,**{'123':float('nan')})) is None
    assert tail(high)==1 and tail(low)==0
    card={str(i):[5,33,'A2',31,42] for i in range(1,7)}
    unknown=decide(card,None)
    assert m.decide(card,unknown,high,frozen,params)==[None,None,None,True]
    assert m.decide(card,unknown,{},frozen,params)==[None]*4
    ready=decide(card,[0,0,0,3,2,'1R',False])
    assert m.decide(card,ready,low,frozen,params)[2:]==[False,False]
    assert m.decide(card,ready,high,frozen,params)[2:]==[True,True]
    assert m.decide(card,ready,{},frozen,params)[2:]==[None,None]
    assert all(m.decide(card,ready,q,frozen,params)[:2]==m.decide(card,ready,None,frozen,params)[:2] for q in [high,low])
    x=dict(day='D',v='V',pay=500,pay2=300,w='123',protect=['123'],pairs=['12'],refund='')
    y=dict(x,w='432');other=dict(x,v='B')
    double=dict(x,protect=['123','145'])
    flags=lambda a:[a]*4
    fixture=[(x,flags(True)),(y,flags(False)),(other,flags(True)),(double,flags(True)),(x,flags(None))]
    z=m.analyze(fixture)['weather65']
    assert z['eligible'][0]==4 and z['flagged'][0]==3
    assert z['protect']['movable']==1 and z['protect']['netChange']==-1100
    assert z['protect']['matchedMean']==-850 and z['protect']['selectionGain']==-250
    assert z['pairs']['movable']==2 and z['pairs']['netChange']==-600
    assert z['pairs']['matchedMean']==-400 and z['pairs']['selectionGain']==-200
    assert m.analyze([])['original55']['eligible']==[0,0,0]
    print('OK: missingness, market control independence, matched cost and venue, empty')
if __name__=='__main__':run()
