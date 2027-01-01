"""Predict a single runner, then grade the full scenario. Do not change the eight tickets."""
from collections import Counter
from x20_turn_model import E

VERSION='scenario-runner-v1'

def runner(plan,attack,dist):
    if plan['move']==E:
        support=Counter()
        for order,p in sorted(dist.items()):
            if order[0]==plan['boat']:support[order[1]]+=p
        second=max(support,key=support.get)
    else:
        assert (plan['boat'],plan['move'])==(attack['boat'],attack['move'])
        second=attack['follow']
    assert second in list('123456') and second!=plan['boat']
    return {'version':VERSION,'boat':second}

def complete(plan,second,win,style):
    return plan['boat']+second['boat']==win[:2] and plan['move']==style
