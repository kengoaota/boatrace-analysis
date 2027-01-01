"""Compare at equal stake across every available race. Also score the common alert separately."""
from x20_cross_input import load,racers,settle,summary,digest
from x20_cross_rules import trial
from collections import defaultdict,Counter
from math import isclose
from random import Random
from pathlib import Path
import gzip,json

def bytime(d):
    return ['jan'] if d>'2026-12-31' else ['dec','early' if d<'2026-12-19' else 'mid' if d<'2026-12-25' else 'late']

def workflow(rows,data,fn):
    # lock proposals before reading outcomes
    choices=[fn(base,q,data[d+'/'+k]) for d,k,base,q,_,_ in rows]
    print('LOCK',len(choices),digest(choices),flush=True)
    bets=defaultdict(lambda:defaultdict(list))
    errs=defaultdict(lambda:defaultdict(Counter))
    warn=defaultdict(Counter)
    for (d,k,base,q,_,y),(plans,alerts) in zip(rows,choices):
        if not y.get('w'):continue
        event=dict(y,day=d,v=k[:2])
        group=bytime(d)
        if racers(y) and y.get('style'):
            for tag in group:
                b=warn[tag]
                b['n']+=1
                for name,pair in alerts.items():b[name]+=tuple(pair)==(y['w'][0],y['style'])
        old=settle(event,base)
        for name,tickets in plans.items():
            cash=settle(event,tickets)
            assert cash[2]==old[2]==800
            for tag in group:
                bets[tag][name].append(cash)
                c=errs[tag][name]
                c['changed']+=tickets!=base
                c['add']+=cash[4]>0 and not old[4]
                c['drop']+=not cash[4] and old[4]>0
    for tag in ['dec','early','mid','late','jan']:
        print('ALERT',tag,dict(warn[tag]))
        for name,bag in bets[tag].items():
            c=errs[tag][name]
            n,h,hr,cost,paid,net,roi,trim,*_=summary(bag)
            print('BOOK',tag,name,n,h,hr,roi,trim,net,c['changed'],c['add'],c['drop'])
    for name,bag in bets['dec'].items():
        if name=='base':continue
        spread=defaultdict(Counter)
        for old,cash in zip(bets['dec']['base'],bag):
            for key in old[:2]:
                spread[key].update(n=1,margin=cash[3]-old[3],hits=int(cash[4]>0)-int(old[4]>0))
        days=[v for k,v in spread.items() if len(k)==10]
        venues=[v for k,v in spread.items() if len(k)==2]
        r=Random(20270101)
        def draw():
            s=r.choices(days,k=len(days))
            return round(100*sum(t['margin'] for t in s)/(800*sum(t['n'] for t in s)),3)
        band=sorted(draw() for _ in range(3000))
        print('BAND',name,band[74],band[2924],*(sum(a['margin']*sign>0 for a in group) for group in (days,venues) for sign in (1,-1)),
              sum(a['margin'] for a in days)-max(a['margin'] for a in days))
    return bets
if __name__=='__main__':workflow(*load(),trial)
