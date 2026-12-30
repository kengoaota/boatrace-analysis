"""Research through 2026-12-29. Diagnose equal-cost exchanges preserving the third ticket.
A pair means a two-boat exacta. A set means an unordered trio.
"""
from collections import Counter,defaultdict
from itertools import permutations
import numpy as np
from x20_trio_check import TICKET,PAYOUT,inputs,fragility
from x20_trio_history import (records,read,READ,FOLDER,BEFORE,CURRENT,describe,resample,
    change,emit,digest,settle,basket,cash)
from x20_trio_gate import choose
from x20_shadow_direction import clean,P3

KEYS='gate head2 headF next2 nextF shared weak3 order ratio'.split()
def canon(p):return ''.join(sorted(p))
def unpack(ordered,sets):
    return list(ordered),list(sets),[]
def point(e,t):
    x,y,z=t
    if e.get('trio') is None and y:raise ValueError('ungraded trio')
    a=basket(e,x,y)
    if z:
        b=settle(e,z)
        a=a[:2]+tuple(a[i]+b[i] for i in range(2,6))
    assert a[2]==100*(len(x)+len(y)+len(z))
    return a
def structure(q,s,focus,book):
    p=q[focus];keep=q[:focus]+q[focus+1:]
    tags=['samePair' if any(y[:2]==p[:2] for y in keep) else 'soloPair',
        'sameSet' if any(canon(y)==canon(p) for y in keep+s) else 'soloSet',
        'one' if len(q+s)==1 else 'multi']
    if not book:return tags+['unknown'],None
    pairs=sorted(t for t in book if t[:2]==p[:2])
    sets=sorted(t for t in book if canon(p)==canon(t))
    prob=lambda keys:(1/book[p])/sum(1/book[t] for t in keys)
    lead=prob(pairs);order=prob(sets)
    tags.extend(['weak' if lead<.25 else 'strong','undervaluedOrder' if order<1/6 else 'mainOrder',
      'short' if book[p]<15 else 'mid' if book[p]<30 else 'long' if book[p]<100 else 'tail',
      'fav3' if book[p]==min(book[y] for y in pairs) else 'notFav3',
      'favOrder' if book[p]==min(book[y] for y in sets) else 'notFavOrder'])
    return tags,(lead,order)
def replace(q,s,i,kind):
    if kind=='F' and canon(q[i]) in s:return unpack(q,s)
    return (q[:i]+q[i+1:],s+[canon(q[i])],[]) if kind=='F' else (q[:i]+q[i+1:],s,[q[i][:2]])
def plan(p,obs):
    isAlert=p['flag']=='alert';book=clean(obs['od3'],P3)
    t=p['t']
    m=choose(t,book)[0] if isAlert else 'protect'
    q,s,other=unpack(*t[m])
    # Focus on the second ordered ticket on alerts (first if the original was exchanged).
    # On all other days, profile the principal and the second independently.
    a={'gate':(q,s,other)};details={}
    focus=[('next',len(q)-2)] if isAlert else [('head',0)]+([('next',1)] if len(q)>=2 else [])
    for name,i in focus:
        assert i>=0 and (not isAlert or q[i]==t['paired'][0][1])
        tags,prob=structure(q,s,i,book)
        details[name]=[q[i],tags]
        for code in ('2','F'):a[name+code]=replace(q,s,i,code)
    i=focus[0][1];tags,prob=structure(q,s,i,book)
    rules={}
    if 'samePair' in tags:rules['shared']='2'
    elif 'sameSet' in tags:rules['shared']='F'
    if prob:
        lead,order=prob
        if lead<.25:rules['weak3']='2'
        if order<1/6:rules['order']='F'
        if min(lead*4,order*6)<1:rules['ratio']='2' if lead*4<=order*6 else 'F'
    a.update({k:replace(q,s,i,b) for k,b in rules.items()})
    for label in KEYS:a.setdefault(label,a['gate'])
    for x,y,z in a.values():
        assert len(x)+len(y)+len(z)==len(q)+len(s) and len(set(y))==len(y)
        if isAlert:assert q[-1] in x
    return dict(bets=a,detail=details)
def freeze(fn=plan):
    info=READ(FOLDER/'meta.json')
    assert info['prediction']==TICKET and info['settlement']==PAYOUT
    tickets=read('tickets')
    assert digest(tickets)==TICKET
    data=inputs()
    proposals={};audit={}
    for p in tickets:
        day=p['day'];key=day,p['k']
        r=data[key];o=r['windows'][str(p['minute'])]
        assert o['decision']==p['decision']==r['cut']-p['minute']*60
        assert p['minute']==8 or not (r['windows']['8']['pairs'] and r['windows']['8']['t'])
        proposals[key]=fn(p,o)
    for d in sorted(info['dayCounts']):
        audit[d]=digest([[k[1],proposals[k]] for k in sorted(proposals) if k[0]==d])
    emit('proposal',audit)
    z=records()
    assert len(z)==len(tickets)
    for e in z:
        a=proposals[e['day'],e['k']]
        e['choices']=a['bets'];e['info']=a['detail']
        for m,u in a['bets'].items():e['cash'][m]=point(e,u)
    assert describe([cash(e,'gate') for e in z])==[2868,410,14.3,420300,605620,185320,144.09,128.53,21,4900,137.06,123.45,112.64]
    return z
def groups(z):
    return dict(all=z,current=[e for e in z if e['src']==CURRENT],dual=[e for e in z if e['dual']],
        early=[e for e in z if e['day']<BEFORE],late=[e for e in z if e['day']>=BEFORE],
        d29=[e for e in z if e['day']=='2026-12-29'],alert=[e for e in z if e['alert']],
        normal=[e for e in z if e['flag']=='below_floor'],noOdds=[e for e in z if e['flag']=='missing_odds'],
        noRefund=[e for e in z if not e['refund']],T8=[e for e in z if e['minute']==8])
def compare(z,ms):
    return {m:dict(scores=describe([cash(e,m) for e in z]),delta=change(z,m,'gate'),
        changed=sum(e['choices'][m]!=e['choices']['gate'] for e in z)) for m in ms}
def main():
    z=freeze()
    for tag,g in groups(z).items():
        emit('cost_'+tag,compare(g,KEYS))
    for tag,g in [(k,v) for k,v in groups(z).items() if k in ('all','current','dual','d29','late','early')]:
        sub=defaultdict(list)
        for e in g:
            for label,(p,flags) in e['info'].items():
                role='alert' if e['alert'] else label
                for f in ['all']+flags:sub[role+'_'+f].append((e,p,label))
        for pos in ('alert','head','next'):
            r={}
            for name,items in sub.items():
                if not name.startswith(pos+'_'):continue
                h=[e for e,p,k in items]
                k=items[0][2]
                detail=[]
                for e,p,t in items:
                    one=settle(e,[p]);two=settle(e,[p[:2]]);three=basket(e,[],[p])
                    detail.append([int(one[4]>0),one[3]-100,int(two[4]>0),two[3]-100,int(three[4]>0),three[3]-100])
                r[name]=[len(h),*[sum(col) for col in zip(*detail)],*[change(h,k+j,'gate')[5] for j in ('2','F')]]
            emit('exchange_'+tag+'_'+pos,r)
    for tag,g in [('all',z),('current',groups(z)['current'])]:
        resample(g,KEYS,False,'gate',tag)
    emit('complete',True)
if __name__=='__main__':main()
