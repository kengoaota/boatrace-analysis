"""Exploratory: late slot replacement vs replacing the first slot, identical stake."""
from collections import Counter
from itertools import groupby
import json,gzip
from pathlib import Path
import x20_winner_diversity as lab
from x20_replay_cash import basket, settle, summary
from x20_rough_mix import metrics
from x20_forward_audit_v1 import digest
from x20_rough_forward import CURRENT
from x20_forward_loop import emit
names='paired favorite fit fitPrice cover priceCover joint jointOutside keepLong'.split()
def choose(base,book,prob,pool,third):
    q={k:base for k in names}
    if len(pool)!=1:return q
    protect=base[1:]
    options=[t for t in book if t not in protect]
    heads={p[0] for p in protect}
    rest=[p for p in options if p[0] not in heads]
    def add(m,choices,key):
        if choices:q[m]=[min(choices,key=lambda p:(-key(p),book[p],p))]+protect
    add('favorite',options,lambda t:1/book[t])
    add('fit',options,lambda t:prob[t])
    add('fitPrice',options,lambda t:prob[t]/book[t])
    add('cover',rest,lambda t:prob[t])
    add('priceCover',rest,lambda t:prob[t]/book[t])
    # Separate the podium set from the ordering and prioritize the most likely complete set.
    mass=Counter()
    for p in sorted(book):mass[''.join(sorted(p))]+=prob[p]
    for m,opts in [('joint',options),('jointOutside',rest)]:
        available=[p for p in opts if all(sorted(p)!=sorted(k) for k in protect)]
        if available:
            lead=min(available,key=lambda t:(-mass[''.join(sorted(t))],-prob[t],t))
            q[m]=[lead]+protect
    if book[base[0]]<30:q['keepLong']=q['cover']
    assert all(len(set(v))==len(v)==3 and v[1:]==protect for v in q.values())
    return q

def detail(g):
    scores=lab.compare(g)
    for m in names:
        high=[e for e in g if e['flag']=='alert' and e['pay']>=3000]
        scores[m]['highStages']=[len(high)]+[sum(any(t[:i]==e['w'][:i] for t in e['q'][m]) for e in high) for i in (1,2,3)]
        cash=[settle(e,e['q'][m]) for e in g if e['flag']=='alert']
        costs=sum(t[2] for t in cash)
        gross=sum(t[3] for t in cash)
        scores[m]['zero']=[round(100*(gross-sum(sorted((t[4] for t in cash),reverse=True)[:n]))/costs,2) if costs else None for n in (1,3,5,10)]
    return scores

def trio(z):
    lookup={}
    for d in ['2026-12-28','2026-12-29']:
        a=json.loads(Path('research/results/x20_forward_daily_'+d.replace('-','')+'.json').read_bytes())
        path=Path('forward-cache')/(d+'-'+a['live']+'-'+a['ind']+'.gz')
        assert lab.sha256(path.read_bytes()).hexdigest()==a['sha']
        for r in json.loads(gzip.decompress(path.read_bytes())):lookup[d,r['k']]=r.get('trio')
    for e in z:
        e['trio']=lookup[e['day'],e['k']]
        e['void3']=e['trio']==0
    for d,g in [('both',z)]+[(key,list(v)) for key,v in groupby(z,key=lambda e:e['day'])]:
        valid=[e for e in g if e['trio'] is not None]
        out={'n':len(g),'valid':len(valid)}
        for k in ['paired','fit','cover','joint']:
            for i in (-1,0,1,2):
                def pay(e):
                    p=e['q'][k]
                    return settle(e,p) if i<0 or e['flag']!='alert' else basket(e,p[:i]+p[i+1:],[p[i]])
                cash=[pay(e) for e in valid if e['flag']=='alert']
                assert all(t[2]==300 for t in cash)
                out[k+str(i)]=dict(alert=metrics(cash),whole=metrics([pay(e) for e in valid]))
        emit('trio_'+d,out)
def main():
    lab.make=choose
    lab.methods=names
    z=lab.replay()
    groups=dict(total=z,before28=[e for e in z if e['day']<'2026-12-28'],current=[e for e in z if e['source']==CURRENT],
        early=[e for e in z if e['day']<'2026-12-21'],late=[e for e in z if e['day']>='2026-12-21'],
        dec28=[e for e in z if e['day']=='2026-12-28'],dec29=[e for e in z if e['day']=='2026-12-29'])
    for n,g in groups.items():emit('compare_'+n,detail(g))
    trio([e for e in z if e['day']>='2026-12-28'])
    for d,g in groupby(z,key=lambda e:e['day']):
        g=list(g)
        emit('slots_'+d,dict(hash=digest(sorted([[e['k'],e['minute'],e['flag'],e['q']] for e in g])),
          net={m:summary([settle(e,e['q'][m]) for e in g if e['flag']=='alert'])[5] for m in names}))
    emit('independent_complete',True)
if __name__=='__main__':main()
