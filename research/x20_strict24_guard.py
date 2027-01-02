"""Examine marginal returns, keep all base orders, and use only the two-anchor space."""
from collections import Counter,defaultdict
from random import Random
from math import sqrt
import x20_strict24 as frozen
from x20_replay_cash import settle
from x20_boxjoin_tail import metrics

original=frozen.proposals
# Before comparing results, specify a small selection pool and a capped-payoff objective.
POOL='floor cap1 cap2 cap3 mid under150 split byHead byThird byPair corePlus'.split()

def subsets(p,b,z,new,old):
    prev=original(p,b,z,new,old)
    base=prev['floor']
    full=prev['full']
    extras=[t for t in prev['corePlus'] if t not in base]
    odds=lambda t:z[t][1]
    assert all(odds(t)>=50 and t[2] in new for t in extras)
    assert all(set(p)<=set(t) for t in full) and len(full)==24
    def distinct(key):
        ans={}
        for t in extras:ans.setdefault(key(t),t)
        return list(ans.values())
    options={'floor':[],'corePlus':extras}
    for i in range(1,6):options['cap'+str(i)]=extras[:i]
    for limit in (100,150,200):
        options['mid' if limit==100 else 'under'+str(limit)]=[t for t in extras if odds(t)<limit]
    high=[t for t in extras if odds(t)>=100]
    options['high']=high
    options['split']=options['mid'][:1]+high[:1]
    options['byHead']=distinct(lambda t:t[0])
    options['byThird']=distinct(lambda t:t[2])
    options['byPair']=distinct(lambda t:t[:2])
    options['byGroup']=distinct(lambda t:tuple(sorted(t)))
    options['reverse']=[t for t in extras if t[:2]==p[::-1]]
    options['outsider']=[t for t in extras if t[0] not in p]
    options['anchor']=[t for t in extras if t[0] in p]
    options['agreement']=[t for t in extras if t[2] in old]
    options['oldConflict']=[t for t in extras if old and t[2] not in old]
    options['near2']=sorted(extras,key=lambda t:(odds(t),t))[:2]
    options['prob2']=sorted(extras,key=lambda t:(-z[t][0],t))[:2]
    options['rankEV2']=sorted(extras,key=lambda t:(-z[t][0]*min(150,odds(t))*z[t][2]*z[t][3],t))[:2]
    out={m:base+add for m,add in options.items()}
    for m,ts in out.items():
        assert 3<=len(ts)<=12 and len(ts)==len(set(ts))
        assert set(base)<=set(ts)<=set(prev['corePlus'])<=set(full)
    # Reference methods retained strictly for upstream coverage accounting.
    out['uncapped']=prev['uncapped']
    return out

def report(rs,base):
    changes=[(r,q) for r,q in zip(rs,base) if r[2]!=q[2]]
    assert all(r[:2]==q[:2] and r[2]>=q[2] and (not q[4] or r[4]==q[4]) for r,q in zip(rs,base))
    stake=sum(r[2]-q[2] for r,q in changes)
    ret=sum(r[3]-q[3] for r,q in changes)
    extra=[r[4] for r,q in changes if r[4] and not q[4]]
    refunds=sum(r[5]-q[5] for r,q in changes)
    assert ret==refunds+sum(extra)
    largest=max(extra,default=0)
    top3=sum(sorted(extra,reverse=True)[:3])
    days=Counter()
    for r,q in changes:days[r[0]]+=r[3]-q[3]-r[2]+q[2]
    return [len(changes),stake,ret,ret-stake,len(extra),sum(x>=5000 for x in extra),
            sum(x>=10000 for x in extra),refunds,largest,ret-stake-largest,ret-stake-top3,
            ret-stake-max(days.values(),default=0),sum(x>0 for x in days.values()),sum(x<0 for x in days.values()),
            sum(min(x,10000) for x in extra)+refunds-stake,
            round(100*ret/stake,2) if stake else 0]

def choose(g):
    costs={m:report(g[m],g['floor']) for m in POOL}
    # Prefer higher marginal profit after setting a 10k payout ceiling, then lower exposure.
    return max(POOL,key=lambda m:(costs[m][14],-costs[m][1]))

def evaluate():
    frozen.proposals=subsets
    tickets,answers=frozen.prepare()
    days=sorted({d for d,k,p,live,new,old,plans in tickets if new})
    assert len(days)==6
    buckets=defaultdict(lambda:defaultdict(list))
    freq=defaultdict(Counter)
    decision=None
    print('ACTIVE',days)
    for d,k,p,live,new,old,plans in sorted(tickets,key=lambda a:a[:2]):
        if d>=days[3] and decision is None:
            decision=choose(buckets['train'])
            print('LOCKED',decision,days[3],flush=True)
        base=plans['floor']
        y=dict(answers[d,k])
        tags=['all','saved' if live else 'replay','V'+k[:2]]
        if new:
            tags+=['active','D'+d,'train' if d<days[3] else 'test']
        else:tags+=['missing']
        if plans['corePlus']!=base:tags+=['eligible']
        for m,ts in plans.items():
            if m=='uncapped':continue
            r=settle(y,ts)
            if m=='corePlus' and r[4] and y['w'] not in base:
                print('ADDED',d,k,int(live),p,y['w'],r[4],ts.index(y['w'])-len(base)+1)
            freq[m][len(ts)]+=1
            for label in tags:buckets[label][m].append(r)
    g=buckets['all']
    assert metrics(g['floor'])[:6]==[4071,6.01,1589,39.03,79.97,-489610]
    assert metrics(g['corePlus'])[:6]==[4071,6.72,1616,39.7,89.57,-285360]
    for label,methods in sorted(buckets.items()):
        for m,rs in methods.items():
            if label.startswith('V'):
                print('SITE',label,m,*metrics(rs))
            else:
                print('TEST',label,m,*frozen.robust(rs))
                print('ADD',label,m,*report(rs,methods['floor']))
    for m,r in g.items():
        print('N',m,dict(sorted(freq[m].items())))
        # Paired date bootstrap for differences in aggregate recovery rates.
        for other in ('floor','corePlus'):
            daily=defaultdict(lambda:[0,0,0,0])
            for a,b in zip(r,g[other]):
                row=daily[a[0]]
                row[0]+=a[2];row[1]+=a[3];row[2]+=b[2];row[3]+=b[3]
            rng=Random(20270103)
            arr=list(daily.values());samples=[]
            for i in range(2000):
                sa,ga,sb,gb=map(sum,zip(*rng.choices(arr,k=len(arr))))
                samples.append(round(100*(ga/sa-gb/sb),2))
            samples.sort()
            print('CI',m,other,samples[49],samples[1949])
    print('PASS',len(tickets),len(g),len([t for t in buckets if t.startswith('V')]),decision)
if __name__=='__main__':evaluate()
