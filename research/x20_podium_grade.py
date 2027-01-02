"""Only settlement and aggregate checks. No fit or prediction calls here."""
from collections import Counter,defaultdict
from random import Random
from x20_replay_cash import settle,summary
from x20_flow_eval import pair
from x20_podium_model import ALERT
from x20_wall_model import racers

def avg(seq):
    return sum(seq)/len(seq) if seq else 0

def auc(p,y):
    seen=wins=0
    cells=defaultdict(Counter)
    for score,target in zip(p,y):cells[score][target]+=1
    for score,z in sorted(cells.items()):
        wins+=z[1]*(seen+z[0]*.5)
        seen+=z[0]
    n=seen*sum(y)
    return round(wins/n,5) if n else None

def metrics(data):
    target=[int(out['inside'] not in y['w']) for d,k,out,y in data]
    stat={}
    for label in ('raw','joint','rider','full'):
        p=[out['risks'][label] for d,k,out,y in data]
        z=sum(v>=ALERT for v in p)
        tp=sum(r and v>=ALERT for r,v in zip(target,p))
        loss=[(v-r)**2 for v,r in zip(p,target)]
        stat[label]=dict(n=len(p),events=sum(target),alerts=z,tp=tp,fp=z-tp,miss=sum(target)-tp,
               brier=round(avg(loss),6),auc=auc(p,target),expected=round(sum(p),2))
    return stat

def report(name,bag,verbose=False):
    if not bag:return
    bets=defaultdict(list)
    changes=Counter()
    for d,k,out,y in bag:
        for method,ts in out['tickets'].items():
            r=settle(dict(y,day=d,v=k[:2]),ts)
            bets[method].append(r)
            changes[method]+=ts!=out['tickets']['base']
    b=bets['base']
    for method,rs in bets.items():
        if not verbose and method=='joint':continue
        v=summary(rs)
        print('BETS',name,method,changes[method],v[0],v[1],v[2],v[5],v[6],v[7],
              sum(r[3]>r[2] for r in rs),*pair(rs,b))
    data=[t for t in bag if t[2].get('inside') and racers(t[3]) and t[3].get('style')]
    if not data:return
    for label,stat in metrics(data).items():
        if not verbose and label not in ('joint','full'):continue
        print('OUT',name,label,*stat.values())
    truth=lambda o,y:o['inside'] not in y['w']
    print('SCOPE',name,len(data),sum(o['inside']!='1' for _,_,o,y in data),sum('1' not in y['w'] for _,_,o,y in data),
          sum(o['wind'] is not None for _,_,o,y in data),sum(o['seen']>=8 for _,_,o,y in data),
          sum(truth(o,y) and all(o['inside'] in t for t in o['tickets']['base']) for _,_,o,y in data))
    for head in ['base','fixed','center']:
        orig=[];proposed=[];loss=[]
        for d,k,out,y in data:
            w=y['w'][0]
            orig.append(out['head']['base']==w)
            proposed.append(out['head'][head]==w)
            loss.append(sum((p-int(a==w))**2 for a,p in out['probs'][head].items()))
        print('HEAD',name,head,len(data),sum(proposed),sum(o['head'][head]!=o['head']['base'] for _,_,o,_ in data),
              sum(t and not b for b,t in zip(orig,proposed)),sum(b and not t for b,t in zip(orig,proposed)),round(avg(loss),6))
    if verbose:
        for left,right in [(0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,1.01)]:
            part=[(o['risks']['full'],truth(o,y)) for _,_,o,y in data if left<=o['risks']['full']<right]
            if part:print('BAND',name,left,len(part),sum(r for p,r in part),round(sum(p for p,r in part),2))
    if name=='dec':
        assert summary(b)[:2]==[3755,1781] and len(data)==3654
        assert sum(o['head']['fixed']==y['w'][0] for _,_,o,y in data)==2190
        for m,rs in bets.items():
            days=defaultdict(lambda:[0,0,0])
            for a,base in zip(rs,b):
                v=days[a[0]]
                v[0]+=a[3]-base[3]
                v[1]+=(a[4]>0)-(base[4]>0)
                v[2]+=1
            if m!='base':interval('YEN',m,days)
        for m in ('joint','raw'):
            shifts=defaultdict(lambda:[0,0,0])
            for d,k,o,y in data:
                v=shifts[d];t=truth(o,y)
                p=o['risks']
                v[0]+=(p['full']-t)**2-(p[m]-t)**2
                v[1]+=(p['full']>=ALERT and t)-(p[m]>=ALERT and t)
                v[2]+=1
            interval('Brier',m,shifts)
        for v in sorted(set(k[:2] for d,k,o,y in bag)):
            vs=[r for r in data if r[1].startswith(v+'-')]
            z=metrics(vs)['full']
            vrs=[[r for r in bets[m] if r[1]==v] for m in ('base','open','full')]
            print('VENUE',v,len(vrs[0]),z['n'],z['events'],z['alerts'],z['tp'],
                  *[sum(o['head'][m]==y['w'][0] for d,k,o,y in vs) for m in ['base','fixed','center']],
                  *[summary(r)[5] for r in vrs])
    if name=='jan1':
        assert summary(b)[:2]==[143,58]
        assert sum(o['head']['fixed']==y['w'][0] for _,_,o,y in data)==77

def interval(kind,label,days):
    r=Random(20270102)
    points=[]
    values=list(days.values())
    for j in range(5000):
        a,b,n=map(sum,zip(*r.choices(values,k=len(values))))
        points.append(a/n/(8 if kind=='YEN' else 1))
    print('INTERVAL',kind,label,*(round(sorted(points)[j],6) for j in (125,4874)))
