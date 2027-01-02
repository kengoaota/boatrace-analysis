"""Order subsets of the immutable 24-permutation population. No production writes."""
from collections import Counter,defaultdict
from itertools import permutations,chain
from math import sqrt
from random import Random
from x20_box_input import read,rows,current,src,scenario,runner
from x20_replay_cash import settle,summary

def order(p,dist,book):
    a,b=p
    labels='ABX AXB BAX BXA XAB XBA'.split()
    group={k:[k.translate(str.maketrans('ABX',p+c)) for c in '123456' if c not in p] for k in labels}
    all24=sorted(sum(group.values(),[]))
    assert len(set(all24))==24 and all(len(set(t))==3 and set(p)<=set(t) for t in all24)
    if book:assert len(book)==120 and min(book.values())>=1
    rank=lambda score:sorted(all24,key=lambda t:(-score[t],t))
    score={t:dist[t] for t in all24}
    assert min(score.values())>=0 and sum(score.values())>0
    odds={t:1/book[t] for t in all24} if book else score
    mix={t:sqrt(score[t]*odds[t]) for t in all24}
    pure,market,blend=map(rank,[score,odds,mix])
    # Mild odds weighting, versus sorting purely by probability or public support.
    value=rank({t:score[t]*book[t]**.5 for t in all24}) if book else pure
    by={k:sorted(v,key=lambda t:(-mix[t],t)) for k,v in group.items()}
    alt=[t for i in range(4) for k in labels[:3] for t in [by[k][i]]]+sum((by[k] for k in labels[3:]),[])
    out={}
    for name,seq in [('P',pure),('O',market),('M',blend),('V',value),('S',alt)]:
        assert sorted(seq)==all24
        for j in range(1,25) if name in ('P','M') else (3,4,5,6,8,10,12):
            out[name+str(j)]=seq[:j]
    for j in (4,5,6,8,10,12):
        # Avoid pre-race sub-cost estimates when prices exist. Final payout may move.
        out['G'+str(j)]=sorted(blend,key=lambda t:book[t]<j)[:j] if book else blend[:j]
    for n in [50,60,70,80]:
        cum=0
        for i,t in enumerate(blend,1):
            cum+=mix[t]
            if cum>=n*.01*sum(mix.values()):break
        out['C'+str(n)]=blend[:max(3,min(i,12))]
    out['straight']=by['ABX']
    out['front']=by['ABX']+by['AXB']
    out['reverse']=by['ABX']+by['BAX']
    out['front12']=by['ABX']+by['AXB']+by['BAX']
    out['fourplus']=by['ABX']+[next(t for t in blend if t not in by['ABX'])]
    out['fourtwo']=by['ABX']+by['AXB'][:2]
    # Same procedure as mixed weighting, but restrict to two third boats.
    third={c:sum(mix[t] for t in blend if c in t) for c in '123456' if c not in p}
    top=sorted(third,key=lambda c:(-third[c],c))
    for n in (1,2):out['box'+str(6*n)]=[t for t in blend if any(c in t for c in top[:n])]
    # Reconstruct the same ranking without looking at any result.
    return out

def lock(data):
    fixed={}
    for d,k,b,q,_,y,_ in chain(rows(),current()):
        if (d,k) not in data:continue
        e=data[d,k]
        plan=scenario(q['f'],q['a'])
        assert plan['boat']+runner(plan,q['a'],q['dist'])['boat']==e['pair']
        assert b==e['b'] and y['w']==e['y']['w']
        book=q['x'].get('book') or {}
        out=order(e['pair'],q['dist'],book)
        common=[t for t in b if t in out['M24']]
        out['overlap']=common or out['M1']
        pref=common+[t for t in out['M24'] if t not in common]
        for n in (4,5,6,8):out['prior'+str(n)]=pref[:n]
        # Direct manual screen. If nothing overlaps keep ABX (all four)
        # and apply the same cap. No ranking by realised popularity.
        for n in (3,4,5,6,7,8):
            pool=common or out['straight']
            out['manual'+str(n)]=(common or sorted(pool))[:n]
            out['cheap'+str(n)]=(sorted(pool,key=lambda t:(book[t],t)) if book else common or sorted(pool))[:n]
            out['fair'+str(n)]=(sorted(pool,key=lambda t:out['V8'].index(t) if t in out['V8'] else 8) if common else sorted(pool))[:n]
        out['base']=b
        fixed[d,k]=(out,bool(book),len(common))
    assert set(fixed)==set(data)
    print('LOCKED',len(fixed),src.digest([(key,rec) for key,rec in sorted(fixed.items())]),flush=True)
    return fixed

def evaluate(data,fixed):
    groups=defaultdict(list)
    winners=defaultdict(dict)
    example=None
    for key,(out,hasbook,cnt) in fixed.items():
        d,k=key
        e=data[key]
        y=dict(e['y'],day=d,v=k[:2])
        r={m:settle(y,t) for m,t in out.items()}
        target=r['M24'][4]>0
        for m,a in r.items():
            if m!='base':assert not a[4] or target
        tags=['all','early' if d<'2026-12-25' else 'late' if d<'2027' else 'jan','quotes' if hasbook else 'noquotes']
        tags.append('count'+str(cnt))
        if e['live']:tags.append('live')
        if e['old']:tags.append('same' if e['pair'][1]==e['old'] else 'diff')
        x=e['x']
        if 'X20' in x and 'pairs' in x:
            tags.append('x')
            if e['pair'][1]==e['old']==x['X20'][0][1]==x['pairs'][0][1]:
                tags+=['same4','jan4' if d>='2027' else 'dec4','saved4' if e['live'] else 'replay4','fourcount'+str(cnt)]
            if e['pair'][1]==e['old'] and e['pair'] in set(x['X20'])&set(x['pairs']):tags.append('both')
        for g in tags:groups[g].append(r)
        if e['live'] and e['pair']=='12' and hasbook and not example:
            example=(key,out['P8'],out['O8'],out['M12'],out['S6'],out['C70'],e['b'])
    print('DEMO',example)
    print('OVERLAP',Counter(v[2] for v in fixed.values()))
    for g,z in groups.items():
        full=summary([a['M24'] for a in z])
        if g=='all':assert full[:6]==[4001,2265,56.61,9602400,6735500,-2866900]
        for m in z[0]:
            if m not in 'M24 overlap base'.split() and not m.startswith(('manual','cheap','fair')):continue
            v=[a[m] for a in z]
            b=summary(v)
            profit=sum(i[3]>i[2] for i in v)
            net=Counter()
            for i in v:net[i[0]]+=i[3]-i[2]
            pct=lambda n,d:round(100*n/d,2) if d else None
            print('CUT',g,m,*b,profit,pct(profit,len(z)),pct(b[1],full[1]) if m!='base' else '-',
                round(b[3]/100/len(z),2),sum(t>0 for t in net.values()),pct(b[4]-max(a[4] for a in v),b[3]))
    for m in ['manual5','manual6','manual8','cheap5','fair5']:
        print('BUDGET',m,sorted(Counter(a[m][2]//100 for a in groups['all']).items()))
        for c in (['M24','base','manual8']):
            days=defaultdict(lambda:[0]*7)
            for a in groups['all']:
                s,h=a[m],a[c]
                v=days[s[0]]
                for i,n in enumerate((1,int(s[4]>0)-int(h[4]>0),int(s[3]>s[2])-int(h[3]>h[2]),s[2],s[3],h[2],h[3])):v[i]+=n
            def diff(rs):
                n,i,j,p,r,b,u=map(sum,zip(*rs))
                return [i/n,j/n,r/p-u/b]
            rng=Random(20270102)
            vals=list(days.values())
            runs=[diff(rng.choices(vals,k=len(vals))) for _ in range(2000)]
            print('GAP',m,c,*[round(100*t,2) for i in range(3) for t in (diff(vals)[i],sorted(a[i] for a in runs)[50],sorted(a[i] for a in runs)[1949])])
    print('PASS',len(data))

if __name__=='__main__':
    raw=read()
    assert src.digest(raw)=='689ed2904bc4ca8d1f793f6730b832a7aa000faccb9b918d841cb58da5452111'
    data={(e['d'],e['k']):e for e in raw}
    evaluate(data,lock(data))
