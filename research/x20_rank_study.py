"""Exploratory, through 2026-12-30. Final ranks never enter a market rule."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from hashlib import sha256
import json,re,unicodedata,subprocess
import numpy as np
from x20_trio_check import inputs,records,READ,FOLDER,ready,describe,digest,PINS,CURRENT,TICKET,PAYOUT,read
from x20_replay_cash import settle,refund_lanes
from x20_rank_features import rank_features,ranks,BANDS
import axis_trend_input_20261227 as feed

NOW='2026-12-30'
START='2026-12-09'
ROOT=Path('live-snapshot/live')
def emit(k,v):print('REP',k,json.dumps(v,separators=(',',':'),allow_nan=False,ensure_ascii=False))
def pct(x,n):return round(x*100/n,2) if n else None
def official(r):
    if r.get('status')!='confirmed':return None
    rows=defaultdict(list)
    for tab in r['tables']:
        for cells in tab:
            cells=[unicodedata.normalize('NFKC',str(a)).strip() for a in cells]
            if len(cells)<3 or cells[0] not in ('3連単','2連単','3連複'):continue
            if cells[1]=='不成立':continue
            t=re.sub('[^1-6]','',cells[1])
            y=re.sub('[^0-9]','',cells[2])
            rank=int(cells[3]) if len(cells)>3 and cells[3].isdigit() else None
            if y and t:rows[cells[0]].append((t,int(y),rank or None))
    if len(rows['3連単'])!=1:return None
    w,pay,rk=rows['3連単'][0]
    if len(w)!=3 or not pay:return None
    def other(kind,w):
        a=[e for e in rows[kind] if e[0]==w]
        return a[0][1:] if len(a)==1 else (None,None)
    two,pair=other('2連単',w[:2])
    trio,group=other('3連複',''.join(sorted(w)))
    return dict(w=w,pay=pay,final=rk,final2=pair,finalU=group,pay2=two,refund=refund_lanes(r))

def population():
    pool={};schedule={};audit={};missing=[]
    for i in range(9,31):
        day='2026-12-%02d'%i
        folder=ROOT/day
        schedule[day]=READ(folder/'schedule.json')['races']
        c=Counter(scheduled=len(schedule[day]))
        for key in schedule[day]:
            p=folder/'results'/(key+'.json')
            r=READ(p) if p.is_file() else {}
            x=official(r)
            if not x:
                c[r.get('status','no_result')+'-not_scored']+=1
                missing.append((day,key,r.get('status')))
                continue
            c['confirmed']+=1
            c['high']+=int(x['pay']>=3000)
            c['no3rank']+=int(not x['final'])
            pool[day,key]=dict(day=day,k=key,v=key[:2],**x)
        audit[day]=c
    emit('schedule',audit)
    emit('unsettled',missing)
    return pool,schedule

def add(e,book,exact,paired,flag,source,m,audit):
    f=rank_features(book,exact,paired)
    if f is None:
        audit['missingBook']+=1
        audit['missingHigh']+=int(e['pay']>=3000)
        if flag=='alert':audit['missingAlert']+=1
        return None
    if f['signals']['floor']!=(flag=='alert') or flag=='missing_odds':
        audit['statusConflict']+=1
        return None
    assert bool(paired)==f['signals']['floor']
    pre=ranks(f,e['w'],book,exact)
    a=f['a']
    plans=dict(f['plans'])
    for lo,hi in BANDS:plans['r'+str(lo)]=a[lo-1:hi]
    plans['r11_50']=a[10:50]
    bets={n:settle(e,q) for n,q in plans.items()}
    audit['known']+=1
    audit['T'+str(m)]+=1
    audit['knownPair']+=int(pre['pair'] is not None)
    audit['floor']+=int(flag=='alert')
    return dict(e,**pre,m=m,src=source,signals=f['signals'],headN=f['heads'],
                tie=f['cutTie'],mass=f['share'],bets=bets,
                plansHash=digest([m,plans,f['signals'],a,f['b']]),
                prefix=any(t[:2]==e['w'][:2] for t in paired),
                group=any(sorted(t)==sorted(e['w']) for t in paired),
                picked=[a.index(t)+1 for t in paired])

def prepare(pool,schedule):
    data=inputs();g=records()
    assert len(g)==2868 and digest(read('tickets'))==TICKET and digest(read('settlements'))==PAYOUT
    byday=defaultdict(Counter);out=[];reason=Counter();seen=set()
    for e in g:
        key=e['day'],e['k']
        assert key not in seen
        seen.add(key)
        c=byday[e['day']];c['saved']+=1
        s=pool.get(key)
        if not s or any(s[u]!=e[u] for u in ('w','pay','pay2','refund')):
            c['mismatch']+=1
            continue
        m=e['minute'];o=data[key]['windows'][str(m)]
        assert m in (8,5) and e['decision']==o['decision'] and ready(data[key],m)=='ready'
        if m==5:c['fallback_after_'+ready(data[key],8)]+=1
        q=e['t']['paired'][0] if e['alert'] else []
        row=add(s,o.get('od3'),o.get('od2'),q,e['flag'],e['src'],m,c)
        if row:out.append(row)
    for key in pool:
        if key[0]>=NOW or key in seen:continue
        r=data.get(key)
        why=ready(r,5) if r else 'no_archived_input'
        reason[why if why!='ready' else 'no_locked_reference']+=1
    emit('outOfArchive',reason)
    hist=Counter()
    for c in byday.values():hist.update(c)
    emit('pastCoverage',hist)
    assert hist['floor']==331 and hist['known']==2258 and not hist['mismatch']
    prod=READ(Path('locked')/NOW/'x20.json')
    assert set(prod['races'])==set(schedule[NOW]) and len(prod['races'])==192
    c=byday[NOW]
    for k,r in prod['races'].items():
        z=r['methods']['xRough3'];m=z['m'];e=pool[NOW,k]
        cut=datetime.fromisoformat(NOW+'T'+schedule[NOW][k]['deadline_jst']+':00+09:00')
        at=cut-timedelta(minutes=m)
        assert m==8 and cut.timestamp()==r['cut'] and z['live'] and at.timestamp()<=z['at']<r['cut']-120
        assert e['w']==r['win'] and (e['pay']>=3000)==z['high']
        actual=settle(e,z['p'])
        assert z['result']==[int(actual[4]>0),actual[2],actual[3]] and z['refund']==actual[5]
        c['saved']+=1
        o=feed.features7(ROOT/NOW,k,cut,at)
        q=z['p'] if z['mode']=='alert' else []
        flag={'alert':'alert','normal':'below_floor','missing':'missing_odds'}[z['mode']]
        row=add(e,o['od3'],o['od2'],q,flag,'saved',m,c)
        if not row:continue
        if not all(a==o['od3'][t] for a,t in zip(z['odds'],z['p'])):
            c['quoteMismatch']+=1
            continue
        out.append(row)
    emit('coverage',byday)
    assert c['floor']>0 and c['known']>150 and not c['quoteMismatch']
    return out

def bands(X):
    return [sum(lo<=v<=hi for v in X if v) for lo,hi in BANDS]

def dist(g,pre):
    def top(k):
        a=[x[k] for x in g if x[k]]
        return [sum(r<=5 for r in a),len(a)]
    if not pre:
        return dict(n=len(g),r=bands([x['final'] for x in g]),two=top('final2'),trio=top('finalU'),
                    head=[sum(e['w'][0]==str(k) for e in g) for k in range(1,7)])
    ranks15=[e['rank'] for e in g]
    joint=[x for x in g if x['final']]
    mid=lambda r:11<=r<=50
    return dict(n=len(g),r=bands(ranks15),two=top('pair'),
        exactTie=sum(e['pairTie'] for e in g),
        mid=[sum(11<=e['lo'] and e['hi']<=50 for e in g),sum(mid(t) for t in ranks15),
             sum(e['hi']>=11 and e['lo']<=50 for e in g)],
        transfer=[sum(mid(e['final']) and mid(e['rank']) for e in joint),
                  sum(mid(e['final']) for e in joint),sum(mid(e['rank']) for e in joint),len(joint)],
        third=[sum(e['third']==k for e in g) for k in range(1,5)],
        order=[sum(e['order']==k for e in g) for k in range(1,7)],
        headMatch=sum(e['headMatch'] for e in g))
def tiers(g,pre):
    return {k:dist([e for e in g if a<=e['pay']<b],pre)
        for k,a,b in [('low',0,3000),('middle',3000,10000),('large',10000,10**10),('up',3000,10**10)]}

def rate(z):
    n=len(z);h=sum(e['pay']>=3000 for e in z);l=sum(e['pay']>=10000 for e in z)
    return [n,h,pct(h,n),l,pct(l,n)]
def signals(g):
    return dict(all=rate(g),**{k:rate([x for x in g if x['signals'][k]]) for k in g[0]['signals']},
        byShare=[rate([x for x in g if l<x['mass']<=u]) for l,u in [(0,.3),(.3,.35),(.35,.4),(.4,.45),(.45,.50),(.50,1)]],
        byHeads=[rate([x for x in g if x['headN']==n]) for n in range(1,7)],
        tie=sum(x['tie'] for x in g))

def tickets(g):
    if not g:return {}
    keys=[k for k in g[0]['bets'] if all(k in t['bets'] for t in g)]
    return {k:describe([t['bets'][k] for t in g]) for k in keys}

def alerts(g):
    a=[e for e in g if e['signals']['floor']]
    def parts(X):
        return [len(X),sum(e['bets']['paired'][4]>0 for e in X),sum(e['prefix'] for e in X),
                sum(e['group'] for e in X),sum(e['group'] and e['prefix'] for e in X)]
    return dict(tickets=tickets(a),all=parts(a),high=parts([e for e in a if e['pay']>=3000]),
            mid=parts([e for e in a if 3000<=e['pay']<10000]),large=parts([e for e in a if e['pay']>=10000]),
            picked=bands([r for e in a for r in e['picked']]),
            winners=bands([e['rank'] for e in a if e['pay']>=3000]),
            winnersAll=bands([e['rank'] for e in a]))
def bootstrap(g):
    rng=np.random.default_rng(20261230)
    def ci(a):return np.round(np.percentile(a,[2.5,97.5]),2).tolist() if len(a) else None
    def risk(x):
        n,h=x.T
        return h/np.where(n>0,n,np.nan)*100
    for field in ('day','v'):
        labs=sorted({e[field] for e in g});n=len(labs)
        x=rng.integers(n,size=(20000,n)) if field=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(x==i).sum(1) for i in range(n)])
        chunks=[[e for e in g if e[field]==lab] for lab in labs]
        out={}
        def ratio(k):
            return weights@np.array([rate([e for e in z if k=='all' or e['signals'][k]])[:2] for z in chunks])
        for k in ('floor','thin','wide','noDominant','lowOne','additional','both','either'):
            a=ratio(k)
            base=ratio('floor' if k=='additional' else 'all')
            if k=='additional':base=ratio('all')-base
            left=risk(a)
            right=risk(base-a)
            dx=left-right
            out[k]=dict(precision=ci(left[np.isfinite(left)]),lift=ci(dx[np.isfinite(dx)]))
        def cash(k):
            return np.array([[sum(e['bets'][k][i] for e in z if e['signals']['floor']) for i in (2,3)] for z in chunks])
        ref=cash('paired')
        for k in ('paired','order','third','mid','set3','top3','rank11','rank21','rank31','r11_50'):
            a=cash(k)
            bet,paid=(weights@a).T
            delta=(a[:,1]-a[:,0])-(ref[:,1]-ref[:,0])
            net=a[:,1]-a[:,0]
            out[k]=dict(roi=ci(100*paid[bet>0]/bet[bet>0]),diff=ci(weights@delta) if k!='r11_50' else None,
                omit=int(net.sum()-net.max()),groups=len(labs),gains=int((delta>0).sum()),losses=int((delta<0).sum()))
        emit('interval_'+field,out)

def report():
    pool,sched=population()
    z=prepare(pool,sched)
    old=[e for e in z if e['day']<NOW];new=[e for e in z if e['day']==NOW]
    assert len(z)==len(set((e['day'],e['k']) for e in z))
    meta=dict(pins=PINS,tickets=TICKET,settlements=PAYOUT,
              live=subprocess.check_output(['git','-C','live-snapshot','rev-parse','HEAD'],text=True).strip(),
              saved=subprocess.check_output(['git','-C','locked','rev-parse','HEAD'],text=True).strip())
    emit('meta',meta)
    for name,g in [('past',[x for x in pool.values() if x['day']<NOW]),('today',[x for x in pool.values() if x['day']==NOW])]:
        emit('final_'+name,tiers(g,False))
    for name,g in [('past',old),('today',new),('early',[e for e in old if e['day']<'2026-12-28']),
                   ('last2',[e for e in old if e['day']>='2026-12-28']),('current',[e for e in old if e['src']==CURRENT])]:
        if not g:continue
        emit('pre_'+name,tiers(g,True))
        emit('signals_'+name,signals(g))
        emit('alert_'+name,alerts(g))
        emit('all_'+name,tickets(g))
    bootstrap(old)
    def brief(g):
        a=[e for e in g if e['signals']['floor']]
        return dict(n=rate(g),floor=rate(a),thin=rate([e for e in g if e['signals']['thin']]),
            add=rate([e for e in g if e['signals']['additional']]),
            highRanks=bands([e['rank'] for e in g if e['pay']>=3000]),
            cash={k:describe([e['bets'][k] for e in a])[:7] for k in ('paired','order','third','mid','set3')})
    for day in sorted(sched):
        allrows=sorted([e for e in pool.values() if e['day']==day],key=lambda e:e['k'])
        data=sorted([e for e in z if e['day']==day],key=lambda e:e['k'])
        emit('day_'+day,dict(brief(data),marketsHash=digest([(e['k'],e['plansHash']) for e in data]),
             outcomeHash=digest(allrows),finalHigh=dist([x for x in allrows if x['pay']>=3000],False)))
    for v in sorted(set(e['v'] for e in old)):emit('venue_'+v,brief([e for e in old if e['v']==v]))
    emit('complete',True)
if __name__=='__main__':report()
