"""Research only, pinned Dec 1-27. Keep the T-8 tickets, fill only gaps at T-5.
Candidates cannot see finish or payout. The replay's daily weights are unchanged.
"""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
import numpy as np
import x20_windows_20261228 as w
from x20_windows_20261228 import summary, settle, score, emit, order

OLD = w.choose_challengers
FIRST = 'model sameThird samePair favorite edge consensus runner'.split()
CAPS = 'cap1 cap2 vote3 onlyStrong venueCap venuePlain'.split()
EX = 'pairs flip trained2 book5 blend5 value5'.split()
LATE = '2026-12-24'

def enrich(obs, kind, pred, d):
    OLD(obs,kind,pred,d)
    # All features come from the pre-decision snapshot. No settlement is available here.
    if not (d.get('base') or d.get('pairs')):return
    two,three=pred[1],pred[2]
    o2,o3=obs['od2'],obs['od3']
    if d['pairs']:
        lead=d['trained2']
        d['book5']=sorted(o2,key=lambda p:(o2[p],p))[:5] if o2 else lead
        d['blend5']=sorted(two,key=lambda p:(-two[p]/o2[p],p))[:5] if o2 else lead
        d['value5']=sorted(order(two)[:10],key=lambda p:(-two[p]*o2[p]**0.5,p))[:5] if o2 else lead
    if not d.get('base'):return
    ref=d.get('conditional') or d['base']
    d['ref']=ref
    # Store only the separate study's pre-decision inputs. Never feed them to selection.
    from x20_prefix_followup import capture
    second_scores=capture(obs,three,ref)
    if second_scores is not None:d['secondStudyScores']=second_scores
    if second_scores is not None and o3 and len(o3)==120 and all(isinstance(v,(int,float)) and v>=15 for v in o3.values()):
        if obs['decision']>=datetime.fromisoformat('2026-12-31T00:00:00+09:00').timestamp():
            d['podiumProb']=dict(three)
    first,rest=ref[0],ref[1:]
    ranked=[p for p in order(three) if p not in rest]
    model=ranked[0]
    hist=d.get('history',False)
    def match(s):return next(p for p in ranked if s(p))
    # Keep the other slots intact. A missing price leads to the original first pick.
    proposed={
        'model':model,
        'sameThird':match(lambda p:p[2]==d['third']),
        'samePair':match(lambda p:p[:2]==first[:2]),
        'favorite':min(ranked,key=lambda p:(o3[p],p)) if o3 else first,
        'edge':max(ranked[:5],key=lambda p:three[p]*o3[p]**0.5) if o3 else first,
        'consensus':max(ranked,key=lambda p:three[p]/o3[p]) if o3 else first,
        'runner':ranked[1] if hist else first,
    }
    for name,p in proposed.items():
        d[name]=[p]+rest
        assert len(set(d[name]))==len(ref) and d[name][1:]==rest
    assert not hist or d['model']==ref
    d['cap1']=ref[:1];d['cap2']=ref[:2]
    d['vote3']=ref[:1] if hist and d['vote']<3 else ref
    d['onlyStrong']=ref[:1] if not hist else ref
    d['bucket']='history' if hist else 'early'
    for i in range(3):d['slot'+str(i+1)]=ref[i:i+1]
    d['source']=obs['mode']
    d['hasPrice']=bool(o3)

def venue_plan(z):
    # 20 observations / slot / venue, only earlier days with known settlement.
    # No day or venue is skipped. Keep original tickets during warmup.
    pending=[];h=defaultdict(list)
    for day,grp in groupby(z,key=lambda e:e['day']):
        at=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        future=[]
        for e in pending:
            if not e['settled'] or e['settled']>at:
                future.append(e);continue
            for i,p in enumerate(e['ref'][1:],1):
                h[e['v'],i].append(e['pay'] if p==e['w'] else 0)
        pending=future
        for e in grp:
            for tag,cap in [('venueCap',5000),('venuePlain',None)]:
                keep=e['ref'][:1]
                for i,p in enumerate(e['ref'][1:],1):
                    hist=h[e['v'],i]
                    if len(hist)<20 or sum(min(a,cap) if cap else a for a in hist)>=100*len(hist):
                        keep.append(p)
                e[tag]=keep
            pending.append(e)

def stats(z,name):
    change=[e for e in z if e['ref']!=e[name]]
    old=score(change,'ref')['ref'];new=score(change,name)[name]
    days=sorted({e['day'] for e in z})
    diff=[]
    for day in days:
        m=score([e for e in z if e['day']==day],'ref '+name)
        diff.append(m[name][5]-m['ref'][5])
    gains=sum(e['w'] in e[name] and e['w'] not in e['ref'] for e in change)
    lost=sum(e['w'] not in e[name] and e['w'] in e['ref'] for e in change)
    assert new[1]-old[1]==gains-lost
    return dict(changed=len(change),gained=gains,lost=lost,delta=new[5]-old[5],
                days_up=sum(x>0 for x in diff),days_down=sum(x<0 for x in diff),
                best_day=max(diff),without_best=sum(diff)-max(diff))

# Second pass; hypotheses chosen after looking at the first pass. Not a holdout.
ADDED='omit2 ifThree priorSlot priorSlotCap prior30 prior100 priorForm priorFirst joint'.split()
# Third pass: combine two previously measured alternatives with each cost rule.
# No joint reranking. Removing a slot must never change another candidate.
COMBOS={m+'_'+k:(m,k) for m in ('model','consensus') for k in ('omit2','ifThree','priorSlot')}
ADDED+=list(COMBOS)
def select(z):
    pending=[];data=defaultdict(list);gains=defaultdict(list)
    for day,grp in groupby(z,key=lambda e:e['day']):
        at=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        next_day=[]
        for e in pending:
            if not e['settled'] or e['settled']>at:
                next_day.append(e);continue
            for i,p in enumerate(e['ref'][1:],1):
                for tag in (e['source'],'pooled'):
                    data[e['bucket'],i,tag].append(e['pay'] if p==e['w'] else 0)
            if not e.get('history') and e['model'][0]!=e['ref'][0]:
                delta=int(e['model'][0]==e['w'])-int(e['ref'][0]==e['w'])
                gains[e['v']].append(delta*min(5000,e['pay']))
        pending=next_day
        for e in grp:
            a=e['ref'];h=e.get('history')
            e['omit2']=a if h else a[:1]+a[2:]
            e['ifThree']=a if h or len(a)!=3 else a[:1]+a[2:]
            for name,n,cap,tag in [('priorSlot',50,None,'pooled'),('priorSlotCap',50,5000,'pooled'),
                                  ('prior30',30,None,'pooled'),('prior100',100,None,'pooled'),
                                  ('priorForm',50,None,e['source'])]:
                keep=a[:1]
                for i,p in enumerate(a[1:],1):
                    hist=data[e['bucket'],i,tag]
                    if len(hist)<n or sum(min(cap,v) if cap else v for v in hist)>=len(hist)*100:
                        keep.append(p)
                e[name]=keep
            diff=gains[e['v']]
            e['priorFirst']=e['model'] if not h and len(diff)>=20 and sum(diff)>0 else a
            e['joint']=e['priorFirst'][:1]+e['priorSlot'][1:]
            for name,(first,slots) in COMBOS.items():
                e[name]=e[first][:1]+e[slots][1:]
            for name in ADDED:assert 1<=len(e[name])==len(set(e[name]))<=len(a)
            pending.append(e)
    for k in [1,2,3]:
        group=[e for e in z if not e.get('history') and len(e['ref'])==k]
        emit('warmCount'+str(k),score(group,'ref slot1 slot2 slot3 omit2 priorSlot'))
    for name in ['ref','omit2','ifThree','priorSlot','priorSlotCap','priorForm','joint']+list(COMBOS):
        profits=[];ret=0;peak=0;dd=0
        for e in sorted(z,key=lambda e:e['decision']):
            _,_,s,g=settle(e,e[name])
            ret+=g-s;peak=max(peak,ret);dd=max(dd,peak-ret)
            profits.append(g)
        profits.sort(reverse=True)
        stake=sum(100*len(e[name]) for e in z)
        emit('stress_'+name,dict(max_drawdown=dd,top_zero_pct={k:round(sum(profits[k:])*100/stake,2) for k in [1,3,5,10]},
             counts=dict(Counter(len(e[name]) for e in z))))
    for d in sorted({e['day'] for e in z}):
        a=[e for e in z if e['day']==d and not e.get('history')]
        emit('warmDay_'+d,score(a,'ref slot2 slot3 omit2 priorSlot'))
    emit('warmRecent',score([e for e in z if e['day']>=LATE and not e.get('history')],'ref slot1 slot2 slot3 omit2 priorSlot'))
    emit('omit2Check',score(z,'omit2')['omit2'])
    assert score(z,'omit2')['omit2'][:6]==[2472,242,9.79,323900,437030,113130]

def main():
    assert w.checks()
    rows=w.get_rows()
    w.choose_challengers=enrich
    try:out=w.replay(rows)
    finally:w.choose_challengers=OLD
    def freeze(name):
        a={}
        for t in [8,5]:
            for k,e in out[t].items():
                if k not in a and e.get(name):a[k]=dict(e,minute=t)
        return sorted(a.values(),key=lambda e:(e['day'],e['decision'],e['k']))
    z=freeze('ref');exact=freeze('pairs')
    assert score(z,'ref')['ref']==[2472,258,10.44,407100,489810,82710,120.32,104.25,19]
    assert len(exact)==2479
    venue_plan(z)
    select(z)
    variants=FIRST+CAPS+ADDED
    methods=' '.join(['ref','slot1','slot2','slot3']+variants)
    for tag,subset in [('all',z),('pre',[e for e in z if e['day']<LATE]),('recent',[e for e in z if e['day']>=LATE]),
                       ('prev',[e for e in z if e['day']=='2026-12-27']),('dual',[e for e in z if e['dual']]),
                       ('hist',[e for e in z if e.get('history')]),('warm',[e for e in z if not e.get('history')])]:
        emit('score_'+tag,score(subset,methods))
        emit('delta_'+tag,{m:stats(subset,m) for m in variants})
        emit('first_'+tag,{m:summary([settle(e,e[m][:1]) for e in subset]) for m in ['ref']+variants[:7]})
    for tag,subset in [('all',exact),('recent',[e for e in exact if e['day']>=LATE]),('dual',[e for e in exact if e['dual']])]:
        emit('exact_'+tag,score(subset,' '.join(EX)))
    for by in ['v','day','bucket','band','source','vote','hasPrice']:
        for key in sorted(set(str(e.get(by)) for e in z)):
            group=[e for e in z if str(e.get(by))==key]
            emit('by_'+by+'_'+key,score(group,methods))
    days=sorted({e['day'] for e in z})
    ix=np.random.default_rng(281226).integers(len(days),size=(20000,len(days)))
    def totals(m):
        return np.array([score([e for e in z if e['day']==d],m)[m][3:5] for d in days])[ix].sum(axis=1).T
    s0,g0=totals('ref')
    for m in ['ref']+variants:
        s,g=totals(m)
        lowhigh=lambda a:np.percentile(a,[2.5,97.5]).round(2).tolist()
        emit('risk_'+m,[lowhigh(100*g/s),lowhigh(g-s-g0+s0)])
    for combo,(first,slots) in COMBOS.items():
        a=score(z,'ref '+first+' '+slots+' '+combo)
        for i in [1,3,4,5]:assert a[combo][i]==a[first][i]+a[slots][i]-a['ref'][i]
    for tag,sub in [('dec09_15',[e for e in z if e['day']<'2026-12-16']),
                    ('dec16_22',[e for e in z if '2026-12-16'<=e['day']<'2026-12-23']),
                    ('dec23_27',[e for e in z if '2026-12-23'<=e['day']])]:
        emit('week_'+tag,score(sub,methods))
    emit('complete',True)

if __name__=='__main__':main()
