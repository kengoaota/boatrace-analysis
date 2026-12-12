"""Run beside boatrace-live/ and research-independent-live/ checkouts. Python 3.10+."""
import json,re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
def read(p):
    if p.exists(): return json.loads(p.read_bytes())
    return {}
def clean(t):
    t=(t or '').replace('-','')
    return t if re.fullmatch('[1-6]{3}',t) and len(set(t))==3 else ''
def trio(t):return ''.join(sorted(t))
def stats(a,cost=100):
    n=len(a)
    if not n:return {}
    return dict(n=n,hits=sum(x>0 for x in a),hit=round(sum(x>0 for x in a)*100/n,2),roi=round(100*sum(a)/cost/n,2),net=sum(a)-n*cost,trim=round(100*(sum(a)-max(a))/cost/(n-1),2) if n>1 else 0)
rows=[]
for i in range(9,13):
    day=f'2026-12-{i:02}'
    b=Path('boatrace-live/live')/day
    r=Path('research-independent-live')/day
    sched=read(b/'schedule.json')['races']
    data=defaultdict(dict)
    for name,path in [('base',b/'trifecta_latest.json'),('flex',b/'flexible_market_trifecta_latest.json'),('free',b/'odds_free_trifecta_latest.json'),('ex14',b/'exhibition14_dual_latest.json'),('X20',r/'x20_latest.json'),('research',r/'latest.json')]:
        src=read(path)
        assert src['date']==day
        for x in src['races']:
            k=x['key']
            cut=datetime.fromisoformat(x['cutoff'])
            if cut.date().isoformat()!=day or sched[k]['deadline_jst']!=cut.strftime('%H:%M'):continue
            def add(m,v,t,u=None):
                if not v.get('calculated_at') or v.get('status','saved')!='saved':return
                at=datetime.fromisoformat(v['calculated_at'])
                if at.date()!=cut.date() or at>=cut:return
                if clean(t):data[k][m]=clean(t)
                if clean(u):data[k]['3F/'+m]=trio(clean(u))
            if name=='research':
                for m,v in x['methods'].items():add(m,v,v.get('trifecta'),v.get('trio'))
            elif name in ('ex14','X20'):
                add(name,x,x.get('trifecta'),x.get('trio'))
                for m in ['optimized_i','adaptive_one']:
                    v=x.get(m) or {}
                    add(m,v,v.get('ticket'))
                a=x.get('production_axis8') or {}
                if a and datetime.fromisoformat(a['calculated_at'])<cut:data[k]['basket']=a
            else:
                for m,v in x.get('methods',{}).items():add(name+'/'+m,x,v.get('combination'),v.get('trio_combination'))
    for k in sched:
        res=read(b/'results'/(k+'.json'))
        if res.get('status')!='confirmed':continue
        assert (int(res['venue']),int(res['race']))==tuple(map(int,k.split('-')))
        tables=res['tables']
        if any(any(row) for t in tables if t and t[0]==['返還'] for row in t[1:]):continue
        def payout(kind):
            a=[z for t in tables for z in t if z and z[0]==kind]
            if len(a)==1:return re.sub(r'\D','',a[0][1]),int(re.sub(r'\D','',a[0][2]))
            return '',0
        w,p=payout('3連単')
        u,q=payout('3連複')
        if clean(w) and p:rows.append((i,k,data[k],w,p,trio(u),q))
out={}
for m in sorted(set().union(*(set(x[2]) for x in rows))-{'basket'}):
    f=m.startswith('3F/')
    scores=defaultdict(lambda:[[],[]])
    for i,k,d,w,p,u,q in rows:
        if m not in d or (f and not q):continue
        t=d[m]
        y,c=(u,q) if f else (w,p)
        choices={'original':t}
        if not f:choices.update(swap23=t[0]+t[2]+t[1],swap12=t[1]+t[0]+t[2])
        for ref in ['free/current','ex14','X20','flex/previous','B_skill_course','G_independent_positions']:
            ref=('3F/' if f else '')+ref
            z=d.get(ref,t)
            choices[ref+'-two']=z if len(set(t)&set(z))>=2 else t
            if not f:choices[ref+'-head']=z if z[0]==t[0] else t
        for a,v in choices.items():scores[a][int(i==12)].append(c if v==y else 0)
    train,test=map(stats,scores['original'])
    if not test:continue
    valid={'original':train}
    for a,(s,h) in scores.items():
        v=stats(s)
        if len(s)>=100 and all(v[j]>train[j] for j in ['hits','roi','trim']):valid[a]=v
    best=max(valid,key=lambda a:(valid[a].get('trim',0),valid[a].get('hits',0)))
    trial=stats(scores[best][1])
    out[m]=dict(train=train,baseline=test,rule=best,fit=valid[best],trial=trial)
    if not f or best!='original':print(m,train.get('n'),test['n'],test['hits'],test['roi'],best,trial['hits'],trial['roi'],trial['trim'])
baskets=defaultdict(list)
for i,k,d,w,p,u,q in rows:
    if i!=12 or 'basket' not in d:continue
    a=d['basket']
    t=a['tickets']
    assert len(set(t))==len(t)==8
    baskets[a['policy']].append(p if w in t else 0)
    if a.get('odds_used'):
        z=a['tickets12']
        assert z[:8]==t and len(set(z))==12
        for low in range(1,9):
            v=z[:8-low]+z[-low:]
            baskets['low'+str(low)].append(p if w in v else 0)
out['8']= {k:stats(v,800) for k,v in baskets.items()}
print(out['8'])
from collections import Counter
causes=Counter()
daily={}
for day in range(9,13):
    base=[]
    trial=[]
    changes=0
    for i,k,d,w,p,u,q in rows:
        if i!=day:continue
        a=d.get('basket',{})
        if i==12 and a.get('odds_used'):
            causes['hit' if w in a['tickets'] else 'ranking' if w in a['tickets12'] else 'excluded' if w in a['tickets24'] else 'axis']+=1
        if 'Q' in d:
            t=d['Q']
            z=d.get('X20',t)
            v=z if z[0]==t[0] else t
            changes+=int(t!=v)
            base.append(p if t==w else 0)
            trial.append(p if v==w else 0)
    daily[day]=dict(base=stats(base),trial=stats(trial),changes=changes)
print(daily,causes,out['Q'])
out['Q_daily']=daily
out['8_causes']=causes
json.dump(out,open('review.json','w'),ensure_ascii=False,indent=2)
