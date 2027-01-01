"""Single-call comparison, every settlement counted once. Reuse original 8 tickets."""
from collections import Counter,defaultdict
from datetime import datetime
from math import sqrt
from random import Random
from x20_attack_eval import load,label,IN,M,S,Z,summary,settle
from x20_attack_recent import get
from x20_attack_one import rank_attack
from x20_article_rules import Past
from x20_turn_input import inputs
from x20_scene_source import digest
from x20_wall_model import racers

def trial():
    ready=load()+get()
    archive=inputs()
    batch=defaultdict(list)
    for row in ready:batch[row[0]].append(row)
    pending=[]
    h=Past()
    recorded=[]
    for d in sorted(set(batch)|set(archive)):
        boundary=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
        later=[]
        for day,k,y in pending:
            if y['known']<boundary:
                assert day<d
                h.update(day,k[:2],y)
            else:later.append((day,k,y))
        pending=later
        for _,k,f,x,tickets,dist,truth in batch[d]:
            plan,base=rank_attack(f,dist,h,k[:2])
            line=f['line']
            rows=f['rows']
            prior=max(line[1:],key=lambda a:rows[a]['win']*rows[a]['moves']['player'][M])
            fav=max(line[1:],key=lambda a:rows[a]['win'])
            usual=max((M,S,Z),key=lambda m:rows[fav]['moves']['player'][m])
            assert next(a for a,m,_ in plan['paths'] if m==M)==prior
            pick=plan['boat']+plan['move']
            assert len(tickets)==len(set(tickets))==8
            recorded.append((d,k,prior+M,fav+usual,pick,base,plan,tickets,truth))
        for k,(_,y) in sorted(archive.get(d,{}).items()):
            if racers(y) and y.get("known"):pending.append((d,k,y))
    print('CHECK','frozen',len(recorded),digest([r[:-1] for r in recorded]))
    return recorded

def calc(rows,tag,verbose=False):
    total=Counter()
    days=defaultdict(Counter)
    venues=defaultdict(Counter)
    plans=[]
    for d,k,old,other,pick,base,plan,tickets,y in rows:
        if y.get('w'):plans.append(settle(dict(y,day=d,v=k[:2]),tickets))
        if not racers(y) or not y.get('style'):continue
        w=y['w']
        truth=w[0]+y['style']
        correct=pick==truth
        st=Counter(n=1,old=old==truth,twostep=other==truth,new=correct,changed=pick!=old,
            gained=correct and old!=truth,lost=not correct and old==truth,paired=correct and w[1]==base,
            linked=correct and w[1]==plan['follow'],switch=correct and plan['follow']!=base,
            first=pick[0]==w[0],forecast=plan['prob'])
        st['pick'+pick[1:]]+=1
        st['hit'+pick[1:]]+=correct
        st['actual'+y['style']]+=1
        total.update(st)
        days[d].update(st)
        venues[k[:2]].update(st)
    total['forecast']=round(total['forecast'],2)
    print('FOLD',tag,'N old two-stage new change gain loss old2 new2 switches winner expected',*[total[key] for key in ('n','old','twostep','new','changed','gained','lost','paired','linked','switch','first','forecast')])
    print('CHECK',tag,'M/S/Z forecast-hit-actual',[(m,total['pick'+m],total['hit'+m],total['actual'+m]) for m in (M,S,Z)],'tickets',summary(plans))
    if verbose:
        print('CHECK',tag,'per day',[(k[-2:],v['n'],v['old'],v['new']) for k,v in days.items()])
        print('CHECK',tag,'per venue',[(k,v['n'],v['old'],v['new']) for k,v in sorted(venues.items())])
        for name,grp in [('day',days),('venue',venues)]:
            r=Random(1234)
            seq=list(grp.values())
            delta=[]
            for _ in range(3000):
                subs=r.choices(seq,k=len(seq))
                delta.append(100*sum(x['new']-x['old'] for x in subs)/sum(x['n'] for x in subs))
            print('SCORE',name,'delta 95',*[round(sorted(delta)[j],2) for j in (74,2924)],'wins',sum(x['new']>x['old'] for x in seq),'of',len(seq))
if __name__=='__main__':
    rows=trial()
    calc([r for r in rows if r[0]<="2026-12-31"],'Dec',True)
    calc([r for r in rows if r[0]<="2026-12-18"],'early')
    calc([r for r in rows if "2026-12-19"<=r[0]<="2026-12-24"],'validation')
    calc([r for r in rows if "2026-12-25"<=r[0]<="2026-12-31"],'late')
    calc([r for r in rows if r[0]>="2027-01-01"],'Jan')
