"""Audit the five conventional exacta lists. No edits to picks or historical results."""
from datetime import datetime
from collections import Counter,defaultdict
from pathlib import Path
import re,json,math
from timing_deep_20261227 import cash,ranking,committed,L,D
from independent_five_exacta_20261226 import read,ts,settled
from x20_replay_cash import refund_lanes,summary,settle
names=['exacta_market','exacta_market_15m','trifecta_market_marginal','trifecta_market_marginal_15m']
def emit(k,v):
    print('REP',k,json.dumps(v,separators=(',',':')),flush=True)
def five(a):
    p=[''.join(re.findall('[1-6]',r.get('combination',''))) for r in a.get('ranked',[])[:5]]
    return p if len(set(p))==5 and all(len(s)==len(set(s))==2 for s in p) else []
def sources():
    when={}
    for s in Path('settlements.txt').read_text().splitlines():
        if s.startswith('@'):t=int(s[1:])
        elif s:when.setdefault(s,t)
    counts=defaultdict(Counter)
    rows=[]
    for d in sorted(L.glob('2026-12-*')):
        day=d.name
        if not '2026-12-01'<=day<='2026-12-28':continue
        c=counts[day[-2:]]
        prod=read(Path('third-snapshot')/day/'x20.json').get('races',{})
        for k,r in read(d/'schedule.json').get('races',{}).items():
            c['scheduled']+=1
            try: cut=datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00')
            except Exception:continue
            rev=cut.strftime('%H%M')
            def valid(s):
                return s.get('key')==k and ts(s.get('cutoff'))==cut and not s.get('retrospective')
            def early(t):
                return t and t.tzinfo and cut.replace(hour=0,minute=0)<=t<cut
            path=f'live/{day}/exacta_reference/{k}/{rev}.json'
            a=read(Path('live-snapshot')/path)
            methods=[a.get('methods',{}).get(m,{}) for m in names]
            four=[five(m) for m in methods]
            dates=[ts(m.get('calculated_at') or a.get('calculated_at')) for m in methods]
            complete=valid(a) and all(four) and all(map(early,dates))
            c['four']+=int(bool(complete))
            xp=f'{day}/exacta_x20_predictions/{k}/{rev}/exacta.json'
            x=read(D/xp)
            st=ts(x.get('source_calculated_at'));xt=ts(x.get('calculated_at'))
            direct=(valid(x) and x.get('policy')=='exacta-x20-marginal-v1' and x.get('virtual_only') is True
                    and x.get('retrospective') is False and x.get('display_enabled') is not False
                    and early(st) and early(xt) and st<=xt and len(x.get('ranked',[]))==5 and bool(five(x)))
            c['direct']+=int(bool(direct))
            fp=d/'results'/(k+'.json')
            raw=read(fp)
            two=settled(fp);tri,_=cash(raw)
            if not two or len(two)!=1 or len(tri)!=1:continue
            winner=next(iter(tri));pair=tuple(map(int,winner[:2]))
            if pair not in two:continue
            c['settled']+=1
            if not complete:continue
            if direct:
                fifth=five(x)
            else:
                xp=f'{day}/x20_predictions/{k}/{rev}/X20_60d_venue_frozen.json'
                x=read(D/xp);xt=ts(x.get('calculated_at'))
                if not valid(x) or not early(xt) or str(x.get('history_through') or '')>=day:continue
                fifth=ranking(x)[0]
                if not fifth:continue
            order=Counter(p for lst in four+[fifth] for p in lst)
            assert sum(order.values())==25
            at=max(max(dates),xt).timestamp()
            vis=max(when.get(path,math.inf),committed.get(xp,math.inf),at)
            lead=(cut.timestamp()-vis)/60
            c['computed' if direct else 'replayed']+=1
            if direct and lead>0:c['visible']+=1
            e=dict(day=day,v=k[:2],k=k,w=winner,pay=tri[winner],pay2=two[pair],refund=refund_lanes(raw),
                   direct=bool(direct),lead=lead,n=len(order),m=len(set(sum(four,[]))),
                   odds=float(methods[0]['ranked'][0].get('odds') or 0),votes=order[winner[:2]],
                   union=list(order),four=four,fifth=fifth)
            row=prod.get(k,{})
            b=row.get('methods',{}).get('third',{})
            if row.get('cut')==cut.timestamp() and b.get('live') and 0<b.get('at',0)<row['cut']:
                p=list(map(str,b.get('p',[])))
                if len(set(p))==len(p)==2 and all(re.fullmatch('[1-6]',s) for s in p):
                    e['trips']=[a+z for a in order for z in p if z not in a]
            rows.append(e)
    emit('population',sum(counts.values(),Counter()))
    emit('daily',{d:[c[i] for i in 'scheduled settled four direct computed visible replayed'.split()] for d,c in counts.items()})
    return rows

def mean(z):
    return round(sum(z)/len(z),3) if z else None
def report(label,z):
    if not z:return
    def stats(g):
        s=summary([settle(e,e['union']) for e in g])
        a=[e for e in g if e['pay2']>=3000]
        b=[e for e in g if e['pay']>=3000]
        h=sum(bool(e['votes']) for e in a)
        j=sum(bool(e['votes']) for e in b)
        return [s[0],s[1],s[2],s[6],len(a),h,len(b),j,sum(e['pay2']<=1000 for e in g),s[7]]
    def groups(g):
        return {'all':g,'5-8':[e for e in g if e['n']<=8],'9-10':[e for e in g if 9<=e['n']<=10],'11+':[e for e in g if e['n']>=11]}
    emit(label+'_group',{k:stats(g) for k,g in groups(z).items()})
    emit(label+'_n',{i:stats([e for e in z if e['n']==i]) for i in sorted(set(e['n'] for e in z))})
    def sizes(g):
        return [len(g),mean([e['n'] for e in g])]
    emit(label+'_means',{f'{p}_{h}':[sizes([e for e in z if (not h or e['votes']) and lo<e[p]<=hi]) for lo,hi in [(0,1000),(1000,2999),(2999,100000000)]] for p in ['pay2','pay'] for h in [0,1]})
    emit(label+'_cost',summary([settle(e,e['union']) for e in z]))
    live=[e for e in z if 'trips' in e]
    if live:
        def thirds(g):
            q=[e for e in g if e['pay']>=3000]
            return [summary([settle(e,e['trips']) for e in g]),len(q),sum(bool(e['votes']) for e in q),sum(e['w'] in e['trips'] for e in q)]
        emit(label+'_third',{k:thirds(g) for k,g in groups(live).items()})
    emit(label+'_votes',{i:[sum(e['votes']==i for e in z),sum(e['votes']==i and e['pay2']>=3000 for e in z),sum(e['votes']==i and e['pay']>=3000 for e in z)] for i in range(6)})
    emit(label+'_days',{d:stats([e for e in z if e['day']==d])[:8] for d in sorted(set(e['day'] for e in z))})
if __name__=='__main__':
    rows=sources()
    for name,g in [('saved',[e for e in rows if e['direct']]),('strict',[e for e in rows if e['direct'] and e['lead']>0]),('t2',[e for e in rows if e['direct'] and e['lead']>=2]),('t5',[e for e in rows if e['direct'] and e['lead']>=5]),('today',[e for e in rows if e['direct'] and e['day'].endswith('28')]),('prior',[e for e in rows if e['direct'] and not e['day'].endswith('28')]),('replay',[e for e in rows if not e['direct']])]:
        report(name,g)
    emit('complete',len(rows))
