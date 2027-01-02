"""Test exactly one of the two forecast anchors, at identical per-race cost."""
from itertools import permutations,chain
from collections import defaultdict,Counter
from math import sqrt
from random import Random
import x20_box_input as data
from x20_box_input import src,scenario,runner,D2,DAY,ROOT
from x20_flow_inputs import fetch,rows
from x20_flow_model import Courses
from x20_boxjoin import traits
from x20_boxjoin_tail import metrics
from x20_replay_cash import settle
data.PIN='0451b590b0055a8171436e949fbddbfd994622e6'
ADDED=set(["01-01","01-02","01-03","01-04","01-05","01-06","01-07","01-08","01-09","01-10","01-11","03-11","03-12","06-10","06-11","06-12","07-01","07-02","07-03","07-04","07-05","07-06","07-07","07-08","07-09","07-10","07-11","12-09","12-10","12-11","12-12","15-01","15-02","15-03","15-04","15-05","15-06","15-07","15-08","15-09","15-10","15-11","16-10","16-11","16-12","17-12","19-01","19-02","19-03","19-04","19-05","19-06","19-07","19-08","19-09","19-10","19-11","24-01","24-02","24-03","24-04","24-05","24-06"])
LAST=set(["01-12","15-12","19-12","24-07","24-08","24-09","24-10","24-11"])
SPACE=[''.join(p) for p in permutations('123456',3)]
METHODS='common outside24 first second one hundred pressure switch exactSecond limit risk crossover'.split()

def options(pair,b,dist,book,styles,attack):
    both=[t for t in SPACE if pair[0] in t and pair[1] in t]
    one=[t for t in SPACE if (pair[0] in t) != (pair[1] in t)]
    assert len(both)==24 and len(one)==72
    c=[t for t in b if t in both] or [t for t in both if t.startswith(pair)]
    plans={m:c[:] for m in METHODS}
    if len(c)<6:return plans,'short'
    if not book or not all(book.get(t) for t in SPACE):return plans,'missing'
    replaceable=[t for t in c[5:] if book[t]<50]
    if not replaceable:return plans,'protected'
    old=replaceable[-1]
    def set_one(name,candidates,scorer):
        if not candidates:return
        best=min(candidates,key=lambda t:(-scorer(t),t))
        plans[name]=[t for t in c if t!=old]+[best]
    market=[t for t in one if book[t]>=50]
    outside=[t for t in both if t[0] not in pair and t not in c and book[t]>=50]
    def strength(t):
        return dist[t]*styles[t][2]*styles[t][3]
    set_one('outside24',outside,strength)
    for name,candidates in [('first',[t for t in market if pair[0] in t]),
                             ('second',[t for t in market if pair[1] in t]),
                             ('one',market),('hundred',[t for t in market if book[t]>=100])]:
        set_one(name,candidates,dist.get)
    def triggered(t):return t[0]==attack[0] and t[0]!=pair[0]
    set_one('pressure',[t for t in market if triggered(t)],dist.get)
    weak=sum(dist[t] for t in one)>sum(dist[t] for t in both)
    plans['switch']=plans['one' if weak else 'outside24'][:]
    # Further exploration after the first comparison. Keep missing prices and short cores unchanged.
    set_one('exactSecond',[t for t in market if pair[1] in t and book[t]>=100],dist.get)
    plans['limit']=c[:] if weak else plans['hundred'][:]
    plans['risk']=plans['second' if weak else 'hundred'][:]
    # Only exchange if the new order beats the removed order on price-adjusted model probability.
    candidate=next(iter(set(plans['risk'])-set(c)),None)
    expected=lambda t:dist[t]*min(book[t],150)
    if candidate and expected(candidate)>expected(old):
        plans['crossover']=plans['risk'][:]
    for m,ts in plans.items():
        assert len(c)==len(ts)==len(set(ts)) and c[:5]==ts[:5]
        if m not in ('common','outside24','switch'):
            assert all(t in one for t in set(ts)-set(c))
    return plans,'weak' if weak else 'strong'

def prepare():
    courses=Courses(fetch('history.gz'))
    wall={d:src.read(ROOT/d/'wall8.json')['races'] for d in (DAY,D2)}
    frozen=[];account=Counter();answers={}
    for d,k,b,q,_,y,_ in chain(rows(),data.current()):
        z=wall.get(d,{}).get(k,{})
        if not y.get('w'):account['no_payout']+=1;continue
        if not q:
            assert not (z.get('mainRunner') and z.get('scenario')),(d,k)
            account['no_pair']+=1;continue
        live=bool(z.get('mainRunner') and z.get('scenario') and z.get('live') and z['at']<z['cut']-120)
        plan=scenario(q['f'],q['a'])
        pair=plan['boat']+runner(plan,q['a'],q['dist'])['boat']
        if live:assert pair==z['scenario']['boat']+z['mainRunner']['boat'] and b==z['p']
        styles,_=traits(q,k[:2],pair,courses)
        plans,reason=options(pair,b,q['dist'],q['x'].get('book'),styles,q['a']['boat']+q['a']['follow'])
        block='last' if d==D2 and k in LAST else 'extra' if d==D2 and k in ADDED else 'original'
        assert (d,k) not in answers
        account[block,reason]+=1
        frozen.append((d,k,block,live,pair,plans,reason))
        answers[d,k]=dict(y,day=d,v=k[:2])
    print('SEALED',len(frozen),src.digest(frozen),dict(account),flush=True)
    return frozen,answers

def daily(rs,base):
    changes=Counter()
    for a,b in zip(rs,base):
        assert a[:3]==b[:3]
        changes[a[0]]+=a[3]-b[3]
    return [sum(v>0 for v in changes.values()),sum(v<0 for v in changes.values()),sum(changes.values())-max(changes.values())]

def evaluate():
    frozen,answers=prepare()
    groups=defaultdict(lambda:defaultdict(list))
    cover=Counter();mods=Counter()
    for d,k,block,live,p,plans,reason in frozen:
        y=answers[d,k]
        w=y['w']
        count=sum(t in w for t in p)
        scores={m:settle(y,ts) for m,ts in plans.items()}
        if live and y['pay']>=5000 and any(r[4] for r in scores.values()):
            print('LIVEHIGH',d,k,p,w,y['pay'],[m for m in METHODS if scores[m][4]])
        tags=['all',block,'saved' if live else 'replay','V'+k[:2],reason,'jan' if d>='2027' else 'dec']
        if block=='original' and live:tags+=['origSaved']
        if block=='last':print('LAST',k,p,w,y['pay'],[m for m in METHODS if scores[m][4]],reason)
        for tag in tags:
            for cutoff in (0,5000,10000):
                if y['pay']>=cutoff:cover[tag,cutoff,count]+=1
            for m,r in scores.items():
                groups[tag][m].append(r)
                mods[tag,m]+=plans[m]!=plans['common']
    assert metrics(groups['original']['common'])[:6]==[4001,5.98,1560,38.99,80.19,-473930]
    assert metrics(groups['original']['outside24'])[5]==-504900
    assert metrics(groups['extra']['outside24'])[5]==4650
    assert len(groups['extra']['common'])==61
    print('FIELDS n avg hits hitPct roi net profitPct h3 h5 h10 minus1 minus3 cost paid refund days5 changed gained lost gained5 lost5 gained10 lost10 betterDays worseDays minusBestDay')
    for tag,g in sorted(groups.items()):
        if tag.startswith('V'):continue
        print('COVER',tag,*[cover[tag,level,count] for level in (0,5000,10000) for count in (2,1,0)])
        base=g['common']
        for m,rs in g.items():
            diffs=[]
            for level in (1,5000,10000):
                diffs.extend([sum(a[4]>=level and not b[4] for a,b in zip(rs,base)),sum(b[4]>=level and not a[4] for a,b in zip(rs,base))])
            print('TEST',tag,m,*metrics(rs),mods[tag,m],*diffs,*daily(rs,base))
    for tag,g in sorted(groups.items()):
        if not tag.startswith('V'):continue
        for m,rs in g.items():print('VENUE',tag,m,*metrics(rs))
    for m,rs in groups['all'].items():
        if m=='common':continue
        days=defaultdict(lambda:[0,0])
        for a,b in zip(rs,groups['all']['common']):
            days[a[0]][0]+=a[2]
            days[a[0]][1]+=a[3]-b[3]
        gen=Random(20270102);pop=list(days.values());ci=[]
        for _ in range(2000):
            stake,diff=map(sum,zip(*gen.choices(pop,k=len(pop))))
            ci.append(round(100*diff/stake,2))
        ci.sort()
        print('CI',m,ci[49],ci[1949])
    # Freeze the available rule set and use strictly earlier dates for each day's choice.
    # Price-clipped scoring reduces the impact of one large prize. All races are retained.
    pool=('common','outside24','second','hundred','exactSecond','risk')
    byday=defaultdict(list)
    for i,a in enumerate(groups['all']['common']):byday[a[0]].append(i)
    totals=Counter({m:0 for m in pool})
    seq=[];counts=Counter()
    for day,indices in sorted(byday.items()):
        chosen=max(pool,key=lambda m:totals[m])
        counts[chosen]+=1
        seq.extend(groups['all'][chosen][i] for i in indices)
        for m in pool:
            totals[m]+=sum(min(groups['all'][m][i][4],10000)+groups['all'][m][i][5] for i in indices)
    print('WALK',*metrics(seq),dict(counts))
    for m in ('common','hundred','second','exactSecond','risk','limit','crossover'):
        base=groups['all']['common']
        rs=groups['all'][m]
        x=Counter(a[0] for a,b in zip(rs,base) if a[4]>=10000 and not b[4])
        s=sum(a[2] for a in rs)
        print('STRESS',m,len(x),max(x.values(),default=0),round(sum(min(a[4],10000)+a[5] for a in rs)*100/s,2),
              sum(a[4] for a,b in zip(rs,base) if not b[4]),sum(b[4] for a,b in zip(rs,base) if not a[4]))
    print('PASS',len(frozen),len([v for v in groups if v.startswith('V')]))
if __name__=='__main__':evaluate()
