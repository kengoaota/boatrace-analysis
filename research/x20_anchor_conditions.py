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
from x20_anchor_protect import protect
from x20_turn_model import E

# The first multi-signal rule is fixed before inspecting conditional outcomes.
# Retain the old order when both player & exhibition favor it, or when
# a supporting forecast move and calm conditions corroborate either one.
METHODS='common p15 combined ability exhibition start calm wind wave rough escape move two both seaMove strict nonEscape join stableJoin lowA highA lowEx highEx avoid'.split()
def signals(old,new,x,plan):
    entry=x.get('entry') or {}
    ex=x.get('ex') or {}
    sea=x.get('weather')
    a=sorted(set(old)-set(new))
    b=sorted(set(new)-set(old))
    assert len(a)==len(b)>0
    def delta(rows,j):
        if not all(t in rows and rows[t][j]!=None for t in a+b):return None
        return (sum(rows[t][j] for t in a)-sum(rows[t][j] for t in b))/len(a)
    ability=delta(entry,4)
    st=delta(entry,3)
    speed=delta(ex,0)
    player=ability!=None and ability>=1
    fast=speed!=None and speed<=-5
    start=st!=None and st<=-.02+1e-9
    wind=bool(sea and sea[0]>=5)
    wave=bool(sea and sea[1]>=5)
    calm=bool(sea and not wind and not wave)
    esc=plan['move']==E
    move=old[0]==plan['boat'] and new[0]!=plan['boat']
    votes=int(player)+int(fast)+int(start)
    flags=dict(ability=player,exhibition=fast,start=start,calm=calm,wind=wind,wave=wave,rough=wind or wave,
               move=move,escape=esc and move,two=votes>=2,both=player and fast,
               seaMove=calm and move,strict=player and fast and move,
               combined=(player and fast) or (calm and move and (player or fast)))
    # Exploratory extensions. Keep the original two-factor rule unchanged.
    def joint(a,t):
        return ability is not None and speed is not None and ability>=a-1e-9 and speed<=-t
    flags.update(nonEscape=not esc,join=(player and fast) or not esc,
                 stableJoin=(player and fast) or (not esc and calm),
                 lowA=joint(.8,5),highA=joint(1.2,5),lowEx=joint(1,4),highEx=joint(1,6),
                 avoid=player and fast and calm)
    tags=['entry' if ability!=None else 'noEntry','ex' if speed!=None else 'noEx',
          'sea' if sea else 'noSea','move_'+plan['move'],'all']
    return flags,tags

def decide(pair,b,q,styles,plan):
    x=q['x']
    raw,_=protect(pair,b,q['dist'],x.get('book'),styles,q['a']['boat']+q['a']['follow'])
    c,r=raw['common'],raw['p15']
    plans={m:r for m in METHODS}
    plans['common']=c
    if c==r:return plans,[]
    old,=set(c)-set(r)
    new,=set(r)-set(c)
    flags,tags=signals(old,new,x,plan)
    for m,flag in flags.items():
        if flag:plans[m]=c;tags.append(m)
    assert all(len(c)==len(v)==len(set(v)) and c[:5]==v[:5] and v in (c,r) for v in plans.values())
    return plans,tags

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
        plans,reason=decide(pair,b,q,styles,plan)
        block='base'
        assert (d,k) not in answers
        account['eligible' if reason else 'unchanged']+=1
        frozen.append((d,k,block,live,pair,plans,reason))
        answers[d,k]=dict(y,day=d,v=k[:2])
    print('SEALED',len(frozen),src.digest(frozen),dict(account),flush=True)
    return frozen,answers

def audit():
    frozen,answers=prepare()
    assert len(frozen)==4071
    groups=defaultdict(lambda:defaultdict(list))
    diag=defaultdict(Counter)
    selected=Counter()
    for d,k,block,live,p,plans,tags in frozen:
        y=answers[d,k]
        rows={m:settle(y,ts) for m,ts in plans.items()}
        b,c=rows['p15'],rows['common']
        for m in ('both','join','stableJoin'):
            if bool(b[4])!=bool(rows[m][4]):
                print('CHANGED',m,d,k,live,p,y['w'],y['pay'],int(rows[m][4]>0))
        for t in tags:
            diag[t].update(n=1,lost=int(c[4]>0 and not b[4]),gain=int(b[4]>0 and not c[4]),
                           big=int(b[4]>=10000 and not c[4]),saved=c[3]-b[3])
        for tag in ('all','saved' if live else 'replay','V'+k[:2],
                    'early' if d<'2026-12-25' else 'later','jan' if d>='2027' else 'dec'):
            for m,r in rows.items():
                groups[tag][m].append(r)
                selected[tag,m]+=plans[m]!=plans['p15']
    for tag,ct in sorted(diag.items()):print('DIAG',tag,ct['n'],ct['lost'],ct['gain'],ct['big'],ct['saved'])
    assert diag['all']['lost']==74
    assert metrics(groups['all']['p15'])[:6]==[4071,5.99,1539,37.8,82.98,-414870]
    print('FIELDS n avg hits hitPct roi net profitPct h3 h5 h10 minus1 minus3 cost paid refund days5 prevented recovered givenUp bigLost winDays lossDays minusBestDay')
    for tag,g in sorted(groups.items()):
        b=g['p15']
        for m,r in g.items():
            assert all(a[:3]==v[:3] for a,v in zip(r,b))
            v=metrics(r)
            if tag.startswith('V'):
                print('VENUE',tag,m,*v)
                continue
            dif=Counter()
            won=lost=big=0
            for x,y in zip(r,b):
                won+=bool(x[4] and not y[4]);lost+=bool(y[4] and not x[4])
                big+=bool(y[4]>=10000 and not x[4])
                dif[x[0]]+=x[3]-y[3]
            assert v[2]==metrics(b)[2]+won-lost
            print('TEST',tag,m,*v,selected[tag,m],won,lost,big,sum(t>0 for t in dif.values()),sum(t<0 for t in dif.values()),sum(dif.values())-max(dif.values()))
            if tag!='all':continue
            rng=Random(20270103)
            days=defaultdict(lambda:[0,0,0])
            for x,y in zip(r,b):
                a=days[x[0]];a[0]+=x[2];a[1]+=x[3]-y[3];a[2]+=bool(x[4])-bool(y[4])
            samples=[]
            for _ in range(2000):
                stake,gain,hit=map(sum,zip(*rng.choices(list(days.values()),k=len(days))))
                samples.append((round(100*gain/stake,2),hit))
            print('BAND',m,[(sorted(col)[49],sorted(col)[1949]) for col in zip(*samples)])
    early=groups['early']
    def quality(m):
        r=metrics(early[m])
        return r[9],r[2],r[5]
    big,h,net=quality('p15')
    choices=[m for m in METHODS if quality(m)[0]>=big and quality(m)[2]>=net]
    print('PICK',max(choices,key=quality),choices)
    for m in ('both','join','stableJoin'):
        paired=Counter()
        for key,g in groups.items():
            if not key.startswith('V'):continue
            delta=sum(x[3]-y[3] for x,y in zip(g[m],g['p15']))
            paired['up' if delta>0 else 'down' if delta<0 else 'flat']+=1
        print('SITES',m,dict(paired))
    print('PASS',len(frozen),len([k for k in groups if k.startswith('V')]))
if __name__=='__main__':audit()
