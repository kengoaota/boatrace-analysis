"""Only permutations containing both forecast anchors. No single-anchor orders."""
from collections import Counter,defaultdict
from itertools import chain,permutations
from math import sqrt
from random import Random
import x20_box_input as data
import x20_boxjoin as box
from x20_box_input import ROOT,DAY,D2,scenario,runner,src,turn
from x20_flow_inputs import fetch,rows
from x20_flow_model import Courses
from x20_boxjoin_tail import metrics
from x20_replay_cash import settle

data.PIN='cf179bc6cc4c45ebe492325baeb7e873210709c3'
box.PIN='a49ce57e79303f0167fe2e2eb346266db34f9237'
SPLIT='2026-12-25'
REF={'full','common','uncapped'}
CANDIDATES='floor third12 old12 joint12 either12 trusted flex reverse long protected mix'.split()
SIDE=[s+t for s in ('new','old','either') for t in ('One','Out','Big','Two','All','Swap','R')]+['splitThird','consensus','shelter','shelter5','corePlus','outsideAll','tailRev','newCap','priceCore']
CANDIDATES=['floor','third12','old12','mix']+SIDE
def proposals(p,b,z,new,old):
    pool=sorted(z)
    assert len(set(p))==2
    assert set(pool)=={''.join(t) for h in '123456' if h not in p for t in permutations(p+h)}
    common=[t for t in b if t in z] or [t for t in pool if t.startswith(p)]
    price={t:float(o or 0) for t,(_,o,_,_) in z.items()}
    prob={t:v[0] for t,v in z.items()}
    votes=lambda t:int(t[2] in new)+int(t[2] in old)
    rev=p[::-1]
    def rank(w,ts=pool):return sorted(ts,key=lambda t:(-w[t],t))
    def unique(*vs):return list(dict.fromkeys(t for v in vs for t in v))
    weighted={t:v*sqrt(min(price[t],150) or 1) for t,v in prob.items()}
    form={t:weighted[t]*z[t][2]*z[t][3] for t in pool}
    score={t:form[t]*(1+.25*votes(t)) for t in pool}
    ordered=rank(score)
    likely=rank(prob)
    floor=unique(common,likely)[:max(3,len(common))]
    uncapped=[t for t in pool if t[2] in new] or common
    out=dict(full=pool,common=common,uncapped=uncapped,floor=floor)
    for n in range(3,13):
        out['p'+str(n)]=likely[:n]
        out['s'+str(n)]=ordered[:n]
    out['price6']=rank(weighted)[:6]
    out['rider6']=rank(form)[:6]
    out['market6']=(sorted(pool,key=lambda t:(price[t],t)) if all(price.values()) else likely)[:6]
    out['new6']=rank({t:form[t]*(1+.25*(t[2] in new)) for t in pool})[:6]
    out['old6']=rank({t:form[t]*(1+.25*(t[2] in old)) for t in pool})[:6]
    def restrict(boats):
        use=[t for t in ordered if t[2] in boats]
        return unique(use,likely)[:min(12,max(3,len(use)))] if use else floor
    out['third12']=restrict(new)
    out['old12']=restrict(old)
    out['joint12']=restrict(set(new)&set(old))
    out['either12']=restrict(set(new)|set(old)) if new and old else floor
    out['trusted']=restrict(new) if set(new)&set(old) else floor
    def mass(target):
        acc=0
        for i,t in enumerate(ordered,1):
            acc+=score[t]
            if acc>=target*sum(score.values()):break
        return ordered[:max(3,min(12,i))]
    out['flex']=mass(.60)
    out['flex75']=mass(.75)
    def insert(base,extra):
        # Keep common order incl. any existing long shot, change at most one ticket.
        missing=[t for t in extra if t not in base]
        take=[t for t in base[5:] if 15<=price[t]<50]
        if not missing or not take:return base
        return [t for t in base if t!=take[-1]]+[missing[0]]
    inverted=[t for t in ordered if t[:2]==rev]
    high=[t for t in ordered if price[t]>=100]
    out['reverse']=insert(floor,inverted)
    out['long']=insert(floor,high)
    out['protected']=insert(floor,[t for t in high if votes(t)])
    out['mix']=unique(floor,[t for t in inverted if t not in floor][:1],
                      [t for t in high if t not in floor][:1])[:12]
    # A fixed-budget reserve for both the mid-price and long-price bands.
    for n in (6,8,10,12):
        core=likely[:n-2]
        medium=[t for t in ordered if t not in core and 50<=price[t]<100][:1]
        tail=[t for t in high if t not in core][:1]
        out['reserve'+str(n)]=unique(core,medium,tail,likely)[:n]
    # Second exploration: keep the common core; use third picks for additional long odds only.
    extras=[t for t in ordered if t not in floor]
    fresh=[t for t in extras if t[2] in new]
    prior=[t for t in extras if t[2] in old]
    anythird=[t for t in extras if votes(t)]
    def add(seq,n,core=floor):
        return unique(core,seq)[:min(12,len(core)+n)]
    for label,seq in [('new',fresh),('old',prior),('either',anythird)]:
        outside=[t for t in seq if t[0] not in p]
        tail=[t for t in seq if price[t]>=100]
        medium=[t for t in seq if 50<=price[t]<100]
        out[label+'One']=add(seq,1)
        out[label+'Out']=add(outside,1)
        out[label+'Big']=add(tail,1)
        out[label+'Two']=add(unique(medium[:1],tail[:1]),2)
        out[label+'All']=add(tail,12)
        out[label+'Swap']=insert(floor,tail)
        out[label+'R']=add([t for t in seq if t[:2]==rev],1)
    out['splitThird']=add(unique([t for t in fresh if price[t]>=100][:1],
                                 [t for t in prior if price[t]>=100][:1]),2)
    out['consensus']=add([t for t in extras if votes(t)==2 and price[t]>=50],2)
    out['shelter']=add(fresh,12,floor[:3]) if new else floor
    out['shelter5']=add(fresh,12,floor[:5]) if new else floor
    out['corePlus']=add([t for t in fresh if price[t]>=50],12)
    out['outsideAll']=add([t for t in fresh if t[0] not in p],12)
    out['tailRev']=add(unique([t for t in fresh if price[t]>=100][:1],
                              [t for t in inverted if t not in floor][:1]),2)
    out['newCap']=add(fresh,3)
    out['priceCore']=add([t for t in fresh if not price[t] or price[t]>=15],12,
                         [t for t in floor if not price[t] or price[t]>=len(floor)] or floor)
    if len(out['priceCore'])<3:out['priceCore']=floor
    out={k:ts for k,ts in out.items() if k in ('full','common','floor','uncapped','third12','old12','mix') or k in SIDE}
    for m,v in out.items():
        assert len(v)==len(set(v)) and set(v)<=set(pool)
        assert m in REF or 3<=len(v)<=12,(m,v)
    return out

def prepare():
    times=box.legacy()
    courses=Courses(fetch('history.gz'))
    wall={d:src.read(ROOT/d/'wall8.json')['races'] for d in (DAY,D2)}
    xx={p.parent.name:src.read(p)['races'] for p in ROOT.glob('*/x20.json')}
    archive=turn.inputs()
    answers={};tickets=[];stats=Counter()
    for d,k,b,q,_,y,_ in chain(rows(),data.current()):
        w=wall.get(d,{}).get(k,{})
        if not y.get('w'):stats['no_return']+=1;continue
        if not q:
            assert not (w.get('mainRunner') and w.get('scenario'))
            stats['no_pair']+=1;continue
        plan=scenario(q['f'],q['a'])
        p=plan['boat']+runner(plan,q['a'],q['dist'])['boat']
        live=bool(w.get('mainRunner') and w.get('scenario') and w.get('live') and w['at']<w['cut']-120)
        if live:assert p==w['scenario']['boat']+w['mainRunner']['boat'] and b==w['p']
        cut=w['cut'] if w else archive[d][k][0]['cut']
        r=xx.get(d,{}).get(k,{})
        t=r.get('methods',{}).get('third',{})
        new=[]
        if r.get('cut')==cut and t.get('live') and 0<t.get('at',0)<cut-120 and t.get('p'):
            new=list(map(str,t['p']))
            assert len(new)==len(set(new))==2 and set(new)<=set('123456')
        g,_=box.oldpick(d,k,cut,times)
        old=g[:2]
        weights,_=box.traits(q,k[:2],p,courses)
        plans=proposals(p,b,weights,new,old)
        stats.update(saved=int(live),new=int(bool(new)),old=int(bool(old)),both=int(bool(old and new)),
                     book=int(all(i[1] for i in weights.values())),over=int(len(plans['uncapped'])>12),
                     under=int(len(plans['uncapped'])<3))
        assert (d,k) not in answers
        tickets.append((d,k,p,live,bool(new),bool(old),plans))
        answers[d,k]=dict(y,day=d,v=k[:2])
    print('LOCK',len(tickets),dict(stats),src.digest(tickets),flush=True)
    assert len(tickets)==4071 and stats['saved']==199
    return tickets,answers

def robust(rs):
    vals=metrics(rs)
    net=Counter()
    for r in rs:net[r[0]]+=r[3]-r[2]
    return vals+[len(set(r[0] for r in rs if r[4]>=10000)),
          round(100*sum(min(r[4],10000)+r[5] for r in rs)/vals[12],2),
          sum(p>0 for p in net.values()),vals[5]-max(net.values())]

def audit():
    frozen,answers=prepare()
    groups=defaultdict(lambda:defaultdict(list))
    sizes=defaultdict(Counter);rev=Counter()
    picked=None
    for d,k,p,live,new,old,plans in sorted(frozen,key=lambda x:x[:2]):
        if d>=SPLIT and picked is None:
            early=groups['early']
            tests={m:robust(early[m]) for m in CANDIDATES}
            ref=tests['floor']
            viable=[m for m,v in tests.items() if v[3]>=ref[3]-2 and v[9]>=ref[9] and v[5]>=ref[5]]
            picked=max(viable,key=lambda m:tests[m][11])
            print('PICK',picked,viable,flush=True)
        y=answers[d,k]
        tags=['all','saved' if live else 'replay','early' if d<SPLIT else 'later',
              'jan' if d>='2027' else 'dec','V'+k[:2]]
        if new:tags.append('new')
        if new and old:tags.append('dual')
        if new and live:tags.append('liveNew')
        if new and old and live:tags.append('liveDual')
        if len(plans['uncapped'])>12:tags.append('over')
        if y['w'][:2]==p[::-1]:rev['possible']+=1
        for m,ts in plans.items():
            r=settle(y,ts)
            if y['w'][:2]==p[::-1] and r[4]:rev[m]+=1
            sizes[m][len(ts)]+=1
            for tag in tags:groups[tag][m].append(r)
    assert metrics(groups['all']['common'])[:6]==[4071,5.99,1588,39.01,80.07,-485920]
    assert len(groups['all']['full'])==4071
    for tag,g in sorted(groups.items()):
        for m,rs in g.items():
            if tag.startswith('V'):
                if m in REF or m in CANDIDATES or m in ('p6','s6','reserve8'):
                    print('SITE',tag,m,*metrics(rs))
                continue
            print('TEST',tag,m,*robust(rs))
    for m in sizes:print('SIZE',m,rev[m],dict(sizes[m]))
    for m in CANDIDATES+['uncapped']:
        days=defaultdict(lambda:[0]*4)
        for a,b in zip(groups['all'][m],groups['all']['floor']):
            z=days[a[0]];z[0]+=a[2];z[1]+=a[3];z[2]+=b[2];z[3]+=b[3]
        draws=[];rng=Random(20270103)
        for _ in range(2000):
            a,b,c,d=map(sum,zip(*rng.choices(list(days.values()),k=len(days))))
            draws.append(round(100*(b/a-d/c),2))
        draws.sort()
        print('CI',m,draws[49],draws[1949])
    for m in CANDIDATES:
        a=groups['all'][m];b=groups['all']['floor']
        periods=Counter()
        for x,y in zip(a,b):periods[x[0]]+=x[3]-x[2]-y[3]+y[2]
        print('DELTA',m,sum(bool(x[4]) and not y[4] for x,y in zip(a,b)),
              sum(bool(y[4]) and not x[4] for x,y in zip(a,b)),
              sum(x[4]>=10000 and not y[4] for x,y in zip(a,b)),
              sum(y[4]>=10000 and not x[4] for x,y in zip(a,b)),
              sum(n>0 for n in periods.values()),sum(n<0 for n in periods.values()),
              sum(periods.values())-max(periods.values()))
    print('PASS',len(frozen),len([t for t in groups if t.startswith('V')]),len(sizes),rev['possible'])
if __name__=='__main__':audit()
