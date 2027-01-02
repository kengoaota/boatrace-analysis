"""24-way study. All memberships and ticket sets fixed from forecasts before settlement."""
from x20_box_input import read
from x20_replay_cash import row,settle,summary,check_cash
from itertools import permutations
from collections import Counter,defaultdict
from functools import lru_cache
from random import Random

@lru_cache(None)
def tickets(p):
    a,b=p
    g={''.join(t):[] for t in permutations('ABx')}
    for c in '123456':
        if c not in p:
            for label in g:g[label].append(label.translate(str.maketrans('ABx',p+c)))
    t=sum(g.values(),[])
    assert len(set(t))==24
    return t,g
assert set(tickets('12')[0])==set('123 132 213 231 321 312 124 142 214 241 421 412 125 152 215 251 512 521 126 162 216 261 612 621'.split())
assert check_cash()

def designs(e):
    d,k,b,p,s,j,x=e['d'],e['k'],e['b'],e['pair'],e['old'],e['joint'],e['x']
    a,h=p
    t,g=tickets(p)
    methods=dict(box=t,base=b,fix=tickets('12')[0],first=tickets(b[0][:2])[0],ab=[p],
                 lead=g['ABx']+g['AxB'],top=g['ABx']+g['BAx'],before=g['ABx']+g['AxB']+g['xAB'],**g)
    tags=['all','v'+k[:2],('early' if d<'2026-12-25' else 'late' if d<'2027' else d[-2:]),'saved' if e['live'] else 'replay']
    if p in ('12','21'):tags.append('12pair')
    if s:
        f='eq' if h==s else 'diff'
        tags+=[f,tags[2]+f,tags[3]+f]
        methods.update(old=tickets(a+s)[0],aold=[a+s])
        if j:tags+=['cmp'+str(int(s==h))+str(int(j==h))+str(int(j==s))]
    if 'X20' in x and 'pairs' in x:
        u,v=x['X20'],x['pairs']
        same=set(u)&set(v)
        methods.update(new=u,orig=v,inter=sorted(same),union=sorted(set(u)|set(v)),n1=u[:1],o1=v[:1])
        cat=('both' if p in u and p in v else 'new' if p in u else 'orig' if p in v else 'none')
        tags+=['x','x'+cat,'over'+str(len(same)),'xtop'+str(int(u[0]==v[0])),'xsec'+str(int(u[0][1]==v[0][1]))]
        if s:tags+=['x'+f,cat+f]
        if p==u[0]==v[0]:tags+=['top']+(['strict'] if h==s else [])
        if h==u[0][1]==v[0][1]:tags+=['secs']+(['secAll'] if h==s else [])
        if set(u)==set(v):tags+=['same5']
        if p[::-1] in same:tags+=['rev']
        if e['live']:tags+=['lx','lx'+cat]+(['l'+cat+f] if s else [])
        if cat=='both' and h==s:tags+=['full'+tags[2]]
    return methods,tags

def prepare(e):
    m,tags=designs(e)
    y=dict(e['y'],day=e['d'],v=e['k'][:2])
    cash={k:settle(y,v) for k,v in m.items() if v}
    w=y['w']
    assert (set(e['pair'])<=set(w))==(cash['box'][4]>0)
    if y.get('trio'):
        cs=sorted(set(''.join(sorted(t)) for t in m['box']))
        assert len(cs)==4
        cash['trio']=row(y,cs,y['trio'] if ''.join(sorted(w)) in cs else 0)
    e.update(c=cash,t=tags)

def stats(r):
    v=summary(r)
    top=max((a[4] for a in r),default=0)
    return v+[sum(a[3]>a[2] for a in r),sum(a[4]>=10000 for a in r),
              round(100*(v[4]-top)/v[3],2) if r else None,top]

def compare(g,z):
    q=[e for e in z if e['old']]
    if not q:return
    def counts(a,b):
        ct=Counter((int(a(e)),int(b(e))) for e in q)
        return [ct[k] for k in [(1,1),(1,0),(0,1),(0,0)]]
    second=counts(lambda e:e['pair'][1]==e['y']['w'][1],lambda e:e['old']==e['y']['w'][1])
    hit=lambda k:lambda e:e['c'][k][4]>0
    print('PAIR',g,len(q),*second,*counts(hit('box'),hit('old')),*counts(hit('box'),hit('base')))
    if 'new' in z[0]['c'] and all('new' in e['c'] for e in q):
        print('XPAIR',g,len(q),*counts(hit('new'),hit('orig')),
              *counts(lambda e:e['x']['X20'][0][1]==e['y']['w'][1],lambda e:e['x']['pairs'][0][1]==e['y']['w'][1]))
def delta(g,z,flag):
    # Day clusters preserve dependence between methods and within the day's races.
    days=defaultdict(lambda:[0]*6)
    strata=defaultdict(lambda:[0]*6)
    for e in z:
        a=e['c']['box']
        for v in (days[e['d']],strata[e['pair'],e['k'][:2]]):
            i=0 if flag(e) else 3
            v[i]+=1
            v[i+1]+=int(a[4]>0)
            v[i+2]+=a[3]/a[2]
    rng=Random(70102)
    def diff(r):
        n,h,m,b,l,w=map(sum,zip(*r))
        if n and b:return [100*(h/n-l/b),100*(m/n-w/b)]
    q=list(days.values())
    if not diff(q):return
    runs=[d for _ in range(4000) if (d:=diff(rng.choices(q,k=len(q))))]
    print('BOOT',g,len(days),*[round(v,2) for i in range(2) for v in
        [diff(q)[i],sorted(x[i] for x in runs)[len(runs)//40],sorted(x[i] for x in runs)[-len(runs)//40-1]]])
    common=[s for s in strata.values() if s[0]*s[3]]
    if common:
        w=[s[0]*s[3]/(s[0]+s[3]) for s in common]
        print('STRATA',g,len(common),sum(s[0]+s[3] for s in common),
            *[round(sum(diff([s])[i]*b for s,b in zip(common,w))/sum(w),2) for i in range(2)])

rows=read()
groups=defaultdict(list)
for e in rows:
    prepare(e)
    for g in e['t']:groups[g].append(e)
print('SHAPES',Counter((len(e['x']['X20']),len(e['x']['pairs'])) for e in groups['x']))
print('CHECK',len(groups['eq']),len(groups['diff']),len(groups['saved']),len(groups['x']))
for g in 'top strict same5 secs secAll botheq neweq origeq noneeq'.split():print('SIZE',g,len(groups[g]))
for g,z in sorted(groups.items()):
    if not z:continue
    ms='box'
    if g in ('all','saved','early','late','01','02','12pair'):
        ms+=' base fix first trio top lead before ab'
        if g in ('all','saved'):ms+=' ABx AxB BAx BxA xAB xBA'
    if g in ('eq','diff','savedeq','saveddiff','lateeq','latediff','earlyeq','earlydiff','replayeq','replaydiff','01eq','01diff','02eq','02diff'):
        ms+=' old ab aold base trio'
    if g.startswith(('x','over','both','orig','new','none','top','strict','sec','same','rev','lx','lbo','full')):
        ms+=' new orig'
        if g in ('x','xboth','botheq','xnew','xorig','xnone','lx','strict','top','xsec1','xsec0','xtop0','xtop1'):
            ms+=' inter union n1 o1 trio base'
    for m in ms.split():
        r=[e['c'][m] for e in z if m in e['c']]
        if r:print('RES',g,m,*stats(r))
    if not g.startswith('v'):compare(g,z)
    if g in ('all','eq','diff','saved','botheq','bothdiff','x','xboth','xnone','xorig','xnew','lx','strict','top','lbotheq'):
        dd=defaultdict(list)
        for e in z:dd[e['d']].append(e['c']['box'])
        print('DAILY',g,*(d[-5:]+'='+str(summary(s)[6]) for d,s in sorted(dd.items())))
        print('COMMON',g,*stats([e['c']['box'] for e in z if 'trio' in e['c']]))
        print('CLEAR',g,*stats([e['c']['box'] for e in z if not e['y']['refund']]))
delta('agreement',groups['eq']+groups['diff'],lambda e:e['old']==e['pair'][1])
delta('both',groups['x'],lambda e:'xboth' in e['t'])
delta('full',groups['x'],lambda e:'botheq' in e['t'])
assert len(groups['all'])==sum(len(groups['v%02d'%j]) for j in range(1,25))
assert sum(len(groups[s]) for s in ('xboth','xnew','xorig','xnone'))==len(groups['x'])
print('VERIFIED',len(rows))

# Exploratory follow-up. Count agreement with the main second. Use the first
# pair as displayed in each saved X20 list, without re-ranking.
def paired(z):
    return [sum(e['pair'][1]==e['y']['w'][1] for e in z),sum(e['old']==e['y']['w'][1] for e in z)]
def diagnostics(g,z):
    print('SUB',g,len(z),*paired(z))
    if not z:return
    for m in ('box','trio','base','ab','ABx','new','orig','inter','lead','top','before'):
        rs=[e['c'][m] for e in z if m in e['c']]
        if rs:print('RES',g,m,*stats(rs))
    for m in ('box','trio','new'):
        dd=defaultdict(list)
        for e in z:
            if m in e['c']:dd[e['d']].append(e['c'][m])
        print('SUBDAY',g,m,*(str(k[5:])+'='+','.join(map(str,summary(v)[:2]+[summary(v)[6]])) for k,v in sorted(dd.items())))
sub=defaultdict(list)
for e in groups['x']:
    u,v=e['x']['X20'][0],e['x']['pairs'][0]
    h=e['pair'][1]
    n=sum(s==h for s in (e['old'],u[1],v[1]))
    sub['vote'+str(n+1)].append(e)
    sub['bits'+''.join(str(int(s==h)) for s in (e['old'],u[1],v[1]))].append(e)
    if n==3:
        sub['dec4' if e['d']<'2027' else 'jan4'].append(e)
        if e['live']:sub['live4'].append(e)
    else:sub['other4'].append(e)
    if 'botheq' not in e['t']:sub['otherfull'].append(e)
    if 'xboth' in e['t']:sub['both4' if n==3 else 'bothRest'].append(e)
for g in ['vote1','vote2','vote3','vote4','dec4','jan4','live4','other4','otherfull','both4','bothRest']+sorted(k for k in sub if k.startswith('bits')):
    diagnostics(g,sub[g])
for g in ('botheq','strict','x','bothdiff','xboth'):diagnostics(g,groups[g])
delta('second4',groups['x'],lambda e:'secAll' in e['t'])
def effect(g,z,fn):
    q=defaultdict(lambda:[0,0])
    for e in z:
        a=q[e['d']]
        a[0]+=fn(e)
        a[1]+=1
    rng=Random(944)
    def mean(t):
        a,n=map(sum,zip(*t))
        return 100*a/n
    r=list(q.values())
    b=sorted(mean(rng.choices(r,k=len(r))) for _ in range(4000))
    print('EFFECT',g,len(z),round(mean(r),3),round(b[100],3),round(b[-101],3))
dis=groups['diff']
effect('second',dis,lambda e:(e['pair'][1]==e['y']['w'][1])-(e['old']==e['y']['w'][1]))
effect('placed',dis,lambda e:(e['c']['box'][4]>0)-(e['c']['old'][4]>0))
effect('paid',dis,lambda e:(e['c']['box'][3]-e['c']['old'][3])/2400)
for g in ['all','saved','eq','diff','secAll','botheq','x']:
    z=groups[g]
    totals=Counter((int(e['c']['box'][4]>0),int(e['c']['base'][4]>0)) for e in z)
    print('NET',g,*[totals[i] for i in ((1,1),(1,0),(0,1),(0,0))],sum(e['c']['box'][4]>0 and e['c']['box'][3]==2400 for e in z),
          sum(e['c']['box'][4]>0 and e['c']['box'][3]<2400 for e in z),sum(e['c']['box'][3]==2400 for e in z))
from x20_box_extra import extra
extra(rows,tickets)
