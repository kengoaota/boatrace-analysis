"""Experiment on the sealed order-24 ledger. Prediction functions receive no winner or payment."""
from collections import defaultdict,Counter
from math import sqrt
from random import Random
from x20_boxjoin import features,read,src
from x20_replay_cash import settle,summary

def select(p,b,old,x,z,g):
    a,h=p
    all24=sorted(z)
    both=[t for t in b if t in z] or [t for t in all24 if t.startswith(p)]
    new=list(map(str,x.get('third',[])))
    prior=g[:2]
    two=bool(new and prior)
    equal=h==old
    agree4=bool(equal and x.get('X20') and x.get('pairs') and h==x['X20'][0][1]==x['pairs'][0][1])
    if new:assert len(new)==len(set(new))==2 and set(new)<=set('123456')
    joint=set(new)&set(prior)
    union=set(new)|set(prior)
    votes=lambda t:int(t[2] in new)+int(t[2] in prior)
    prob={t:s[0] for t,s in z.items()}
    value={t:v*sqrt(o or 1) for t,(v,o,_,_) in z.items()}
    style={t:v*r*f for t,(v,_,r,f) in z.items()}
    rider={t:v*sqrt(o or 1)*r*f for t,(v,o,r,f) in z.items()}
    jointscore={t:rider[t]*(1+.25*votes(t)) for t in all24}
    def rank(w,ts=all24):return sorted(ts,key=lambda t:(-w[t],t))
    def cond(w):
        target=.60*sum(w.values())
        cum=0
        ranked=rank(w)
        for i,t in enumerate(ranked,1):
            cum+=w[t]
            if cum>=target:break
        return ranked[:min(12,max(3,i))]
    out=dict(full=all24,base=b,common=both)
    for label,w in [('p',prob),('value',value),('style',style),('rider',rider),('joined',jointscore)]:
        for n in [5,6]:out[label+str(n)]=rank(w)[:n]
        out[label+'flex']=cond(w)
    for name,boats in [('new',new),('old',prior),('old3',g),('agree',joint),('either',union),('agree3',set(new)&set(g))]:
        use=bool(boats) and (name not in ('agree','either','agree3') or two)
        matched=[t for t in both if t[2] in boats] if use else []
        out[name]=matched or both
        out[name+'24']=[t for t in all24 if t[2] in boats] if use else both
        out[name+'5']=sorted(rank(value),key=lambda t:t[2] not in boats)[:5] if use else rank(value)[:5]
    out['score5']=rank(jointscore,both)[:5]
    out['cheap5']=rank(value,both)[:5]
    out['guide']=([t for t in both if t[2] in joint] or [t for t in both if t[2] in union] or both) if two else both
    out['step']=rank(jointscore,both)[:(min(8,len(both)) if agree4 else 6 if equal else 4)]
    out['band']=rank(value,[t for t in both if 10<=(z[t][1] or 0)<100] or both)
    out['thirdoutside']=[t for t in both if (set(t)-set(p))&joint] or both
    tags=[]
    if new:tags+=['newok']
    if g:tags+=['oldok']
    if agree4:tags+=['four']
    if two:
        n=str(len(joint))
        tags+=['dual','share'+n,'order'+str(int(new==prior)),'top'+str(int(new[0]==prior[0])),
               ('eq' if equal else 'diff')+n,'touch'+str(int(bool(set(p)&joint)))]
        if joint:tags+=['hitchoice' if any(t[2] in joint for t in both) else 'nochoice']
        if agree4:
            tags+=['fourdual','four'+n,'fourtop'+str(int(new[0]==prior[0]))]
            if joint:tags+=['fourover']
        if equal:tags+=['eqdual']
    return out,tags,new,prior

def measure(g,bag):
    rs=[r for r,c in bag]
    totals=[v['full'] for v in rs]
    full=summary(totals)
    if g=='all':
        assert full[:6]==[4001,2265,56.61,9602400,6735500,-2866900]
        assert summary([r['common'] for r in rs])[:6]==[4001,1560,38.99,2392900,1918970,-473930]
    print('DIAG',g,len(rs),*map(sum,zip(*(c for r,c in bag))))
    for m in rs[0]:
        show='common full base agree either new old guide joined5 rider5 step'.split()
        if g in ('all','dual','duallive','dualdec','dualjan','fourdual','share1','share2','share0','early','late','jan','live'):show=list(rs[0])
        if g.startswith(('move','v_','book','card')):show='common full p5 style5 value5 rider5 joined5'.split()
        if m not in show:continue
        r=[v[m] for v in rs]
        b=summary(r)
        pos=sum(i[3]>i[2] for i in r)
        daily=Counter()
        for i in r:daily[i[0]]+=i[3]-i[2]
        print('CUT',g,m,*b,pos,round(100*pos/len(r),2),round(100*b[1]/full[1],2) if full[1] and m!='base' else '-',
             round(b[3]/100/len(r),2),sum(t>0 for t in daily.values()),round(100*(b[4]-max(i[4] for i in r))/b[3],2))

def bootstrap(g,bag,m,c):
    days=defaultdict(lambda:[0]*8)
    for z,_ in bag:
        a,b=z[m],z[c]
        key=days[a[0]]
        for j,x in enumerate([1,int(a[4]>0)-int(b[4]>0),int(a[3]>a[2])-int(b[3]>b[2]),a[2],a[3],b[2],b[3],a[3]-a[2]-b[3]+b[2]]):key[j]+=x
    def calc(items):
        n,h,p,s,t,u,v,r=map(sum,zip(*items))
        return 100*h/n,100*p/n,100*(t/s-v/u),r/n
    vals=list(days.values())
    rnd=Random(20270102)
    runs=[calc(rnd.choices(vals,k=len(vals))) for i in range(3000)]
    print('DIF',g,m,c,*[round(v,2) for i,b in enumerate(calc(vals)) for v in (b,sorted(a[i] for a in runs)[75],sorted(a[i] for a in runs)[2924])])

def study():
    raw=read()
    assert src.digest(raw)=='689ed2904bc4ca8d1f793f6730b832a7aa000faccb9b918d841cb58da5452111'
    feat=features()
    assert src.digest(feat)=='898baee01c36f0c98a7281870b1f7bdd60c861c7c4a0d50770316e99c31ed759'
    data={(e['d'],e['k']):e for e in raw}
    fixed=[]
    for d,k,z,g,source,move,card in feat:
        e=data[d,k]
        out,tags,new,prior=select(e['pair'],e['b'],e['old'],e['x'],z,g)
        assert all(set(t)<=set(z) for m,t in out.items() if m!='base')
        tags+=['all','early' if d<'2026-12-25' else 'late' if d<'2027' else 'jan','move'+move,
               'book'+str(int(bool(next(iter(z.values()))[1]))),'card'+str(int(card)),'v_'+k[:2]]
        if 'dual' in tags:
            w='dec' if d<'2027' else 'jan'
            tags+=['dual'+w,'dual'+d,'s'+str(len(set(new)&set(prior)))+w]
        if e['live']:tags+=['live']+[s+'live' for s in tags if s in ('dual','fourdual','four','fourover','share0','share1','share2')]
        fixed.append((d,k,out,tags,new,prior,g))
    print('LOCKED',len(fixed),src.digest(fixed),flush=True)
    bags=defaultdict(list)
    sample=False
    for d,k,out,tags,new,prior,g in fixed:
        e=data[d,k]
        y=dict(e['y'],day=d,v=k[:2])
        results={m:settle(y,t) for m,t in out.items()}
        r=y['w'][2]
        u,v=r in new,r in prior
        c=(u,v,r in g,u and v,u and not v,v and not u,r in new[:1],r in prior[:1],out['common']!=out['agree'],
           out['common']!=out['guide'],int(r in (set(new)&set(prior))),r in (set(new)|set(prior)))
        if not sample and e['live'] and 'dual' in tags and set(new)&set(prior) and out['agree']!=out['common'] and len(out['agree'])>=2:
            print('EXAMPLE',d,k,e['pair'],new,g,out['common'],out['agree'])
            sample=True
        for tag in tags:bags[tag].append((results,c))
    for tag,bag in sorted(bags.items()):measure(tag,bag)
    for g in ['all','dual']:
        for m,c in [('style5','p5'),('rider5','value5'),('joined5','rider5'),('step','common')]:bootstrap(g,bags[g],m,c)
    for m in ('agree','new','old','either','guide','score5','band'):bootstrap('dual',bags['dual'],m,'common')
    print('PASS',len(fixed))
if __name__=='__main__':
    import sys
    if '--primary' in sys.argv:study()
    elif "--overlap" not in sys.argv:
        from x20_boxjoin_tail import run
        run(select)
    else:
        from x20_boxjoin_check import inspect_choices
        inspect_choices(select)
