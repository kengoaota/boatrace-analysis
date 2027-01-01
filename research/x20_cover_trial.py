from collections import Counter,defaultdict
from random import Random
from x20_prior_test import slate,racers
from x20_prior_scenario import scenario
from x20_cross_trial import bytime
from x20_cover_head import heads
from x20_replay_cash import settle,summary
from x20_scene_source import digest

def proposals(base,q):
    f=q['f']
    a=q['a']
    s=scenario(f,a)
    line=f['line']
    options={m:heads(f,m) for m in ('win','old','tuned','blend')}
    variants={'base':base}
    for mode,h in options.items():
        ref=q['dist']
        lead=h['order'][0]
        other=h['outside']
        assert sorted(h['order'])==list('123456')
        missing=not any(t[0]==other for t in base)
        absent=not any(t[0]==lead for t in base)
        add=max((t for t in sorted(ref) if t[0]==other),key=ref.get)
        slot=base[-1]
        p=h['prob'][h['order'].index(other)]
        for kind,cond in [('head',absent and lead==other),('cover',missing),('pressure',missing and p>=.18),
                          ('near',missing and ref[add]>=ref[slot]*.85)]:
            variants[mode+'-'+kind]=base[:-1]+[add] if cond else base
    assert all(len(g)==len(set(g))==8 for g in variants.values())
    return s,options,variants

def main():
    rows=slate()
    locked=[proposals(p,q) for d,k,p,q,info,y in rows]
    print('RANKLOCK',digest(locked))
    stats=defaultdict(Counter)
    bags=defaultdict(list)
    switch=Counter()
    for (d,k,base,q,_,y),(s,options,variants) in zip(rows,locked):
        if not y.get('w'):continue
        event=dict(y,day=d,v=k[:2])
        w=y['w'][0]
        for method,plan in variants.items():
            for tag in bytime(d):
                bags[tag,method].append(settle(event,plan))
                switch[tag,method]+=plan!=base
        if not racers(y) or not y['style']:continue
        line=q['line']
        a=q['a']
        for mode,h in options.items():
            r=h['order']
            b=h['outside']
            if r[0]!=line[0]:assert b==r[0]
            z=Counter(n=1,scenario=w==s['boat'],first=w==r[0],both=w in r[:2],
                      oldboth=w in (line[0],a['boat']),alert=w==a['boat'],outside=w==b,
                      original=w==a['boat'] and a['move']==y['style'],exact=w==b and h['move']==y['style'],
                      alt=w in (a['boat'],b),inwin=w==line[0],loss=sum((p-int(i==w))**2 for i,p in zip(r,h['prob'])),
                      confidence=h['prob'][0],newwin=w==r[0] and w!=s['boat'],lostwin=w!=r[0] and w==s['boat'],
                      headswitch=r[0]!=s['boat'],missing=not any(t[0]==r[0] for t in base))
            for tag in bytime(d)+([d,k[:2]] if d<'2027' else []):stats[tag,mode].update(z)
    for (tag,m),z in sorted(stats.items()):
        if not tag.isalpha():continue
        print('HEADS',tag,m,*(z[x] for x in 'n scenario first oldboth both alert outside original exact alt inwin newwin lostwin headswitch missing'.split()),round(z['loss']/z['n'],5),round(z['confidence'],1))
    assert stats['dec','win']['original']==420
    for m in ('win','tuned','old','blend'):
        for before,after in [('scenario','first'),('oldboth','both'),('alert','outside')]:
            stats2=[v for (name,kind),v in stats.items() if kind==m and len(name)==10]
            rnd=Random(20270101)
            def draw():
                group=rnd.choices(stats2,k=len(stats2))
                return round(100*sum(z[after]-z[before] for z in group)/sum(z['n'] for z in group),2)
            b=sorted(draw() for j in range(3000))
            diff=[z[after]-z[before] for (name,kind),z in stats.items() if kind==m and len(name)==2]
            print('STRATA',m,after,b[74],b[2924],sum(d>0 for d in diff),sum(d<0 for d in diff))
    for (tag,name),b in bags.items():
        z=summary(b)
        print('COST',tag,name,switch[tag,name],z[0],z[1],z[2],z[6],z[7],z[5])
    for (k,m),z in sorted(stats.items()):
        if len(k)==2 and m=='blend':print('VENUES',k,*(z[x] for x in 'n scenario first oldboth both alert outside'.split()))
if __name__=='__main__':main()
