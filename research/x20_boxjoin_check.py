"""Additional pre-race checks. Separately report duplicate third positions and extreme returns."""
from x20_boxjoin import src,features,read
from x20_replay_cash import settle,summary
from collections import Counter,defaultdict
from math import sqrt

def inspect_choices(select):
    raw=read()
    locked=features()
    assert src.digest(raw)=='689ed2904bc4ca8d1f793f6730b832a7aa000faccb9b918d841cb58da5452111'
    assert src.digest(locked)=='898baee01c36f0c98a7281870b1f7bdd60c861c7c4a0d50770316e99c31ed759'
    data={(e['d'],e['k']):e for e in raw}
    decisions=[]
    for d,k,z,g,source,move,card in locked:
        e=data[d,k]
        p=e['pair']
        out,tags,new,prior=select(p,e['b'],e['old'],e['x'],z,g)
        common=out['common']
        all24=out['full']
        # Additional order constraints always apply to forecasts only.
        if new:
            hit=len(set(p)&set(new))
            assert len(out['new24'])==4+6*hit
            tags+=['new'+str(hit),'new'+d,'new'+('dec' if d<'2027' else 'jan')]
            if e['live']:tags+=['newlive']
            if 'dual' in tags:
                tags+=['dualnew'+str(hit)]
                if len(set(new)&set(prior))>0:
                    tags+=['jointInside' if set(p)&set(new)&set(prior) else 'jointOther']
            if 'four' in tags:tags+=['fournew'+str(hit)]
            if hit==1:tags+=['newA' if p[0] in new else 'newB']
        odd=lambda t:z[t][1]
        byprice=lambda t:-(z[t][0]*sqrt(odd(t) or 1))
        def band(pool):return [t for t in pool if 10<=(odd(t) or 0)<100] or pool
        out['thirdBand']=band(out['new24'])
        out['bothBand']=band(out['agree24'])
        out['soft']=sorted(common,key=lambda t:(-(int(t[2] in new)+int(t[2] in prior)),byprice(t),t))[:5]
        out['mid5']=sorted(band(common),key=lambda t:(byprice(t),t))[:5]
        out['mid6']=sorted(band(common),key=lambda t:(byprice(t),t))[:6]
        out['odds4']=sorted(band(common),key=lambda t:(byprice(t),t))[:4]
        out['thirdOne']=sorted(set(common)|set(sorted(set(out['new24'])-set(common),key=lambda t:(byprice(t),t))[:1]))
        out['noband']= [t for t in common if t not in band(common)]
        tags+=['all','early' if d<'2026-12-25' else 'late' if d<'2027' else 'jan']
        if e['live']:tags+=['live']
        if 'dual' in tags:
            tags+=['dualdec' if d<'2027' else 'dualjan']
            if e['live']:tags+=['duallive']
        if 'four0' in tags or 'four1' in tags or 'four2' in tags:
            tags+=['fourall'+('jan' if d>='2027' else 'dec')]
        if 'four0' in tags:
            tags+=['fourzero'+('jan' if d>='2027' else 'dec')]
        if next(iter(z.values()))[1]:tags+=['withbook']
        decisions.append((d,k,tags,{m:out[m] for m in 'full base common new24 agree24 old24 new agree band thirdBand bothBand soft mid5 mid6 odds4 thirdOne noband'.split()}))
    print('LOCKED',len(decisions),src.digest(decisions),flush=True)
    groups=defaultdict(list)
    for d,k,tags,out in decisions:
        e=data[d,k]
        y=dict(e['y'],day=d,v=k[:2])
        bets={m:settle(y,v) for m,v in out.items() if v}
        for tag in tags:groups[tag].append((k,bets))
    for tag,arr in sorted(groups.items()):
        if tag in ('dual','newok','fourdual','all','duallive'):
            for m in ('new24','band','common'):
                top=sorted([(a[m][4],a[m][0],k) for k,a in arr],reverse=True)[:3]
                print('MAX',tag,m,top)
        for m in arr[0][1]:
            if tag.startswith('new20') and m not in ('new24','common'):continue
            if tag not in ('all','newok','dual','fourdual','duallive','live','dualdec','dualjan','early','late','jan','withbook') and m not in ('new24','common','band','agree','full','new','thirdBand'):continue
            r=[a[m] for k,a in arr if m in a]
            if not r:continue
            v=summary(r)
            w=summary([a['full'] for k,a in arr if m in a])[1]
            pos=sum(i[3]>i[2] for i in r)
            daily=Counter()
            for i in r:daily[i[0]]+=i[3]-i[2]
            print('CUT',tag,m,*v,pos,round(100*pos/len(r),2),round(100*v[1]/w,2) if w and m!='base' else '-',
             round(v[3]/100/len(r),2),sum(t>0 for t in daily.values()),round(100*(v[4]-max(i[4] for i in r))/v[3],2))
    print('PASS',len(decisions))
