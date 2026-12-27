"""Read-only decision replay. The decision function never takes the current finish.
Only the T-7 training example of a past race can enter a later day's fit.
Fixed training isolates the effect of advancing the decision time.
"""
from collections import Counter,defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
import hashlib,json,gzip
from podium_models_20261227 import make_features,posterior,distribution,PREFIX,np,order
from x20_preflight import checks,score_shadow
from x20_shadow_direction import direction
from axis_stops_caps_20261227 import compare,settle,summary,emit
MINUTES=(10,8,7,5,2)
MODES='pairs flip trained2 base overlay safe single variable two top2 second skipsecond'
def score(z,methods=MODES):
    return {m:summary([settle(e,e[m]) for e in z if e.get(m)]) for m in methods.split()}
def get_rows():
    allrows=[]
    for p in ['old.gz','last.gz']:
        b=Path(p).read_bytes()
        emit('sha_'+p,hashlib.sha256(b).hexdigest())
        allrows.extend(json.loads(gzip.decompress(b)))
    assert len(set((r['day'],r['k']) for r in allrows))==len(allrows)
    assert all(r['settled'] is None or r['settled']>r['cut'] for r in allrows)
    emit('population',[len(allrows),len(set(r['v'] for r in allrows)),len(set(r['day'] for r in allrows))])
    return sorted(allrows,key=lambda x:x['cut'])

def choose(obs,kind,pred,counts):
    p,t=obs['pairs'],obs['t']
    d={k:[] for k in MODES.split()}
    d.update(active=False,dual=False,ready=False,band='missing',exactband='missing',hist=counts,valid=False)
    if not p:return d
    o2,o3=obs['od2'],obs['od3']
    if o2:
        lo=min(o2['1'+j] for j in '23456')
        d['exactband']='ge35' if lo>=3.5 else 'lt35'
    if o3:
        lo=min(o3.values())
        d['band']='le8' if lo<=8 else 'to10' if lo<=10 else 'mid' if lo<30 else 'high'
    mode=obs['mode']
    d.update(pairs=p,flip=direction(p,mode,o2,o3)[0]['flip'],trained2=order(pred[1])[:5])
    if not t:return d
    tri=order(pred[2])
    q=score_shadow(p,mode,t[0],counts,o2,o3,tri[0])
    base=q['three_original']
    if not base:return d
    history=min(n for n,h in counts.values())>=3
    active=kind=='saved' and mode=='third_place_marginal_fallback' and history
    ready=active and obs['file']
    dual=ready and obs['explicit']
    tail=[a+t[0] for a in p[2:] if t[0] not in a]
    seq=list(dict.fromkeys([tri[0]]+tail))
    one=seq[:1];two=seq[:2]
    variable=seq[:min(len(base),2)]
    assert not active or variable==q['three_mix']
    d.update(active=active,ready=ready,dual=dual,valid=True,base=base,overlay=variable if active else base,
             safe=variable if dual else base,history=history,single=one,variable=variable,two=two,top2=tri[:2],
             second=variable[1:],skipsecond=two[len(variable):],available2=two[1:],all2=two[1:],
             trainsecond=tri[1:2],vote=q['votes'],third=t[0],cap=q['cap'])
    return d

def replay(rows):
    train=[[] for _ in range(3)];target=[[] for _ in range(3)]
    waiting=[];venue=defaultdict(lambda:[Counter(),Counter(),Counter()])
    out={m:{} for m in MINUTES};training={}
    for day,g in groupby(rows,key=lambda x:x['day']):
        midnight=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        pending=[]
        for h in waiting:
            if not h['settled'] or h['settled']>midnight:pending.append(h);continue
            assert h['day']<day
            for j,(a,y) in enumerate(h['example']):
                train[j].append(a);target[j].append(y);venue[h['v']][j][h['w'][j]]+=1
        waiting=pending
        weights=[]
        for j in range(3):
            M=np.stack(train[j]) if train[j] else np.empty((0,6-j,19))
            weights.append(posterior(M,np.asarray(target[j],dtype=int),True))
        training[day]=len(train[0]);logs=defaultdict(list)
        for r in g:
            v=r['v'];key=(day,r['k']);ex=None;cache={}
            for m in MINUTES:
                o=r['windows'][str(m)]
                assert o['decision']==r['cut']-60*m
                prior=[h for h in logs[m,v] if h['settled'] and h['settled']<=o['decision']]
                assert all(h['decision']<o['decision'] for h in prior)
                counts={i:(sum(i in h['hits'] for h in prior),sum(h['hits'].get(i,0) for h in prior)) for i in 'FET'}
                inp={k:o[k] for k in ['entry','ex','od2','od3']}
                token=json.dumps(inp,separators=(',',':'))
                if token not in cache:
                    X,C=make_features(inp,venue[v])
                    cache[token]=X,C,distribution(X,C,weights)
                X,C,fit=cache[token]
                e=choose(o,r['kind'],fit,counts)
                choose_challengers(o,r['kind'],fit,e)
                if m==7:ex=(X,C)
                hits={};w=r['w']
                if o['ax']:
                    f,b=o['ax']
                    hits.update(F=all(i in w for i in f),E=all(i not in w for i in b))
                if o['t']:hits['T']=w[2] in o['t']
                e.update({k:r[k] for k in ('day','v','k','w','pay','pay2','settled','kind')})
                e.update(key=(day,v),hits=hits,decision=o['decision'],ex=bool(o['ex']),od2=bool(o['od2']),od3=bool(o['od3']),mode=o['mode'])
                logs[m,v].append(e);out[m][key]=e
            X,C=ex;example=[]
            for j in range(3):
                ix=PREFIX[j].index(r['w'][:j])
                example.append((X[j][ix].copy(),C[j][ix].index(r['w'][j])))
            waiting.append(dict(day=day,v=v,settled=r['settled'],w=r['w'],example=example))
    emit('training',training)
    return out
def bytime(out):
    emit('supply',{m:[sum(bool(e.get(k)) for e in x.values()) for k in ('pairs','valid','history','active','ready','dual','ex','od2','od3')] for m,x in out.items()})
    for flag in ('pairs','valid','active','ready','dual'):
        group={m:{k for k,e in w.items() if e[flag]} for m,w in out.items()}
        common=set.intersection(*group.values())
        co82=group[8]&group[2]
        methods='pairs flip trained2' if flag=='pairs' else 'base overlay safe' if flag=='valid' else 'flip base single variable'
        name='flip' if flag=='pairs' else 'overlay' if flag=='valid' else 'variable'
        result={}
        for m in MINUTES:
            get=lambda subset:[out[m][k] for k in sorted(subset)]
            result[m]=[score(get(group[m]),methods),score(get(common),methods),score(get(co82 & group[m]),methods)]
        emit('time_'+flag,result)
        for m in [10,7,5,2]:
            shared=sorted(group[8]&group[m]);z=[]
            for k in shared:
                e=out[8][k];f=out[m][k]
                z.append(dict(e,other=f[name],chg=set(e[name])!=set(f[name])))
            diff=[e for e in z if e['chg']]
            extras=score([out[m][k] for k in group[m]-group[8]],name)[name]
            missing=score([out[8][k] for k in group[8]-group[m]],name)[name]
            b=[len(shared),len(diff),score(diff,name+' other'),extras,missing]
            if m==2:
                b+=[compare(z,'other',name)]
            emit('delta_'+flag+str(m),b)
    z=list(out[7].values())
    emit('recheck',[score(z,'pairs flip base overlay safe'),score([e for e in z if e['dual']],'base variable flip')])
    emit('lastDay',{m:score([e for e in w.values() if e['day']=='2026-12-27' and e['ready']],'flip variable') for m,w in out.items()})

def simulate_venue(z):
    # Predefined bands, only venue outcomes confirmed before the next midnight.
    # No choice based on the current race or on its final odds.
    h=defaultdict(list);pending=[];valid=[]
    for day,group in groupby(z,key=lambda e:e['day']):
        at=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        future=[]
        for e in pending:
            if not e['settled'] or e['settled']>at:future.append(e);continue
            h[e['v'],e['exactband']].append(e)
        pending=future
        for e in group:
            if not e['pairs'] or not e['od2']:continue
            hist=h[e['v'],e['exactband']]
            f=e['flip'] if e['exactband']=='ge35' else e['pairs']
            e['switch']=f
            e['usevenue']=len(hist)>=20
            prev=score(hist,'pairs flip')
            e['venuepick']=e['flip'] if e['usevenue'] and prev['flip'][4]>prev['pairs'][4] else e['pairs']
            e['skip']=e['flip'] if e['usevenue'] and prev['flip'][6]>=100 else []
            e['bet35']=e['flip'] if e['exactband']=='ge35' else []
            e['fixed35']=e['pairs'] if e['exactband']=='ge35' else []
            valid.append(e);pending.append(e)
    methods='pairs flip switch venuepick bet35 fixed35 skip'
    emit('price8',score(valid,methods))
    emit('priceWarm',score([e for e in valid if e['usevenue']],methods))
    emit('priceCI',{m:compare(valid,m) for m in ('flip','bet35','fixed35')})
    emit('venueOdds',{v:score([e for e in valid if e['v']==v],'fixed35 bet35') for v in sorted(set(e['v'] for e in z))})
    emit('priceBand',{k:score([e for e in valid if e['exactband']==k],'pairs flip trained2 venuepick') for k in ('ge35','lt35')})
    emit('priceStrict',{k:score([e for e in valid if e['exactband']==k and e['dual']],'pairs flip trained2') for k in ('ge35','lt35')})
    emit('priceByEra',{k:score([e for e in valid if (e['day']<'2026-12-24')==k],methods) for k in [True,False]})

def secondary(z):
    eligible=[e for e in z if e.get('history')]
    strict=[e for e in eligible if e['dual']]
    methods='base single variable two top2 second skipsecond trainsecond'
    def diag(sel):
        q=score(sel,methods)
        assert q['single'][3]+q['second'][3]==q['variable'][3]
        assert q['single'][4]+q['second'][4]==q['variable'][4]
        assert q['variable'][4]+q['skipsecond'][4]==q['two'][4]
        assert q['variable'][3]+q['skipsecond'][3]==q['two'][3]
        return q
    for key,h in [('hist',eligible),('old',[e for e in eligible if e['day']<'2026-12-24']),('later',[e for e in eligible if e['day']>='2026-12-24']),('active',[e for e in eligible if e['active']]),('dual',strict)]:
        emit('tickets_'+key,diag(h))
        emit('unc_'+key,compare(h,'single','variable'))
    for key,h in [('hist',eligible),('dual',strict)]:
        emit('band_'+key,{k:score([e for e in h if e['band']==k],'single variable second skipsecond') for k in ['le8','to10','mid','high','missing']})
        emit('votes_'+key,{k:score([e for e in h if e['vote']==k],'single variable second skipsecond') for k in range(4)})
        emit('risk_'+key,{k:sorted([(e['pay'],e['day'],e['k'],e['w']) for e in h if e['w'] in e[k]],reverse=True)[:5] for k in ['second','variable','skipsecond']})
    emit('venue3',{v:score([e for e in eligible if e['v']==v],'single variable second') for v in sorted(set(e['v'] for e in z))})
    emit('days',{day:score([e for e in eligible if e['day']==day],'single variable second') for day in sorted(set(e['day'] for e in eligible))})
    emit('strictDays',{day:score([e for e in strict if e['day']==day],'single variable second flip') for day in sorted(set(e['day'] for e in strict))})
def main():
    assert checks()
    out=replay(get_rows())
    bytime(out)
    z=list(out[8].values())
    simulate_venue(z)
    secondary(z)
    emit('complete',True)
def stress(z,m):
    z=[e for e in z if e.get(m)]
    scored=score(z,m)[m];s,g=scored[3:5];a=Counter();b=Counter()
    won=[]
    for e in z:
        _,_,c,r=settle(e,e[m])
        a[e['day']]+=r-c;b[e['v']]+=r-c
        if r:won.append((r,e['day'],e['k']))
    won.sort(reverse=True)
    if not s:return [scored]
    def drop(hist,field):
        k=max(hist,key=hist.get)
        return [k,hist[k],score([e for e in z if e[field]!=k],m)[m][6],sum(i>0 for i in hist.values()),len(hist)]
    return [scored,won[:3],round((g-sum(r for r,_,_ in won[:1]))*100/s,2),drop(a,'day'),drop(b,'v'),compare(z,m)]
def freeze(out):
    # Only fill an uncovered race. Once a selection exists, it never changes.
    for flag,m in [('valid','safe'),('dual','variable'),('pairs','flip')]:
        timing={}
        for times in [(8,),(8,7),(8,5),(8,7,5),(8,7,5,2),(10,8),(10,8,7,5)]:
            picks=[];extra=[];n=Counter()
            for k in out[8]:
                for t in times:
                    r=out[t][k]
                    if r[flag]:
                        picks.append(r);n[t]+=1
                        if t!=times[0]:extra.append(r)
                        break
            timing['/'.join(map(str,times))]=[dict(n),score(picks,m)[m],score(extra,m)[m],[(e['day'],e['k'],e['pay']) for e in extra if m!='flip' and e['w'] in e[m]]]
        emit('freeze_'+flag,timing)
    common=[k for k,e in out[8].items() if e['valid'] and out[2][k]['valid']]
    emit('amountCommon',{m:score([out[m][k] for k in common],'base safe') for m in (8,7,5,2)})
    for m in (8,5,2):
        amount=[e for e in out[m].values() if e['valid']]
        emit('fullRisk'+str(m),stress(amount,'safe'))
def refinement(out):
    z=list(out[8].values())
    h=[e for e in z if e.get('history')]
    for e in h:
        e['unanimous']=e['single']+(e['second'] if e['vote']==3 else [])
        e['market']=e['single']+(e['second'] if e['od3'] else [])
        e['prior1']=e['base'][:1]
        e['base2']=e['base'][1:]
        e['concur']=e['second'] if e['vote']==3 else []
        e['double']=e['second'] if e['vote']==2 else []
        e['alt']=e['single']+e['base2'] if e['single']!=e['base2'] else e['variable']
        e['pooled']=e['single']+e['trainsecond'] if e['second'] else e['single']
        e['model2']=e['pooled'][1:]
        e['rank2']=e['variable'][1:] if e['third']==e['single'][0][-1] else []
        e['opp2']=e['variable'][1:] if e['third']!=e['single'][0][-1] else []
        assert len(e['alt'])==len(e['variable'])==len(e['base'])==len(e['pooled'])
    ms='prior1 base2 base single variable unanimous market pooled alt model2 rank2 opp2 double concur'
    for tag,sub in [('all',h),('early',[e for e in h if e['day']<'2026-12-24']),('recent',[e for e in h if e['day']>='2026-12-24']),('checked',[e for e in h if e['dual']])]:
        emit('choices_'+tag,score(sub,ms))
    emit('unanimousWins',[(e['day'],e['k'],e['pay'],e['band']) for e in h if e['w'] in e['concur']])
    emit('thirdRisk',{m:stress(h,m) for m in ['concur','double','second','unanimous','variable','base','pooled']})
    emit('caps',{k:score([e for e in h if e['mode']==k],'single variable base second') for k in sorted(set(e['mode'] for e in h))})
    p=[e for e in z if e['pairs'] and e['od2']]
    for e in p:
        e['allflip']=[i[::-1] for i in e['pairs']]
        e['all35']=e['allflip'] if e['exactband']=='ge35' else []
    emit('trueflip',score(p,'pairs flip allflip all35'))
    emit('priceMode',{k:score([e for e in p if e['mode']==k],'pairs flip allflip bet35 fixed35 skip') for k in sorted(set(e['mode'] for e in p))})
    emit('priceGuard',{m:stress(p,m) for m in ['skip','bet35','all35','fixed35','venuepick']})
    # Use comparable data only to make the former venue filter stricter.
    # Never pool different X20 source modes when estimating past venue return.
    for n in (10,20,30):
        history=defaultdict(list)
        for e in p:
            t=datetime.fromisoformat(e['day']+'T00:00:00+09:00').timestamp()
            group=history[e['v'],e['exactband'],e['mode']]
            prev=[x for x in group if x['settled'] and x['settled']<=t]
            ok=len(prev)>=n and score(prev,'flip')['flip'][6]>=100
            e['matched']=e['flip'] if ok else []
            e['matched35']=e['bet35'] if ok else []
            group.append(e)
        emit('modeVenue'+str(n),score(p,'matched matched35'))
    emit('smallVenue',[(e['day'],e['k'],e['exactband'],settle(e,e['skip'])[3]) for e in p if e['skip']])
    emit('gate8',{m:score([e for e in h if e.get('dual') and e['vote']==m],'base single variable second') for m in range(4)})
def confirm():
    assert checks()
    out=replay(get_rows())
    z=list(out[7].values())
    assert score(z,'pairs')['pairs'][:6]==[2459,1553,63.16,1229500,1019330,-210170]
    assert score(z,'base')['base'][:6]==[2452,129,5.26,402500,467720,65220]
    assert score([e for e in z if e['dual']],'variable')['variable'][:6]==[189,26,13.76,21200,22750,1550]
    simulate_venue(list(out[8].values()))
    freeze(out)
    refinement(out)
    emit('complete',True)

def ticket_bands(out,rows):
    from random import Random
    books={(r['day'],r['k']):r['windows']['8']['od3'] for r in rows}
    hist=[e for e in out[8].values() if e.get('history')]
    for e in hist:
        tail=[p+e['third'] for p in e['pairs'][2:] if e['third'] not in p]
        assert tail and e['base']==tail[:len(e['base'])]
        e['old']=tail[1:2]
        e['accepted']=e['old'] if len(e['base'])==2 else []
        e['declined']=e['old'] if len(e['base'])==1 else []
        e['first']=e['base'][:1]
        e['blend']=e['single']+e['accepted'] if e['accepted']!=e['single'] else e['variable']
        e['paired2']=e['blend'][1:]
        e['only']=e['first'] if e['accepted'] else []
        e['marginal']=e['variable'][1:]
        e['available']=bool(e['old'])
        e['acceptedFirst']=e['first'] if e['accepted'] else []
        e['notChosenFirst']=e['first'] if e['declined'] else []
        e['rank']=e['pairs'].index(e['old'][0][:2])+1 if e['old'] else 0
        e['use']=int(bool(e['accepted']))
        book=books[e['day'],e['k']] or {}
        for label in ('accepted','marginal','old','first','variable','base','single'):
            for key in ('low','mid','high','none'):
                e[label+key]=[]
            for pick in e[label]:
                price=book.get(pick)
                k='none' if not price else 'low' if price<=10 else 'mid' if price<30 else 'high'
                e[label+k].append(pick)
    periods={'all':hist,'pre':[e for e in hist if e['day']<'2026-12-24'],'late':[e for e in hist if e['day']>='2026-12-24'],'strict':[e for e in hist if e['dual']]}
    for tag,z in periods.items():
        emit('decomp_'+tag,score(z,'first accepted declined old base only notChosenFirst marginal variable single blend paired2'))
        emit('ticket_'+tag,{label:score(z,' '.join(label+k for k in ['low','mid','high','none'])) for label in ['accepted','marginal','first','single','variable','base']})
        emit('ranks_'+tag,{r:score([e for e in z if e['rank']==r],'accepted declined') for r in [4,5]})
        emit('details_'+tag,dict(Counter((e['kind'] or '?') for e in z)))
    for m in ['accepted','declined','marginal','blend']:
        emit('stress_pre_'+m,stress(periods['pre'],m))
    emit('selected_by_date',{d:score([e for e in hist if e['day']==d],'accepted declined marginal') for d in sorted(set(e['day'] for e in hist))})
    emit('selected_by_venue',{v:score([e for e in hist if e['v']==v],'accepted declined marginal') for v in sorted(set(e['v'] for e in hist))})
    emit('second_payments',[(e['day'],e['k'],e['w'],e['pay'],e['rank'],(books[e['day'],e['k']] or {}).get(e['w']),e['vote']) for e in hist if e['w'] in e['accepted']])
    # Test whether a random subset of equally many available second tickets
    # within comparable days, quote availability and rank could look similar.
    # Diagnostic only. Does not adjust for earlier rule/model searches.
    for tag,z in periods.items():
        grouped=defaultdict(list);rng=Random(2812);draw=5000
        for e in z:
            if e['old']:
                g=(e['day'],e['rank'],e['band'])
                grouped[g].append((e['use'],settle(e,e['old'])[3]))
        blocks=[([q[1] for q in vals],sum(q[0] for q in vals)) for vals in grouped.values()]
        actual=sum(use*cash for vals in grouped.values() for use,cash in vals)
        sim=sorted(sum(sum(rng.sample(vals,n)) for vals,n in blocks) for _ in range(draw))
        emit('random_'+tag,[sum(len(v) for v,n in blocks),sum(n for v,n in blocks),len(blocks),sum(0<n<len(v) for v,n in blocks),actual,[sim[i] for i in (125,2500,4875)],round((sum(t>=actual for t in sim)+1)/(draw+1),5)])
    emit('unchanged',[(m,score([e for e in out[m].values() if e['dual']],'variable')['variable']) for m in MINUTES])
    emit('complete',True)
def study():
    assert checks()
    rows=get_rows()
    assert len(rows)==4190
    out=replay(rows)
    ticket_bands(out,rows)

"""Attribution at fixed spend. No finish, date or payout enters the ticket rule."""
from collections import Counter
from math import prod
FALLBACK='third_place_marginal_fallback'
NATIVE='native_order_distribution'

def choose_challengers(obs,kind,pred,d):
    if not d.get('history'):return
    p=d['pairs'];third=d['third'];base=d['base'];leader=d['single'][0]
    tail=[a+third for a in p[2:] if third not in a]
    assert base==tail[:len(base)]
    old=tail[1] if len(tail)>1 else None
    n=len(base)
    assert n in (1,2)
    raw=base[0];mode=obs['mode'];new=mode==FALLBACK
    probs=pred[2]
    def best(test):
        return min((x for x in probs if test(x)),key=lambda k:(-probs[k],k))
    def pack(x):
        ans=list(dict.fromkeys([leader,x]+tail))[:n]
        assert len(ans)==n
        return ans
    keep=pack(old or raw)
    alt=pack(raw)
    assert alt==d['variable']
    variants={'keep':keep,'switch':alt if new else keep,
       'nativeKeep':alt if new else base,'standard':base,'prior':base[:1],
       'conditional':alt if mode in (NATIVE,FALLBACK) else keep,
       'off':d['single'] if new else keep}
    if old:
        pair=old[:2]
        variants.update(thirdOnly=pack(best(lambda x:x[:2]==pair)),
            pairOnly=pack(best(lambda x:x[-1]==third and x!=leader)),
            flip2=pack(pair[::-1]+third),
            marketThird=pack(min((x for x in probs if x[:2]==pair),key=lambda x:(obs['od3'][x],x))) if obs['od3'] else keep,
            orderOnly=pack(best(lambda x:x[-1]==third and x[:2] in (pair,pair[::-1]))),
            modelBoth=pack(best(lambda x:x!=leader)))
    else:
        assert n==1
        for name in ('thirdOnly','pairOnly','flip2','marketThird','orderOnly','modelBoth'):variants[name]=[leader]
    for name in ('thirdOnly','pairOnly','flip2','marketThird','orderOnly','modelBoth'):
        variants['if_'+name]=variants[name] if new else keep
    selected=n==2
    d.update(variants)
    d.update(new=new,old=[old] if old else [],oldPicked=base[1:],notPicked=[old] if old and not selected else [],
             tail=tail,sw2=variants['switch'][1:],flippedOld=[old[1]+old[0]+third] if old else [],
             originalSlot=([old] if old else []),firstChoice=[raw],thirdAlt=obs['t'][1],choice=selected)
    if old:
        q=obs['od3']
        if q:
            d['expected']=(1/q[old])/sum(1/v for v in q.values())
            d['price']=q[old]
        d['rank']=p.index(old[:2])+1
        d['exactPrior']=sum(pred[2][k] for k in pred[2] if k[:2]==old[:2])
        d['modelPrior']=pred[2][old]
        d['marketPair']=[min((k for k in q if k[:2]==old[:2]),key=lambda k:(q[k],k))] if q else []
        d['preservePair']=[best(lambda x:x[:2]==old[:2])]
        d['preserveThird']=[best(lambda x:x[-1]==third)]
        d['swap']= [old[1]+old[0]+third]
        d['top']=[leader]

def diagnose(z):
    a=[e for e in z if e['old']]
    x=Counter()
    for e in a:
        t=e['old'][0];w=e['w'];p=t[:2];y=w[:2]
        x.update(n=1,exact=t==w,pair=p==y,third=t[-1]==w[-1],third2=w[-1] in (t[-1],e['thirdAlt']),
            either=p in (y,y[::-1]),reverse=p==y[::-1],revExact=t[1]+t[0]+t[2]==w,
            winner=t[0]==w[0],second=t[1]==w[1],one=t[0]=='1',actualOne=w[0]=='1',
            thirdImpossible=t[2] in y,pairOne='1' in p,thirdOne=t[-1]=='1',
            top5=y in e['pairs'],top5flip=y[::-1] in e['pairs'],top5One=any(k[0]=='1' for k in e['pairs']),
            thirdAny=w in e['tail'],rank4=e['rank']==4,lead=e['single'][0]==w,leadPair=e['single'][0][:2]==y,
            leadThird=e['single'][0][-1]==w[-1],firstExact=e['firstChoice'][0]==w,
            oldAlsoFirst=t==e['single'][0],swHit=w in e['sw2'])
    known=[e for e in a if e.get('price')]
    def calc(zz,field):
        p=[e[field] for e in zz];return [len(p),round(sum(p),3),round(prod(1-v for v in p),5)]
    return [len(z),dict(x),calc(a,'modelPrior'),calc(known,'expected'),calc(a,'exactPrior'),
            [sum(e['w']==e['old'][0] for e in known),sum(e['w'][:2]==e['old'][0][:2] for e in known)]]
def analysis():
    assert checks()
    rows=get_rows();out=replay(rows)
    labels='base single variable keep switch nativeKeep conditional off if_thirdOnly if_pairOnly if_orderOnly if_flip2 if_marketThird if_modelBoth'
    z=[e for e in out[8].values() if e.get('history')]
    assert len(z)==1321
    assert score(z,'base')['base'][:6]==[1321,64,4.84,169800,216740,46940]
    groups={'all':z,'before':[e for e in z if e['day']<'2026-12-24'],'after':[e for e in z if e['day']>='2026-12-24'],
        'direct':[e for e in z if e['mode']==NATIVE],'fallback':[e for e in z if e['new']],
        'dual':[e for e in z if e['dual']]}
    for name,a in groups.items():
        on=[e for e in a if e['choice']]
        emit('diag_'+name,{'all':diagnose(a),'selected':diagnose(on),'passed':diagnose([e for e in a if not e['choice']])})
        emit('scores_'+name,score(a,labels))
        emit('parts_'+name,score(on,'oldPicked firstChoice sw2 swap preservePair preserveThird top'))
        emit('potential_'+name,score([e for e in a if e['old']],'old firstChoice swap preservePair preserveThird top'))
        emit('types_'+name,dict(Counter((e['mode'],e['kind']).__repr__() for e in a)))
        emit('patterns_'+name,Counter(e['old'][0][:2] for e in on))
        emit('ci_'+name,{m:compare(a,'variable',m) for m in ['switch','if_orderOnly','if_pairOnly','if_modelBoth']})
    emit('risk',{m:stress(z,m) for m in ('base','keep','variable','switch','if_pairOnly','if_modelBoth')})
    emit('byDate',{d:score([e for e in z if e['day']==d],'base variable keep switch') for d in sorted(set(e['day'] for e in z))})
    emit('byPlace',{v:score([e for e in z if e['v']==v],'base variable keep switch') for v in sorted(set(e['v'] for e in z))})
    emit('byWindow',{m:score([e for e in w.values() if e.get('history')],'variable keep switch') for m,w in out.items()})
    emit('byDual',{m:score([e for e in w.values() if e.get('dual')],'variable keep if_modelBoth if_pairOnly') for m,w in out.items()})
    emit('evidence',[[e['day'],e['k'],e['mode'],e['pairs'],e['third'],e['base'],e['variable'],e['w'],e['pay']] for e in groups['after'] if e['choice']])
    emit('complete',True)

def prior_comparison(out):
    # At midnight, compare two equal-cost policies on past two-ticket races
    # only. Never substitute the current day's results, even for prior races.
    from collections import defaultdict
    def init():return [0,0,0]
    prev=defaultdict(init);queue=[]
    z=[e for e in out[8].values() if e.get('history')]
    for day,g in groupby(z,key=lambda e:e['day']):
        at=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        hold=[]
        for a in queue:
            if not a['settled'] or a['settled']>at:
                hold.append(a);continue
            assert a['day']<day
            if a['choice']:
                for k in [a['mode'],'pooled']:
                    s=prev[k];s[0]+=1;s[1]+=settle(a,a['variable'][1:])[3];s[2]+=settle(a,a['keep'][1:])[3]
        queue=hold
        for e in g:
            for flavor,k in [('pool','pooled'),('separate',e['mode'])]:
                n,va,ke=prev[k]
                e[flavor]=e['keep'] if ke>va else e['variable']
                e[flavor+'K']=e['keep'] if ke>=va else e['variable']
                e[flavor+'20']=e[flavor] if n>=20 else e['variable']
                e[flavor+'skip']=e[flavor] if n>=20 and max(va,ke)>100*n else e['single']
                e[flavor+'info']=[n,va,ke]
            queue.append(e)
    for tag,a in [('all',z),('early',[e for e in z if e['day']<'2026-12-24']),('late',[e for e in z if e['day']>='2026-12-24']),('dual',[e for e in z if e['dual']])]:
        emit('prior_'+tag,score(a,'single variable keep conditional pool poolK separate separateK separate20 separateskip'))
    emit('learner',sorted({(e['day'],e['mode'],*e['separateinfo']) for e in z if e['choice']}))

def alternatives(out):
    z=[e for e in out[8].values() if e.get('history')]
    for m in MINUTES:
        for e in out[m].values():
            if not e.get('history'):continue
            one=e['single'];old=e['old']
            for tech in ['preservePair','marketPair']:
                e[tech+'Extra']=[];e[tech+'Join']=one;e[tech+'ByRule']=one;e[tech+'Skip']=[];e[tech+'SkipJoin']=one
                if not old or not e.get(tech):continue
                second=e[tech]
                if second==one:continue
                e[tech+'Extra']=second
                e[tech+'Join']=one+second
                if e['choice']:e[tech+'ByRule']=one+second
                else:
                    e[tech+'Skip']=second
                    e[tech+'SkipJoin']=one+second
            e['supp']=e['preservePairJoin'] if e['new'] else e['keep']
            e['replace1']=e['preservePair'] if e['new'] and old else one
            e['rotate']=e['preservePairByRule'] if e['new'] else e['keep']
    groups={'all':z,'early':[e for e in z if e['day']<'2026-12-24'],'late':[e for e in z if e['day']>='2026-12-24'],
        'fallback':[e for e in z if e['new']],'direct':[e for e in z if e['mode']==NATIVE],'dual':[e for e in z if e['dual']]}
    for name,a in groups.items():
        emit('extra_'+name,score(a,'single variable keep preservePair preservePairExtra preservePairJoin preservePairByRule preservePairSkip marketPair marketPairExtra marketPairJoin replace1 supp rotate'))
    for name in ('dual','fallback'):
        a=groups[name]
        emit('extraRisk_'+name,{m:stress(a,m) for m in ('single','variable','preservePairJoin','preservePairExtra','marketPairJoin')})
        emit('extraWin_'+name,[[e['day'],e['k'],e['old'],e['preservePairExtra'],e['pay'],e['choice'],e['marketPairExtra']==e['preservePairExtra'],e['w']] for e in a if e['w'] in e['preservePairExtra']])
        emit('extraTime_'+name,{t:score([e for e in w.values() if e.get('history') and e['dual' if name=='dual' else 'new']],'variable preservePairJoin preservePairExtra') for t,w in out.items()})
    emit('extraDays',{d:score([e for e in groups['fallback'] if e['day']==d],'variable preservePairExtra preservePairJoin') for d in sorted(set(e['day'] for e in groups['fallback']))})
    emit('extraVenues',{v:score([e for e in groups['dual'] if e['v']==v],'variable preservePairExtra preservePairJoin') for v in sorted(set(e['v'] for e in z))})
    emit('ciAlt',compare(groups['dual'],'variable','preservePairJoin'))
    # Single-day source-branch check. These variants are retrospective.
    for name in ['fallback','dual']:
        a=groups[name]
        emit('deltaMark_'+name,{k:score([e for e in a if e['vote']==k],'preservePairExtra variable preservePairJoin') for k in range(4)})
    emit('complete',True)

def extension():
    assert checks()
    out=replay(get_rows())
    assert score([e for e in out[8].values() if e.get('history')],'switch')['switch'][:6]==[1321,188,14.23,169800,229740,59940]
    prior_comparison(out)
    alternatives(out)

if __name__=='__main__':
    import sys
    if '--primary' in sys.argv:main()
    elif '--compare' in sys.argv:confirm()
    elif '--tickets' in sys.argv:study()
    elif '--diagnose' in sys.argv:analysis()
    else:extension()
