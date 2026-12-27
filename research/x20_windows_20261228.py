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
if __name__=='__main__':main()
