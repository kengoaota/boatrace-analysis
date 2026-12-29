"""Historical falsification only. No dates beyond 2026-12-28; no production reads."""
import json, gzip, hashlib
from datetime import datetime,timezone,timedelta
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import x20_forward_loop as f
from x20_forward_audit_v1 import five,seen,test23
from x20_replay_cash import summary,settle,check_cash
from early_five_20261227 import source,axes
from timing_deep_20261227 import emit
w=f.w
DAY='2026-12-28'
JP=timezone(timedelta(hours=9))
def read(path):return json.loads(Path(path).read_bytes())
def options(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('K'):return
    k=e['K'];first=k[:1];tail=k[1:]
    assert tail==e['extra'] and len(tail)<=1
    probs=pred[2];market=obs.get('od3') or {}
    e.update(first=first,second=tail,secondQuote=market.get(tail[0]) if tail else None)
    # Decide all controlled replacements before replay joins results.
    e['conditional']=k;e['book']=k;e['orderSwap']=k
    if tail:
        p=tail[0]
        choices=[s for s in probs if s[:2]==p[:2] and s not in first]
        q=min(choices,key=lambda x:(-probs[x],x))
        b=min(choices,key=lambda x:(market[x],x)) if market else p
        s=p[0]+p[2]+p[1]
        e.update(conditional=first+[q],book=first+[b],orderSwap=first+[s] if s not in first else k)
    e['narrow']=first if e['secondQuote'] and e['secondQuote']>=30 else k
    e['wide']=k if not market or (e['secondQuote'] and e['secondQuote']>=30) else first
    for m in ['conditional','book','orderSwap']:
        assert len(set(e[m]))==len(e[m])==len(k)
def trial():
    assert check_cash() and w.checks()
    rows=w.get_rows();meta=read('forward-manifest.json')[DAY]
    report=read('research/results/x20_forward_daily_20261228.json')
    blob=Path(meta['path']).read_bytes()
    assert meta['sha']==hashlib.sha256(blob).hexdigest()==report['sha']
    rows.extend(json.loads(gzip.decompress(blob)))
    assert len(rows)==len(set((r['day'],r['k']) for r in rows))==4370
    assert all('2026-12-01'<=r['day']<=DAY for r in rows)
    w.MINUTES=(8,7,5)
    w.choose_challengers=options
    out=w.replay(sorted(rows,key=lambda r:r['cut']))
    z=f.freeze(out,'ref')
    ix={(r['day'],r['k']):r for r in rows}
    lanes=read('research/x20_refund_lanes_20261227.json')
    ref=seen('references.txt');ind=seen('changes.txt')
    counts=Counter()
    for e in z:
        day,k=e['day'],e['k'];r=ix[day,k]
        e['refund']=r['refund'] if day==DAY else lanes.get(day+'/'+k,'')
        assert not set(e['refund']).intersection(e['w'])
        cut=datetime.fromtimestamp(r['cut'],JP)
        assert e['decision']==r['cut']-60*e['minute']
        p=dict(day=day,k=k,cut=cut)
        ax,at=source(p,'axis_predictions','axis')
        x,xt=source(p,'x20_predictions','X20_60d_venue_frozen')
        a=axes(ax) if at<=e['decision'] else None
        b=axes(dict(x,exclusion=x.get('exclusion24'))) if x and xt<=e['decision'] else None
        e['axisPair']=(a,b) if a and b else None
        h=five(day,k,cut,ref,ind)
        why=h if isinstance(h,str) else 'late' if h['at']>e['decision'] else 'ready'
        counts[why]+=1
        votes=h['votes'] if why=='ready' else {}
        e['width']=len(votes)
        e['plus23'],e['swap23']=test23(e['K3'],votes)
        e['gate']=e['K'] if e['width']>=9 else e['first'] if votes else e['K']
        e['gateRev']=e['first'] if e['width']>=9 else e['K']
        e['union']=list(votes)
    old=[e for e in z if e['day']<DAY];new=[e for e in z if e['day']==DAY]
    assert sc(old,'K3')==[2472,309,12.5,285900,400100,114200,139.94,123.62,19,3000]
    assert {m:sc(new,m) for m in f.WATCH}==report['watch_'+DAY]
    assert sc(new,'first')==report['firstOnly_'+DAY]['first']
    assert sc(new,'plus23')==report['trial23_'+DAY]['plus']
    ledger=sorted([[e['k'],e['minute'],e['source'],e['bucket'],*[e[m] for m in f.WATCH],e['w'],e['pay']] for e in new])
    assert hashlib.sha256(json.dumps(ledger,separators=(',',':')).encode()).hexdigest()==report['ledger']
    emit('coverage',dict(scheduled=4416,settled=len(rows),evaluated=len(z),t8=sum(e['minute']==8 for e in z),
        venues=len(set(e['v'] for e in z)),five=counts,pinned=meta['sha'],ledger=report['ledger']))
    return z
def sc(z,m):return summary([settle(e,e[m]) for e in z])
def axes_report(z):
    a=[e for e in z if e['axisPair']]
    def score(g):
        def hit(e,i,j):
            pair=e['axisPair'][i][j]
            return all((x in e['w'])==(j==0) for x in pair)
        return [len(g),*[sum(hit(e,i,j) for e in g) for j in range(2) for i in range(2)]]
    return [score(a)]+[score([e for e in a if set(e['axisPair'][0][j])!=set(e['axisPair'][1][j])]) for j in range(2)]
def stats(z,m):
    a=[settle(e,e[m]) for e in z];s=summary(a)
    if not s[0]:return s
    g=[x for x in a if x]
    def omit(i):
        net=Counter()
        for x in g:net[x[i]]+=x[3]-x[2]
        return s[5]-max(net.values())
    hit=[e for e in z if e['w'] in e[m] and e['pay']>=3000]
    return s+[round(100*(s[4]-sum(sorted((x[4] for x in g),reverse=True)[:10]))/s[3],2),omit(0),omit(1),len(hit),sum(e['pay'] for e in hit)]
def band(z):
    a=[e for e in z if e['pay']>=3000]
    def detail(m):
        pairs=[e for e in a if e['w'][:2] in [p[:2] for p in e[m]]]
        return [len(pairs),sum(e['w'] in e[m] for e in pairs),sum(any(set(e['w'])==set(p) for p in e[m]) and e['w'] not in e[m] for e in a)]
    return dict(n=len(z),high=len(a),**{m:detail(m) for m in ['K','K3','first','conditional','book']})
def split(z):
    return {k:[len(g),sum(e['pay']>=3000 for e in g),sum(e['pay2']>=3000 for e in g),
               sum(e['pay2']>=3000 and e['w'][:2] in e['union'] for e in g),sc(g,'union'),sc(g,'second'),sc(g,'K3'),sc(g,'plus23')]
        for k,lo,hi in [('missing',0,0),('5-8',5,8),('9-10',9,10),('11+',11,25)]
        for g in [[e for e in z if lo<=e['width']<=hi]]}
def report(tag,z):
    ms='ref K K3 first second conditional book orderSwap narrow wide gate gateRev plus23 swap23'.split()
    emit('scores_'+tag,{m:stats(z,m) for m in ms})
    emit('high_'+tag,band(z))
    emit('axis_'+tag,axes_report(z))
    emit('width_'+tag,split(z))
    emit('price_'+tag,{k:stats([e for e in z if e['second'] and lo<=(e['secondQuote'] or 0)<hi],'second')
                        for k,lo,hi in [('none',0,1),('low',1,10),('mid',10,30),('high',30,100),('long',100,1e10)]})
    emit('trigger_'+tag,stats([dict(e,inc=[p for p in e['plus23'] if p not in e['K3']]) for e in z],'inc'))
def main():
    z=trial()
    parts={'early':[e for e in z if e['day']<'2026-12-21'],'late':[e for e in z if '2026-12-21'<=e['day']<DAY],
       '28':[e for e in z if e['day']==DAY],'past':[e for e in z if e['day']<DAY],'all':z,
       'current':[e for e in z if e['source']==w.FALLBACK],'currentPrior':[e for e in z if e['source']==w.FALLBACK and e['day']<DAY],
       'native':[e for e in z if e['source']==w.NATIVE],'legacy':[e for e in z if e['form']=='legacy']}
    for tag,g in parts.items():report(tag,g)
    f.blocked(z,'historical')
    orig=f.WATCH
    f.WATCH=['ref','K','K3','first','conditional','book','narrow','wide','gate','gateRev']
    try:
        for tag in ['all','current','past']:f.blocked(parts[tag],'explore_'+tag)
    finally:f.WATCH=orig
    for key in ['day','v']:
        emit('by_'+key,{v:{m:sc([e for e in z if e[key]==v],m) for m in ['K','K3','first','second']} for v in sorted(set(e[key] for e in z))})
    emit('complete',True)
if __name__=='__main__':main()
