"""Matched warning audit on the old research window only. All choices fixed before settlement."""
from collections import defaultdict,Counter
from datetime import datetime
from pathlib import Path
import json,hashlib
import numpy as np
import x20_prefix_lab as lab
from x20_prefix_lab import emit
from x20_skip_lab import collect
import x20_skip_model as fit
import x20_skip_signal as risk
from x20_replay_cash import settle,summary
from x20_skip_control import flags,tail
METHODS=('protect','pairs')
N=20000
def decisions(obs,kind,pred,e):
    collect(obs,kind,pred,e)
    if not e.get('ref'):return
    book=obs['od3']
    e['tail15']=tail(book)
    e['ticketRange']=('missing' if e['tail15'] is None else
        ('long' if max(book[t] for t in e['protect'])>=30 else 'short'))
def prepare(history=None):
    lab.candidate=decisions
    z=lab.prepare()['all']
    prior=json.loads(Path('research/results/x20_skip_study_20261229.json').read_bytes())
    data={p.stem:json.loads(p.read_bytes()) for p in Path('water').glob('*.json')}
    sha=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert sha==prior['meta']['waterSHA']
    for e in z:
        e['risk']=risk.assess(e['card'],data[e['day']].get(e['k'],[]),e['decision']+60*e['minute'],e['minute'])
        e['features']=fit.features(e['card'],e['risk'])
    if history is not None:history.extend(z)
    rows=[]
    for day,n in sorted(prior['trainingSkip'].items()):
        midnight=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        train=[e for e in z if e['features'] is not None and e['day']<day and e['settled'] and e['settled']<=midnight]
        assert len(train)==n>=250
        card,weather=(fit.fit(train,k) for k in (False,True))
        dayrows=[]
        for e in z:
            if e['day']!=day:continue
            wc=fit.probability(weather,e['features'])
            cc=fit.probability(card,e['features'])
            mc=e['tail15']
            s=flags(wc,cc,mc)
            f=fit.assign(e['risk'],e['card'],weather)
            assert (f['status']=='skip')==s['original']
            r=dict(e,risk=f,wc=wc,cc=cc,mc=mc,signals=s,rough=int(e['pay']>=3000))
            for m in METHODS:r[m+'_row']=settle(e,e[m])
            dayrows.append(r)
        rows+=dayrows
        assert risk.compact(dayrows)==prior['days_weather'][day]
        # Restore original digest schema, which did not include the floating point score.
        panels=sorted([risk.panel(e)[:10] for e in dayrows])
        assert hashlib.sha256(json.dumps(panels,separators=(',',':')).encode()).hexdigest()==prior['hash_weather'][day]
    assert len(rows)==1782
    check=risk.report(rows)
    for k in ('skip','normal','unknown','retained','all','known'):
        assert check[k]==prior['weather_progressive'][k]
    emit('integrity',dict(water=sha,days=len(prior['trainingSkip']),rows=len(rows),matched=True))
    return rows

def pct(x,y):return round(100*x/y,2) if y else None
def quant(x,scale=2):return np.percentile(x,[2.5,50,97.5]).round(scale).tolist() if len(x) else []
def cash(g,m):
    r=[e[m+'_row'] for e in g]
    a=summary(r)
    win=sorted((v[4] for v in r),reverse=True)
    return a+[a[5]-sum(win[:k]) for k in (1,3,10)]+[pct(a[4]-sum(win[:10]),a[3]),sum(v>=3000 for v in win)]
def block(g):
    return [len(g),sum(e['rough'] for e in g),*[cash(g,m) for m in METHODS]]
def selection(g,key):
    z=[e for e in g if e['signals'][key]];left=[e for e in g if not e['signals'][key]]
    return [block(z),block(left)]
def brief(g):
    return [len(g),sum(e['rough'] for e in g),*[v for m in METHODS for v in cash(g,m)[1:2]+cash(g,m)[3:6]]]
def groups(g,keys):
    u=defaultdict(list)
    for i,e in enumerate(g):u[tuple(e[k] for k in keys)].append(i)
    return u
def matrix(g,m):
    return np.array([[e['rough'],e[m+'_row'][2]-e[m+'_row'][3],int(e[m+'_row'][4]>0)] for e in g],dtype=np.int64)
def placebo(g,m,key,keys):
    # A matched comparison, never a proposed rule. Keep monetary stake per cell identical.
    rng=np.random.default_rng(291203)
    y=matrix(g,m)
    x=np.array([e['signals'][key] for e in g])
    obs=y[x].sum(0)
    samples=np.zeros((N,3),dtype=np.int64)
    free=0;mv=0
    for idx in groups(g,keys).values():
        n=len(idx);q=int(x[idx].sum())
        if not q:continue
        a=y[idx]
        if n==q:samples+=a.sum(0);continue
        free+=q;mv+=n
        for start in range(0,N,500):
            j=np.argpartition(rng.random((500,n)),q-1,axis=1)[:,:q]
            samples[start:start+500]+=a[j].sum(1)
    # Exact mean of all draws, independent of simulation seed.
    expected=sum((y[t].mean(0)*x[t].sum() for t in groups(g,keys).values()),np.zeros(3))
    return dict(pool=len(g),excluded=int(x.sum()),variable=free,variablePool=mv,observed=obs.tolist(),
        expected=expected.round(2).tolist(),effect=(obs-expected).round(2).tolist(),
        null95=[quant(r) for r in samples.T],matchOrBetter=[round(100*float(np.mean(r>=a if j<2 else r<=a)),3)
          for j,(r,a) in enumerate(zip(samples.T,obs))])
def bootstrap(g,fields):
    rng=np.random.default_rng(8619)
    out={}
    for key in ['day','v']:
        cells=groups(g,[key]);n=len(cells)
        agg=np.asarray([[len(ix),*np.sum(fields[ix],axis=0)] for ix in cells.values()])
        if key=='day':
            draw=((rng.integers(n,size=(N,(n+2)//3,1))+np.arange(3))%n).reshape(N,-1)[:,:n]
        else:draw=rng.integers(n,size=(N,n))
        mat=agg[draw].sum(1)
        out[key]=[quant(v/mat[:,0],6) for v in mat[:,1:].T]
    return out
def auc(y,p):
    z=p[y==0];q=p[y==1]
    return round(float(np.mean((q[:,None]>z)+.5*(q[:,None]==z))),5) if len(z) and len(q) else None
def evaluation(g,keys):
    out={'n':len(g),'high':sum(e['rough'] for e in g)}
    y=np.array([e['rough'] for e in g]);errors=[]
    for k in keys:
        p=np.array([e[k] for e in g]);sq=(p-y)**2
        errors.append(sq)
        out[k]=[round(float(p.mean()),5),round(float(sq.mean()),6),auc(y,p),
            int((p>=.55).sum()),int(y[p>=.55].sum())]
    # Weather minus card, then market minus weather (negative = the former is better).
    diff=np.asarray(errors[1:])-np.asarray(errors[:-1])
    out['deltaMSE']=diff.mean(1).round(6).tolist()
    out['ci']=bootstrap(g,diff.T)
    return out
def incidence(g):
    return [len(g),sum(e['rough'] for e in g),sum(e['pay']>=10000 for e in g),
        sum(e['w'][0]!='1' for e in g),sum(e['w'][:2] in e['pairs'] for e in g),
        sum(e['w'] in e['protect'] for e in g)]
def sensitivity(g,flag):
    z=[e for e in g if e['signals'][flag]]
    result={}
    for key in ('day','v'):
        cells=groups(g,[key])
        v={s[0]:brief([g[i] for i in ix if g[i]['signals'][flag]]) for s,ix in cells.items()}
        result[key]=v
    result['tail']={m:[[e['day'],e['k'],e[m+'_row'][4]] for e in sorted(z,key=lambda e:-e[m+'_row'][4])[:5]] for m in METHODS}
    return result
def main():
    rows=prepare()
    for r in rows:
        r['stake']=r['protect_row'][2]
        r['cur']=r['source']=='third_place_marginal_fallback'
    a=[e for e in rows if e['wc'] is not None]
    b=[e for e in a if e['mc'] is not None]
    emit('weather_error',evaluation(a,['cc','wc']))
    emit('common_error',evaluation(b,['cc','wc','mc']))
    for name,g in [('all',rows),('first',[e for e in rows if e['day']<='2026-12-21']),
                   ('second',[e for e in rows if e['day']>='2026-12-22']),('current',[e for e in rows if e['cur']]),('common',b)]:
        emit('base_'+name,block(g))
        emit('methods_'+name,{k:selection(g,k) for k in rows[0]['signals']})
    emit('split',{k:brief([e for e in a if ('yes' if e['cc']>=.55 else 'no')+('yes' if e['wc']>=.55 else 'no')==k])
         for k in ('yesyes','yesno','noyes','nono')})
    emit('sweep',{int(t*100):[brief([e for e in g if e['wc']>=t]) for g in [a,[e for e in a if e['cur']],[e for e in a if e['day']<='2026-12-21'],[e for e in a if e['day']>='2026-12-22']]] for t in (.4,.45,.5,.55,.6,.65,.7)})
    emit('bands',{str(lo):incidence([e for e in a if lo<=e['wc']<hi]) for lo,hi in [(0,.3),(.3,.4),(.4,.5),(.5,.55),(.55,.6),(.6,.7),(.7,1.01)]})
    emit('unscored',{str(k):brief([e for e in rows if e['wc'] is None and (e['mc'] is not None)==k]) for k in (False,True)})
    emit('attribution',{str(v):brief([e for e in a if e['signals']['original'] and e['ticketRange']==v]) for v in ['long','short','missing']})
    emit('surfaceLabel',{lab:incidence([e for e in a if e['signals']['original'] and e['risk']['mark'].endswith('R')==isRace])
        for lab,isRace in [('race',True),('clock',False)]})
    for k in ('original','confirm'):
        pool=a if k=='original' else b
        emit('bias_'+k,sensitivity(rows,k))
        for m in METHODS:
            emit('placebo_'+k+'_'+m,{mode:placebo(pool,m,k,keys+(['stake'] if m=='protect' else [])) for mode,keys in [('day',['day']),('venue',['v']),('both',['day','v']),('source',['day','source'])]})
    for m in METHODS:
        emit('tails_'+m,[[e['day'],e['k'],e['pay'],e[m+'_row'][4],round(e['wc'],3) if e['wc'] is not None else None,e['signals']['original']] for e in sorted(rows,key=lambda e:-e[m+'_row'][4])[:10]])
    emit('complete',True)
if __name__=='__main__':main()
