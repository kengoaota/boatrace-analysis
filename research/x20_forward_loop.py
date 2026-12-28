"""Precommit A/C plus challengers. Separate research through Dec 27 from later days.
All adaptation uses earlier dates with known settlements; no real bets or publishing.
"""
from pathlib import Path
from datetime import datetime
from itertools import product,groupby
from collections import Counter,defaultdict
import json,gzip,hashlib,numpy as np
import x20_slot_study_20261228 as slots
import x20_windows_20261228 as w
from x20_windows_20261228 import score,summary,settle,emit,order
LIMIT='2026-12-27'
MAIN=['ref','A','C','D','hybrid','known','consist','noExtra','extraOnly','earlyOnly','lateOnly']
RULES=list(product('ACD','CD',('all','none','warm','hist','priced','agree')))
FITTED=['gain','robust','local','active']
METHODS=MAIN+FITTED
EXACT=['pairs','flip','trained2','blend5','value5','pool','mix']

def candidates(obs,kind,pred,e):
    slots.enrich(obs,kind,pred,e)
    if e.get('pairs'):
        # No final odds. A/B market fallback remains the original model.
        e['pool']=list(dict.fromkeys(e['flip'][:3]+e['trained2']+e['flip']))[:5]
        e['mix']=list(dict.fromkeys(e['trained2'][:3]+e['flip']+e['trained2']))[:5]
    if not e.get('ref'):return
    hist=e.get('history',False)
    a=e['ref']
    rest=a[1:] if hist else a[2:]
    head=dict(A=a[0],C=e['model'][0],D=e['consensus'][0])
    e['agree']=head['C']==head['D'] and bool(obs['od3'])
    e['hasExtra']=bool(rest)
    e['extra']=rest
    e['prim']=[head['C']]
    e['quality']=('direct' if kind=='saved' else 'derived')
    e['form']=('legacy' if obs['mode']=='unknown' else 'known')
    e['q']=obs['od3'].get(rest[0]) if rest and obs['od3'] else None
    e['pricedExtra']=bool(rest and e['q'])
    for k,v in head.items():
        e[k]=[v]+rest
        assert len(set(e[k]))==len(e[k])<=2
    e['hybrid']=e['D'] if hist else e['C']
    e['known']=e['C'] if e['form']=='legacy' else e['D']
    e['consist']=e['C'] if e['agree'] or not obs['od3'] else e['A']
    e['noExtra']=e['C'][:1]
    e['extraOnly']=e['C'][-1:]
    e['earlyOnly']=e['C'][:1] if hist else e['C']
    e['lateOnly']=e['C'] if hist else e['C'][:1]
    allow=dict(all=True,none=False,warm=not hist,hist=hist,priced=bool(e['q']),agree=e['agree'])
    e['grid']=[([head[h if hist else cold]]+(rest if allow[keep] else [])) for cold,h,keep in RULES]

def select(z):
    # 36 rules, 4 online selectors; no tuning using the current day.
    waiting=[];g=defaultdict(list)
    anchor=RULES.index(('C','C','all'))
    for day,grp in groupby(z,key=lambda e:e['day']):
        midnight=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        pending=[]
        for e in waiting:
            if not e['settled'] or e['settled']>midnight:
                pending.append(e);continue
            arr=np.asarray([[(e['pay'] if e['w'] in bet else 0),100*len(bet)] for bet in e['grid']])
            for key in ('all','v'+e['v'],'s'+e['form']):
                g[key].append(arr)
        waiting=pending
        def best(key,minimum,capped):
            if len(g[key])<minimum:return anchor
            a=np.array(g[key])
            pay=a[:,:,0];cost=a[:,:,1]
            gain=pay-cost
            if capped:
                # Eight thousand yen cap only in the decision. Do not cap realized payout.
                gain=np.minimum(pay,8000)-cost+100*(pay>0)
            v=gain.sum(axis=0)
            return anchor if v[anchor]==max(v) else int(v.argmax())
        lookup={}
        for e in grp:
            for m,key,n,cap in [('gain','all',300,False),('robust','all',300,True),
                    ('local','v'+e['v'],50,True),('active','s'+e['form'],100,True)]:
                if (m,key) not in lookup:lookup[m,key]=best(key,n,cap)
                idx=lookup[m,key]
                e[m]=e['grid'][idx]
                e[m+'_id']=idx
            waiting.append(e)
        emit('selected_'+day,{m:lookup[m,'all'] for m in ['gain','robust']})
def freeze(out,name,times=(8,5)):
    a={}
    for t in times:
        for k,e in out[t].items():
            if k not in a and e.get(name):a[k]=dict(e,minute=t)
    return sorted(a.values(),key=lambda e:(e['day'],e['decision'],e['k']))
def sums(z,ms=METHODS):
    return score(z,' '.join(ms))
def risk(z,ms):
    if not z:return {}
    by=defaultdict(list)
    for i,e in enumerate(z):by[e['day']].append(i)
    idx=np.random.default_rng(281227).integers(len(by),size=(10000,len(by)))
    result={}
    for m in ms:
        st=np.array([settle(e,e[m])[2:4] for e in z])
        amounts=np.array([st[ix].sum(0) for ix in by.values()])
        cost,gross=amounts[idx].sum(1).T
        net=np.cumsum(st[:,1]-st[:,0])
        dd=np.maximum.accumulate(np.r_[0,net])[1:]-net
        win=np.sort(st[:,1])[::-1]
        result[m]=dict(days_up=int((amounts[:,1]>amounts[:,0]).sum()),dd=int(max(dd)),
            zero=[round(float(100*win[i:].sum()/st[:,0].sum()),2) for i in [1,3,5,10]],
            ci=np.percentile(100*gross/cost,[2.5,97.5]).round(2).tolist(),
            cap5000=round(float(100*np.minimum(win,5000).sum()/st[:,0].sum()),2))
    return result
def compare(z,tag):
    ms=['ref','A','C','D','hybrid','known','gain','robust','local','active']
    emit(tag,sums(z,METHODS+['extra','prim']))
    emit(tag+'_risk',risk(z,ms))
    for sub,keep in [('early',lambda e:not e.get('history')),('hist',lambda e:e.get('history')),('dual',lambda e:e['dual']),
                     ('derived',lambda e:e['kind']!='saved'),('saved',lambda e:e['kind']=='saved'),
                     ('unknown',lambda e:e['form']=='legacy'),('known',lambda e:e['form']=='known'),
                     ('warmExtra',lambda e:not e.get('history') and e['extra']),
                     ('histExtra',lambda e:e.get('history') and e['extra'])]:
        emit(tag+'_'+sub,sums([e for e in z if keep(e)],['ref','A','C','D','known','extra','prim']))
    for field in ['day','v']:
        for val in sorted({e[field] for e in z}):
            emit(tag+'_'+field+'_'+val,sums([e for e in z if e[field]==val],ms+['extra']))
    for kind,part in groupby(sorted(z,key=lambda e:(e['form'],e['bucket'],e['source'])),key=lambda e:(e['form'],e['bucket'],e['source'])):
        emit(tag+'_split_'+'_'.join(kind),sums(list(part),['A','C','D','prim','extra']))
    if z:
        # Check whether an apparent advantage survives exposure to the same top hits.
        for m in ['A','C','D','known','robust']:
            vs=[]
            for k in ['ref','A','C']:
                delta=[settle(e,e[m])[3]-100*len(e[m])-settle(e,e[k])[3]+100*len(e[k]) for e in z]
                vs.append([sum(t>0 for t in delta),sum(t<0 for t in delta),sum(delta),sum(sorted(delta)[:-3])])
            emit(tag+'_paired_'+m,vs)
def main():
    assert w.checks()
    rows=w.get_rows()
    manifest=json.loads(Path('forward-manifest.json').read_text())
    for day,x in sorted(manifest.items()):
        b=Path(x['path']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==x['sha']
        extra=json.loads(gzip.decompress(b))
        assert all(e['day']==day>LIMIT and (not e['settled'] or e['settled']>e['cut']) for e in extra)
        rows.extend(extra)
    assert len(rows)==len(set((e['day'],e['k']) for e in rows))
    w.choose_challengers=candidates
    w.MINUTES=(8,7,5,2)
    out=w.replay(sorted(rows,key=lambda e:e['cut']))
    z=freeze(out,'ref')
    select(z)
    old=[e for e in z if e['day']<=LIMIT]
    future=[e for e in z if e['day']>LIMIT]
    assert sums(old)['C'][:6]==[2472,338,13.67,323900,422210,98310]
    assert sums(old)['A'][:6]==[2472,242,9.79,323900,437030,113130]
    assert sums(old)['ref'][:6]==[2472,258,10.44,407100,489810,82710]
    compare(old,'past');compare(future,'new')
    emit('grid',RULES)
    for n,group in [('old',old),('later',[e for e in old if e['day']>='2026-12-24']),('new',future)]:
        emit('grid_'+n,[summary([settle(e,e['grid'][i]) for e in group]) for i in range(len(RULES))])
    for tag,keep in [('past',lambda e:e['day']<=LIMIT),('new',lambda e:e['day']>LIMIT)]:
        for times in [(8,),(8,5),(5,),(2,)]:
            tri=[e for e in freeze(out,'ref',times) if keep(e)]
            emit(tag+'_time'+'_'.join(map(str,times)),sums(tri,['A','C','D']))
        exact=[e for e in freeze(out,'pairs') if keep(e)]
        emit(tag+'_exact',sums(exact,EXACT))
    for day in manifest:
        g=[e for e in future if e['day']==day]
        n=[e for e in out[8].values() if e['day']==day]
        at5=[e for e in out[5].values() if e['day']==day]
        emit('coverage_'+day,[len(n),sum(bool(e['pairs']) for e in n),sum(bool(e.get('ref')) for e in n),
          sum(e['minute']==5 for e in g),len(g),sum(bool(e['pairs']) for e in at5)])
        emit('ledger_'+day,[[e['k'],e['minute'],e['bucket'],e['source'],e['ref'],e['A'],e['C'],e['D'],e['w'],e['pay']] for e in g])
    emit('complete',True)
if __name__=='__main__':main()
