"""Two research-only shadow arms. No outcomes enter the pure decision functions."""
from x20_forward_audit_v1 import digest
from x20_rescue_rules import position,rescue
from x20_stability_watch import START,CURRENT,spread_decision,values,compare,robust
from x20_spread_guard import score
from x20_replay_cash import settle

def ordered_pair(e,b,prob):
    moves=position(b,e['book'],prob,e['market'],e['x'])
    picks=moves['keepLast'];old=moves['small']
    assert picks[-1]==old[-1] and len(old)-len(picks) in (0,1,2)
    assert set(picks)<=set(old) and (picks==old or e['book']=='neither')
    return dict(key=e['key'],minute=e['minute'],src=e['source'],tag=e['book'],
                old=old,new=picks,base=b)

def spread(e,p,arm,obs):
    _,b=spread_decision(e,p,arm)
    moves=rescue(obs.get('t'),b)
    new=moves['union']
    assert moves['blocked']==b or new==moves['blocked']
    assert sum(map(len,b))==sum(map(len,new))
    return dict(key=(e['day'],e['k']),minute=e['minute'],src=e['source'],
        tag='blocked' if moves['blocked']!=b else 'repeat' if new!=b else 'same',
        alert=bool(p),old=b,new=new,base=e['ref'])

def settle_day(batch,lookup,mixed):
    h=digest(sorted(batch,key=lambda p:p['key']))
    keep=[];missing=[]
    for p in batch:
        e=lookup[p['key']]
        if (not e.get('w') or not e.get('pay2') or (mixed and
                (not e.get('pay') or (p['new'][1] and e.get('trio') is None)))):
            missing.append(p['key'][1]);continue
        cash=score if mixed else settle
        a,b,c=cash(e,p['new']),cash(e,p['old']),settle(e,p['base'])
        assert a and b and c
        if mixed:assert a[2]==b[2] and (not b[4] or a[4])
        else:assert a[2]<=b[2]<=c[2] and (not a[4] or b[4])
        keep.append(dict(day=p['key'][0],k=p['key'][1],v=e['v'],src=p['src'],tag=p['tag'],
            alert=p.get('alert'),changed=p['old']!=p['new'],new=a,old=b,base=c,
            high=(e['pay']>=3000 if mixed else None)))
    sh=digest(sorted([[e['k'],e['new'],e['old'],e['base']] for e in keep]))
    return keep,dict(tickets=h,settlements=sh,missing=missing,predictions=len(batch))

def summary(g):
    new,old,base=[[e[k] for e in g] for k in ('new','old','base')]
    x=values(new)
    return dict(new=x,prior=values(old),reference=values(base),vsPrior=compare(new,old),vsReference=compare(new,base),
        changed=sum(e['changed'] for e in g),profitable=sum(a[3]>a[2] for a in new),hitLoss=sum(0<a[4] and a[3]<a[2] for a in new))

def report(batches,lookup,mixed,emit):
    name='thirdRescue' if mixed else 'sparsePair'
    pool=[];skipped=0
    for d,b in sorted(batches.items()):
        if d<START:continue
        assert all(p['key'][0]==d for p in b)
        rows,info=settle_day(b,lookup,mixed)
        emit(name+'_'+d,dict(**info,**summary(rows)))
        pool.extend(rows);skipped+=len(info['missing'])
    if not pool:return
    groups=dict(all=pool,current=[e for e in pool if e['src']==CURRENT])
    if mixed:
        groups.update(alert=[e for e in pool if e['alert']],highPayoutDiagnostic=[e for e in pool if e['high']])
    else:groups['noMarket']=[e for e in pool if e['tag']=='neither']
    for label,g in groups.items():
        info=summary(g)
        if not mixed:
            x=info['new']
            info['bothTargets']=bool(x[0] and x[1]*5>=4*x[0] and x[4]>=x[3])
        emit(name+'_'+label+'_since_20261231',info)
        if label in ('all','current') and not skipped:
            ci=robust(g,'old',['base'])
            if ci:emit(name+'_'+label+'_intervalsOnly',ci)

def forward(rows,sources,emit):
    data={};batches={}
    for e,p,arm in rows:
        d=e['day']
        if d<START:continue
        k=d,e['k'];assert k not in data
        t=e['minute'];obs=sources[k]['windows'][str(t)]
        assert t in (8,5) and obs['decision']==e['decision']
        data[k]=e
        batches.setdefault(d,[]).append(spread(e,p,arm,obs))
    report(batches,data,True,emit)
