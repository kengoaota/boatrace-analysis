"""Historical diagnostic ending Dec 28. No edits to the forward request or frozen methods."""
from collections import Counter
from datetime import datetime
import hashlib,json
import x20_skip_depth as audit
from x20_skip_depth import brief,block,emit,incidence,placebo
from x20_skip_market import train,fit_on
from x20_skip_confirm import compare,describe
from x20_replay_cash import settle,summary
from x20_rough_choice import market,classify,candidates

def reconstruct():
    base=audit.decisions
    def capture(obs,kind,pred,e):
        base(obs,kind,pred,e)
        if not e.get('ref'):return
        e['priceProfile']=market(obs['od3'])
        e['lines']=candidates(obs['od3'],obs['pairs'],obs['t'],obs['od2'])
    audit.decisions=capture
    hist=[]
    try:rows=audit.prepare(hist)
    finally:audit.decisions=base
    for d in sorted(set(e['day'] for e in rows)):
        prev=train(hist,datetime.fromisoformat(d+'T00:00:00+09:00').timestamp())
        both=[e for e in prev if e['features'] is not None]
        assert len(both)>=200
        model=dict(daily=fit_on(both,'market'),priceOnly=fit_on(prev,'market'))
        for e in rows:
            if e['day']!=d:continue
            e['stake']=e['protect_row'][2]
            e['flags']=classify(e['wc'],e['priceProfile'],model)
            e['signals'].update({k:v is True for k,v in e['flags'].items()})
            assert e['signals']['W']==e['signals']['original']
            assert e['minute'] in (8,5)
    assert brief(flag(rows,'M'))==[32,26,2,4900,2440,-2460,12,16000,19960,3960]
    return rows

def flag(g,k):return [e for e in g if e['signals'][k]]
def known(g,k):return [e for e in g if e['flags'][k] is not None]
def extras(g,k):return [e for e in flag(g,k) if not e['signals']['M']]
def tickets(g,name,n):
    pick=[(e,e['lines'][name][:n]) for e in g if name in e['lines']]
    r=[settle(e,ps) for e,ps in pick];a=summary(r)
    hi=[x[4] for x in r if x[4]>=3000]
    return [a[0],a[1],len(hi),a[3],a[4],a[5],a[6],a[9],a[5]-max([0]+hi+[x[4] for x in r]),sum(y>=10000 for y in hi)]

def main():
    rows=reconstruct()
    names=list(rows[0]['flags'])
    keys=['M','H','P','backfill','union','confirmed','wide','P60','P55','soft','thin','flat','broad','W']
    approaches=['low','x20','third','mirror','joint','balance','bridge']
    emit('base',block(rows))
    emit('supply',{k:incidence(known(rows,k)) for k in names})
    emit('source_mix',{w+p:brief([e for e in rows if (e['wc'] is not None)==(w=='W') and
        (e['mc'] is not None)==(p=='P')]) for w in 'W-' for p in 'P-'})
    emit('overlap',{pat:brief([e for e in rows if ''.join('1' if e['signals'][k] else '0' for k in 'MHP')==pat]) for pat in [f'{i:03b}' for i in range(8)]})
    for tag,g in [('all',rows),('common',known(rows,'M')),('week1',[e for e in rows if e['day']<='2026-12-21']),
                  ('week2',[e for e in rows if e['day']>='2026-12-22']),('current',[e for e in rows if e['source']=='third_place_marginal_fallback'])]:
        emit('events_'+tag,{'base':incidence(g),**{k:incidence(flag(g,k)) for k in names}})
        emit('net_'+tag,{k:brief(flag(g,k)) for k in names})
        emit('additional_'+tag,{k:brief(extras(g,k)) for k in names})
        if tag=='common':continue
        for k in keys+['allPrice']:
            z=g if k=='allPrice' else flag(g,k)
            b=[e for e in z if e['lines']]
            detail={'book':incidence(b),'x20K3':brief(b),'full2':incidence([e for e in b if 'bridge' in e['lines']])}
            for n in ([1,3,5] if tag=='all' else [3]):
                detail[str(n)]={m:tickets(b,m,n) for m in approaches}
            detail['onBoth']=tickets([e for e in b if 'bridge' in e['lines']],'low',3)
            emit('picks_'+tag+'_'+k,detail)
    for k in ['M','backfill','union','confirmed','wide','P60','soft','thin','flat']:
        emit('split_'+k,describe(rows,k))
        emit('stability_'+k,compare(rows,k))
        for f in ['day','v']:
            emit(f+'_'+k,{d:brief([e for e in flag(rows,k) if e[f]==d]) for d in sorted(set(e[f] for e in rows))})
        for m in audit.METHODS:
            emit('matched_'+k+'_'+m,placebo(known(rows,k),m,k,['day','v']+(['stake'] if m=='protect' else [])))
    emit('digest',{day:hashlib.sha256(json.dumps(sorted([[e['k'],e['minute'],e['flags'],e['lines']]
        for e in rows if e['day']==day]),sort_keys=True,separators=(',',':')).encode()).hexdigest() for day in sorted(set(e['day'] for e in rows))})
    emit('complete',True)
if __name__=='__main__':main()
