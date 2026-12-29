"""Follow-up falsification, not used in any production or locked comparison."""
from collections import defaultdict
import x20_agreement_audit as a
import x20_boundary_shadow as boundary
from x20_prefix_lab import emit,summary,settle,robust
from x20_agreement_audit import cash,score,stress,random_budgets,merged

original=a.choose
def collect(obs,kind,pred,e):
    original(obs,kind,pred,e)
    if 'extraAudit' in e:
        book=obs['od3'] or {}
        compact=boundary.extract(book,pred[2],e['ref'])
        before={p:v for p,v in compact.items() if book[p]>=30}
        def options(scores):return a.choices(e['K3'],e['ref'],e['extra'],book,scores)
        b=options(compact)
        assert b==options(before)
        e['extraAudit'].update(ref=e['ref'],bookFlag=bool(book),aux=boundary.partition(b,book,compact))
    r=e.get('extraAudit')
    if not r or not r.get('old'):return
    price=obs['od3'];prob=pred[2]
    held={s[:2] for s in e['K3']}
    old=r['old']
    pool=[s for s in price if s[::2]==old[::2] and s[:2] not in held]
    rank=sorted(pool,key=lambda s:(-prob[s],s))
    first=rank[0]
    lower=first!=old
    boundary=r['agree'] and lower
    if boundary:assert price[first]<30<=price[old]
    r.update(first=first,lowest=min(pool,key=lambda s:(price[s],s)),pool=pool,
        position=1+rank.index(old),boundary=boundary,leadPrice=price[first],
        priceOnly=min(price[p] for p in pool)<30 and old==r['fav'],
        boundaryPlain=old==r['plain'] and old!=min(pool,key=lambda s:(-pred.plain[s],s)),
        cuts=[t for t in a.CUTS if t in e['gateStudy'] and lower],
        pAll=1/sum(1/v for v in price.values())*sum(1/price[t] for t in pool))
def ready():
    a.choose=collect
    try:g=a.prepare()
    finally:a.choose=original
    for group in g.values():
        for e in group:
            flag=e.get('boundary',False)
            for m in ['first','lowest']:
                e[m+'_row']=settle(e,[e[m]]) if flag else None
            for m,x in [('bound',flag),('free',e.get('agree') and not flag),
                ('competitive',flag and e['options']>1),
                ('marketOnly',e.get('priceOnly')),('plainOnly',e.get('boundaryPlain'))]:
                e[m]=e['K3']+([e['old']] if x else [])
            e['paired']=e['K3']+([e['first']] if flag else [])
            assert len(e['bound'])==len(e['paired'])
    return g

def assess(group,tag):
    eligible=[e for e in group if e.get('old')]
    z=[e for e in eligible if e['agree']]
    g=[e for e in z if e['boundary']]
    matched=[e for e in g if e['options']>1]
    def C(s,field='old'):return score(s,field)
    def by(key):
        return {k:C([e for e in g if e[key]==k]) for k in sorted({e[key] for e in g})}
    emit('paired_'+tag,dict(n=len(group),pool=len(eligible),accepted=len(z),cut=C(g),unrestricted=C(g,'first'),
        cheapest=C(g,'lowest'),competitors=C(matched),runner=C(matched,'other'),noRefund=C([e for e in g if not e['refund']]),
        noMarket=C([e for e in eligible if e['boundaryPlain']]),byPrice=C([e for e in eligible if e['priceOnly']]),
        impliedHits=round(sum(e['fair'] for e in g),3),modelHits=round(sum(e['modelProb'] for e in g),3),
        same13=sum(e['w'] in e['pool'] for e in g),expected13=round(sum(e['pAll'] for e in g),3),
        rank=by('position'),mode=by('source'),options=by('options')))
    names=['ref','K3','s_unchanged','bound','free','paired','competitive','marketOnly','plainOnly']
    def full(m):
        t=cash([settle(e,e[m]) for e in group])
        return t+[round((1+t[12]/t[3])*100,2)]
    emit('scores_'+tag,{m:full(m) for m in names})
    if tag in ['all','current']:
        emit('vsK3_'+tag,robust(group,names,'K3'))
        emit('vsRef_'+tag,robust(group,names,'ref'))
    if tag in ['all','current','early','late','28']:
        emit('cuts_'+tag,{t:C([e for e in eligible if t in e['cuts']]) for t in a.CUTS if t>=30})
    diag=boundary.summarize([(e,e['aux']) for e in group])
    assert diag['cut']==C(g)[:13] and diag['open']==C(g,'first')[:13] if g else not diag['cut'][0]
    assert diag['matched'][0]==sum(e['options']>1 for e in z)
    assert diag['free'][0]+diag['cut'][0]==len(z)
    emit('shadow_'+tag,diag)
    if tag!='all':return
    assert len(g)==126 and len(matched)==len([e for e in g if e['other']])
    assert sum(e['old_row'][3]-100 for e in g)==14290
    emit('risk_bound',stress([dict(e,agree=e.get('boundary',False)) for e in group]))
    emit('risk_free',stress([dict(e,agree=bool(e.get('agree') and not e['boundary'])) for e in group]))
    emit('grouped',{k:by(k) for k in ('day','v')})
    emit('winners',[[e['day'],e['k'],e['old'],e['first'],e['quote'],e['leadPrice'],e['position'],e['options'],e['source'],e['old_row'][4]] for e in g if e['old_row'][4]])
    emit('grid',{str(t):[C([e for e in z if (e['leadPrice']<t)==flag]) for flag in (True,False)] for t in (20,25,30,35,40)})
    for keys in [(),('day','band'),('v','band'),('source','band'),('day','v')]:
        emit('random_'+('_'.join(keys) or 'none'),random_budgets([dict(e,agree=e['boundary']) for e in z],keys))
    # Distribution shift: is this selector even activating in the common format?
    for key in ['source','day']:
        data={}
        for val in sorted({e[key] for e in group}):
            pool=[e for e in group if e[key]==val]
            usable=[e for e in pool if e.get('old')]
            agree=[e for e in usable if e['agree']]
            extra=[e for e in agree if e['boundary']]
            data[val]=[len(pool),sum(e['book30'] for e in pool),len(usable),len(agree),len(extra),C(extra)[1],C(extra)[5],sum(e['old'][0]=='1' for e in usable)]
        emit('shift_'+key,data)
def main():
    from x20_prefix_followup import capture, START_TS
    assert capture({'decision':START_TS-1},{},[]) is None
    assert capture({'decision':START_TS},{},[])=={}
    data=ready()
    for tag,g in data.items():
        for e in g:
            # book availability is tracked by the base lab and not needed for settlement
            e['book30']=e['bookFlag']
        assess(g,tag)
    emit('complete',True)
if __name__=='__main__':main()
