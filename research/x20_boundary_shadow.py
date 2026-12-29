"""Descriptive checks for the shape of second-place agreement. No WATCH candidate."""
import hashlib,json
from x20_replay_cash import summary,settle

LABELS=('cut','open','free','matched','popular')
def extract(book,prob,ref):
    # Anchors retained exactly as in the second study. Allow <30 comparators
    # at those anchors only. second_options still enforces >=30 on its pool.
    anchors={p[::2] for p in ref if book.get(p,0)>=30}
    return {p:prob[p] for p in book if p[::2] in anchors}

def partition(b,book,scores):
    core=b['K3']
    picks=dict.fromkeys(LABELS)
    picks['eligible']=b['prior'][-1] if b['prior']!=core else None
    if b['unchanged']==core:return picks
    old=b['unchanged'][-1]
    assert b['unchanged']==b['prior']==b['second']==core+[old]
    held={p[:2] for p in core}
    pool=[p for p in book if p[::2]==old[::2] and p[:2] not in held]
    priced=[p for p in pool if book[p]>=30]
    top=lambda g:min(g,key=lambda p:(-scores[p],p))
    assert top(priced)==old
    first=top(pool)
    if first==old:
        picks['free']=old
    else:
        assert book[first]<30<=book[old]
        picks.update(cut=old,open=first)
    if len(priced)>1:
        picks.update(matched=old,popular=min(priced,key=lambda p:(book[p],p)))
    return picks

def summarize(g):
    def cash(m):
        bets=[settle(e,[p[m]]) for e,p in g if p[m]]
        a=summary(bets)
        prizes=sorted([x[4] for x in bets],reverse=True)
        return a+[a[5]-sum(prizes[:i]) for i in (1,3,10)]
    out={m:cash(m) for m in LABELS}
    for x,y in [('cut','open'),('matched','popular')]:
        assert out[x][0]==out[y][0]
        diff=[(e,p) for e,p in g if p[x]!=p[y]]
        out[x+'_vs_'+y]=[len(diff),out[x][1]-out[y][1],out[x][5]-out[y][5]]
    out['races']=len(g)
    out['bySource']={s:[len(z),sum(bool(p['cut']) for e,p in z),sum(p['cut']==e['w'] for e,p in z)] for s,z in
        ((v,[(e,p) for e,p in g if e['source']==v]) for v in sorted(set(e['source'] for e,p in g)))}
    # The label and choice were fixed before settlement. Never filter WATCH by this split.
    stages={}
    for e,p in g:
        group=e['source']+'/'+e.get('bucket','unspecified')
        cell=stages.setdefault(group,[0]*10)
        anchor=p['eligible']
        choice=p['cut'] or p['free']
        cell[0]+=1
        cell[1]+=e['ref'][0][0]=='1'
        if anchor:
            cell[2]+=1
            cell[3]+=anchor[0]=='1'
        if choice:
            assert choice==anchor
            cell[4]+=1
            cell[5]+=choice==e['w']
            cell[6]+=settle(e,[choice])[3]-100
        if p['cut']:
            cell[7]+=1
            cell[8]+=p['cut'][0]=='1'
            cell[9]+=p['cut']==e['w']
    out['byStage']=stages
    return out

def report(groups,emit):
    if not groups:return
    total=[]
    for d,g in sorted(groups.items()):
        assert d>='2026-12-30'
        a=sorted([[e['k'],e['minute'],*[p[m] for m in LABELS]] for e,p in g])
        emit('boundaryHash_'+d,hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest())
        emit('boundary_'+d,summarize(g))
        total.extend(g)
    emit('boundary_since_20261230',summarize(total))
    emit('boundary_current_since_20261230',summarize([(e,p) for e,p in total if e['source']=='third_place_marginal_fallback']))
