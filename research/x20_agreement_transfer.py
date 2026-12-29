"""Historical paired policy controls. Keep observations, prior training and settlement fixed."""
from collections import defaultdict
import x20_prefix_lab as lab
from x20_prefix_check import choose as locked
from x20_prefix_followup import choices
from x20_boundary_shadow import partition,extract
from x20_replay_cash import settle,summary
from x20_prefix_lab import f,w,emit
from x20_agreement_audit import cash
ARMS=('saved','oldC','oldD','newC','newD')
def plan(v,core,book,prob):
    ref=v['ref']
    scores=extract(book,prob,ref)
    b=choices(core,ref,v['extra'],book,scores)
    picks=partition(b,book,scores)
    anchor=next((p for p in ref if p[:2] not in {t[:2] for t in core}),None)
    usable=anchor if anchor and book.get(anchor,0)>=30 else None
    assert (b['prior']!=core)==bool(usable)
    return dict(ref=ref,core=core,raw=anchor,eligible=usable,agree=picks['cut'] or picks['free'],
        cut=picks['cut'],free=picks['free'],quote=book.get(anchor),head=ref[0])
def study(obs,kind,pred,e):
    # All base forecasts, mode flags, histories and weights are from the unmodified decision.
    # Intervene only on the two downstream selectors: reference slots then C3 vs D3.
    pre=e.copy()
    locked(obs,kind,pred,e)
    if not e.get('ref'):return
    book=obs.get('od3') or {}
    def run(v,core):return plan(v,core,book,pred[2])
    q={'saved':run(e,e['K3'])}
    for label,flag in [('old','unknown'),('new',w.FALLBACK)]:
        v=pre.copy()
        f.candidates(dict(obs,mode=flag),kind,pred,v)
        assert v['base']==e['base'] and v['history']==e['history']
        for r in ('C','D'):
            core=v[r+'3']
            assert len(core)==len(e['K3'])
            q[label+r]=run(v,core)
    assert q['saved']==q['oldC' if obs['mode']=='unknown' else 'newD']
    e['policyLab']=q

def tab(rows,key='saved'):
    x=[(e,e['policyLab'][key]) for e in rows]
    def ct(name):
        pts=[p[name] for e,p in x if p[name]]
        return [len(pts),sum(t[0]=='1' for t in pts)]
    def plus(name,first=None):
        return cash([settle(e,[p[name]]) for e,p in x if p[name] and (first is None or (p[name][0]=='1')==first)])
    def total(name):
        return cash([settle(e,p['core']+([p[name]] if name and p[name] else [])) for e,p in x])
    return dict(funnel={k:ct(k) for k in ['head','raw','eligible','agree','free','cut']},
        k3=total(None),agree=plus('agree'),cut=plus('cut'),cut1=plus('cut',True),cutOther=plus('cut',False),
        extended=total('agree'),restricted=total('cut'))
def compare(rows,i,j):
    result={}
    for k in ['ref','core','raw','eligible','agree','cut']:
        pairs=[(e['policyLab'][i][k],e['policyLab'][j][k]) for e in rows]
        result[k]=[sum(a!=b for a,b in pairs),sum(bool(a and not b) for a,b in pairs),sum(bool(b and not a) for a,b in pairs)]
    return result
def exacta(g):
    def picks(e,key):
        base=e['m10'];s=e['policyLab']['saved'].get(key)
        return base[:9]+[s[:2]] if s and s[:2] not in base else base
    def one(key):
        z=[picks(e,key) for e in g]
        assert all(len(set(t))==len(t)==10 for t in z)
        return [sum(t!=e['m10'] for e,t in zip(g,z)),summary([settle(e,t) for e,t in zip(g,z)])]
    return {k:one(k) for k in ['m10','agree','cut','free']}
def audit(g,tag):
    emit('arms_'+tag,{k:tab(g,k) for k in ARMS})
    emit('changes_'+tag,{i+'_'+j:compare(g,i,j) for i,j in [('oldC','newC'),('oldD','newD'),('oldC','oldD'),('newC','newD'),('saved','newD')]})
    emit('exacta_'+tag,exacta(g))
    by={}
    for early in (True,False):
        sub=[e for e in g if (e['bucket']=='early')==early]
        by['early' if early else 'history']=tab(sub)
    emit('slots_'+tag,by)
def main():
    lab.candidate=study
    groups=lab.prepare()
    g=groups['all']
    assert tab(g)['cut'][:6]==[126,7,5.56,12600,26890,14290]
    assert tab(g)['agree'][:6]==[444,14,3.15,44400,73730,29330]
    assert exacta(g)['m10'][1][:6]==[2652,2213,83.45,2652000,1955590,-696410]
    sources=defaultdict(list)
    for e in g:sources[e['source']].append(e)
    assert set(sources)=={w.NATIVE,w.FALLBACK,'unknown'}
    audit(g,'all')
    for mode,z in sources.items():audit(z,mode)
    audit(groups['28'],'28')
    emit('overlap',{s:sorted({e['day'] for e in z}) for s,z in sources.items()})
    emit('complete',True)
if __name__=='__main__':main()
