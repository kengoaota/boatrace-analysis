"""Second-stage checks only. Restricted to immutable historical inputs through Dec 28."""
import numpy as np
import x20_prefix_lab as lab
from x20_prefix_lab import f,w,emit,settle,summary,metrics,robust
from x20_prefix_controls import second_options
from x20_prefix_methods import propose
def choose(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('ref'):return
    k=e['K3']
    bets=second_options(k,e['ref'],e['extra'],obs['od3'],pred[2])
    alt=propose(k,e['ref'],e['extra'],e['pairs'],obs['ax'],pred[2],pred[1],obs['od3'],obs['od2'])
    assert bets['prior']==alt['add_prior'] and bets['second']==alt['add_change2']
    assert len(bets['disagree'])==len(bets['control']) and len(bets['replace'])==len(k)
    e.update(alt);e['experiments']=list(alt);e['book30']=bool(obs['od3'])
    e['rules']=['s_'+x for x in bets]
    for name,p in bets.items():
        assert len(set(p))==len(p)
        e['s_'+name]=p
    rank=sorted(pred[1],key=lambda p:(-pred[1][p],p))
    e['m10']=rank[:10]
    for m in ['second','disagree','prior']:
        ex=rank[:10]
        if bets[m]!=k and bets[m][-1][:2] not in ex:
            ex=rank[:9]+[bets[m][-1][:2]]
        assert len(set(ex))==10
        e['exact_'+m]=ex
def contrast(g,m,base):
    a=[settle(e,list(set(e[m])-set(e[base]))) for e in g]
    b=[settle(e,list(set(e[base])-set(e[m]))) for e in g]
    def cash(rows):
        z=[r for r in rows if r]
        s=summary(z)
        top=sorted([r[4] for r in z],reverse=True)
        return [s,*[round((s[4]-sum(top[:i]))*100/s[3],2) if s[3] else None for i in [1,3,10]],top[:5]]
    return [cash(a),cash(b)]
def run():
    lab.candidate=choose
    groups=lab.prepare()
    methods=['ref','K3']+groups['all'][0]['rules']
    for tag,g in groups.items():
        emit('score_'+tag,{m:metrics(g,m) for m in methods})
        emit('two_'+tag,f.sums(g,['m10','exact_second','exact_disagree','exact_prior']))
        emit('delta_'+tag,{m:contrast(g,m,'K3') for m in methods[2:]})
        if tag in ['all','current']:
            for m in ['ref','K3','s_prior','s_control']:
                emit('stress_'+tag+'_'+m,robust(g,methods,m))
    for key in ['day','v']:
        for v in sorted({e[key] for e in groups['all']}):
            g=[e for e in groups['all'] if e[key]==v]
            emit(key+'_'+v,{m:metrics(g,m) for m in methods})
    emit('complete',True)
if __name__=='__main__':run()
