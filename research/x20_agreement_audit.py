"""Historical diagnostic of the second-place agreement rule. No live day or production changes."""
from collections import defaultdict,Counter,deque
from itertools import product,groupby
from pathlib import Path
import hashlib,json,math
import numpy as np
import x20_prefix_lab as lab
from x20_prefix_check import choose as choose_original
from x20_prefix_followup import choices
from x20_prefix_lab import w,emit,summary,settle

# Fit a second model on the same preceding examples with the market feature removed.
posterior,distribution=w.posterior,w.distribution
alternate=deque(maxlen=3)
class Fits(tuple): pass
def fit(x,y,has_odds):
    assert has_odds
    alternate.append(posterior(x,y,False))
    return posterior(x,y,True)
def predict(x,c,weights):
    assert len(alternate)==3 and all(len(t)==18 for t in alternate)
    p=Fits(distribution(x,c,weights))
    p.plain=distribution(x,c,list(alternate))[2]
    return p

CUTS=(20,25,29,30,31,35,40,50)
def choose(obs,kind,pred,e):
    choose_original(obs,kind,pred,e)
    if not e.get('ref'):return
    core=e['K3']
    held={p[:2] for p in core}
    old=next((p for p in e['ref'] if p[:2] not in held),None)
    price=obs['od3'] or {}
    # Exercise the locked follow-up ranking kernel on historical validated inputs.
    # Pass the already known scores directly, not the future date guard.
    replay=choices(core,e['ref'],e['extra'],price,pred[2])
    for m in ['unchanged','disagree','second','prior']:
        assert replay[m]==e['s_'+m]
    e['extraAudit']={}
    e['gateStudy']={}
    if not old or old not in price:return
    assert len(price)==120 and old not in core
    same=[p for p in price if p[::2]==old[::2] and p[:2] not in held]
    prob=pred[2]
    top=lambda pool,s:min(pool,key=lambda p:(-s[p],p))
    for t in CUTS:
        if price[old]<t:continue
        pool=[p for p in same if price[p]>=t]
        if top(pool,prob)==old:e['gateStudy'][t]=old
    if price[old]<30:return
    avail=[p for p in same if price[p]>=30]
    ordered=sorted(avail,key=lambda p:(-prob[p],p))
    model=ordered[0];plain=top(avail,pred.plain)
    fav=min(avail,key=lambda p:(price[p],p))
    agree=model==old
    assert (e['s_unchanged']==core+[old])==agree
    assert (30 in e['gateStudy'])==agree
    assert all(p[::2]==old[::2] for p in avail)
    a=dict(old=old,model=model,plain=plain,fav=fav,other=ordered[1] if len(avail)>1 else None,
           agree=agree,marketMatch=fav==old,plainMatch=plain==old,
           fullMatch=top(same,prob)==old,options=len(avail),quote=price[old],
           band=sum(price[old]>=x for x in (50,100,200)),
           fair=1/price[old]/sum(1/x for x in price.values()),
           modelProb=prob[old],unpricedProb=pred.plain[old],
           rel=prob[old]/sum(prob[p] for p in avail),
           share=(1/price[old])/sum(1/price[p] for p in avail),
           quoteRank=1+sum(price[p]<price[old] for p in price),
           quoteOther=price.get(ordered[1]) if len(ordered)>1 else None)
    e['extraAudit']=a

def prepare():
    lab.candidate=choose
    w.posterior=fit;w.distribution=predict
    try:parts=lab.prepare()
    finally:w.posterior=posterior;w.distribution=distribution
    # Keep legacy 'old', 'model', 'band' and 'agree' names in the replay only.
    # Do not interpret historical slot lists as tickets from this diagnostic.
    keep=('day','v','k','K3','w','pay','pay2','source','refund','gateStudy','s_unchanged')
    parts={tag:[dict({k:r[k] for k in keep},**r['extraAudit']) for r in values]
           for tag,values in parts.items()}
    for tag,g in parts.items():
        for e in g:
            for p in ('old','model','plain','fav','other'):
                e[p+'_row']=settle(e,[e[p]]) if e.get(p) else None
            for t in CUTS:e['pick'+str(t)]=e['K3']+([e['gateStudy'][t]] if t in e['gateStudy'] else [])
        assert all(e['pick30']==e['s_unchanged'] for e in g)
    z=parts['all']
    assert summary([settle(e,e['pick30']) for e in z])==[2652,340,12.82,350700,485880,135180,138.55,119.9,20,3900]
    return parts

def cash(rows):
    g=[r for r in rows if r];a=summary(g)
    if not g:return a
    win=sorted([r[4] for r in g],reverse=True)
    return a+[a[5]-win[0],a[5]-sum(win[:3]),a[5]-sum(win[:10]),sum(r[4]>=3000 for r in g),win[0]]
def score(g,name='old'):return cash([e[name+'_row'] for e in g])
def merged(g,pairs):
    combined=[]
    for e,t in zip(g,pairs):
        ts=e['K3']+([t] if t else [])
        assert len(set(ts))==len(ts)
        combined.append(settle(e,ts))
    return cash(combined)
def diag(g):
    if not g:return []
    return [score(g),round(sum(e['fair'] for e in g),3),round(sum(e['modelProb'] for e in g),3),round(sum(e['unpricedProb'] for e in g),3),
            float(np.median([e['quote'] for e in g])),round(sum(e['quoteRank'] for e in g)/len(g),1)]
def same_races(g,base,alt):
    b=[e for e in g if e[base]!=e[alt]]
    x=score(b,base);y=score(b,alt)
    return [len(b),x,y,x[5]-y[5],x[1]-y[1]]
def quant(x):return np.percentile(x,[2.5,50,97.5]).round(2).tolist()
def stress(g):
    # Include days with no added stake while clustering full race days.
    records=[e['old_row'] if e.get('agree') else None for e in g]
    net=np.array([r[3]-r[2] if r else 0 for r in records])
    win=np.array([r[4] if r else 0 for r in records])
    cost=np.array([r[2] if r else 0 for r in records])
    cumul=net.cumsum();dd=np.maximum.accumulate(np.r_[0,cumul])[1:]-cumul
    result={'drawdown':int(dd.max()),'longestRunWithoutPrize':max([len(list(x)) for ok,x in groupby(r[4]>0 for r in records if r) if not ok]+[0])}
    rng=np.random.default_rng(29121)
    for key in ['day','v']:
        vals=sorted({e[key] for e in g});n=len(vals)
        idx=np.array([vals.index(e[key]) for e in g])
        delta=np.bincount(idx,weights=net);invest=np.bincount(idx,weights=cost)
        best=delta.argmax()
        result['omit_'+key]=[vals[best],int(delta[best]),int(delta.sum()-delta[best]),int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())]
        if key=='day':
            draw=((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        else:draw=rng.integers(n,size=(20000,n))
        x=delta[draw].sum(1);s=invest[draw].sum(1)
        result[key]=[quant(x),quant(100+100*x[s>0]/s[s>0]),round(100*float(np.mean(x>0)),2)]
    d=sorted({e['day'] for e in g});v=sorted({e['v'] for e in g})
    residual=[]
    for day,venue in product(d,v):
        mask=np.array([e['day']!=day and e['v']!=venue for e in g])
        residual.append((int(net[mask].sum()),day,venue))
    result['omitBoth']=[min(residual),len(residual),sum(q[0]>0 for q in residual)]
    dates=sorted(set(e['day'] for e in g))
    result['blocks']=[(s,int(sum(x for x,e in zip(net,g) if e['day'] not in dates[i:i+3]))) for i,s in enumerate(dates[:-2])]
    top=np.argsort(-win)[:5]
    result['top']=[[g[i]['day'],g[i]['k'],g[i]['old'],g[i]['quote'],g[i]['options'],g[i]['marketMatch'],g[i]['plainMatch'],int(win[i])] for i in top if win[i]>0]
    return result

def random_budgets(g,keys,seed=12029,B=20000):
    # Draw without replacement. Within each group preserve number of added tickets.
    pools=defaultdict(list)
    for i,e in enumerate(g):pools[tuple(e[k] for k in keys)].append(i)
    rng=np.random.default_rng(seed)
    trials={k:np.zeros((B,4),dtype=np.int64) for k in ['old','model']}
    movable=0;free=0
    for group in pools.values():
        n=len(group);m=sum(g[i]['agree'] for i in group)
        if not m:continue
        if m==n:ix=np.array([list(range(n))])
        else:
            movable+=m;free+=n
            # Chunked to keep memory small even for the unstratified control.
            ix=np.empty((B,m),dtype=np.int32)
            for b in range(0,B,500):
                end=min(b+500,B)
                ix[b:end]=np.argpartition(rng.random((end-b,n)),m-1,axis=1)[:,:m]
        for name,result in trials.items():
            prizes=np.array([g[i][name+'_row'][4] for i in group])
            refunds=np.array([g[i][name+'_row'][5] for i in group])
            x=prizes[ix]
            result[:,0]+=np.count_nonzero(x,axis=1)
            result[:,1]+=x.sum(1)+refunds[ix].sum(1)-100*m
            result[:,2]=np.maximum(result[:,2],x.max(1))
            result[:,3]+=(x>=3000).sum(1)
    obs=score([e for e in g if e['agree']])
    def audit(a):
        x,h,hi,trim=a[:,1],a[:,0],a[:,3],a[:,1]-a[:,2]
        def pct(v):return round(float(100*np.mean(v)),2)
        return dict(net=quant(x),hits=quant(h),maxZero=quant(trim),meanNet=round(float(x.mean()),2),
                    geNet=pct(x>=obs[5]),geHits=pct(h>=obs[1]),geBoth=pct((h>=obs[1])&(x>=obs[5])),
                    geTrim=pct(trim>=obs[10]),geHigh=pct(hi>=obs[13]))
    return dict(eligible=len(g),selected=obs[0],varying=movable,free=free,strata=len(pools),draws=B,**{k:audit(v) for k,v in trials.items()})

def explain(group,tag):
    g=[e for e in group if e.get('old')]
    a=[e for e in g if e['agree']]
    comp=[e for e in g if e['options']>1]
    aa=[e for e in a if e['options']>1]
    emit('select_'+tag,{k:diag([e for e in g if test(e)]) for k,test in {
        'all':lambda e:True,'accepted':lambda e:e['agree'],'rejected':lambda e:not e['agree'],
        'competitive':lambda e:e['options']>1 and e['agree'],'onlyOne':lambda e:e['options']==1,
        'unrestricted':lambda e:e['agree'] and e['fullMatch'],'cutoffOnly':lambda e:e['agree'] and not e['fullMatch'],
        'market':lambda e:e['marketMatch'],'plain':lambda e:e['plainMatch']}.items()})
    emit('cells_'+tag,{flag+str(i)+str(j):diag([e for e in comp if e['agree']==i and e[flag]==j]) for i,j in product([0,1],repeat=2) for flag in ['marketMatch','plainMatch']})
    emit('within_'+tag,{'held':score(aa),'other':score(aa,'other'),'market':score(aa,'fav'),'noPrice':score(aa,'plain'),
        'vsMarket':same_races(aa,'old','fav'),'vsPlain':same_races(aa,'old','plain'),
        'modelVsMarket':same_races(comp,'model','fav'),'allOptions':{p:score(comp,p) for p in ['old','model','plain','fav','other']}})
    emit('full_'+tag,{k:merged(group,[e.get('old') if e.get(k) else None for e in group]) for k in ['agree','marketMatch','plainMatch','fullMatch']})
    emit('threshold_'+tag,{t:[cash([settle(e,e['pick'+str(t)]) for e in group]),
        cash([settle(e,[e['gateStudy'][t]]) for e in group if t in e['gateStudy']])] for t in CUTS})
    emit('band_'+tag,{i:diag([e for e in a if e['band']==i]) for i in range(4)})
    if tag in ('all','current'):emit('risk_'+tag,stress(group))

def main():
    groups=prepare()
    for tag,g in groups.items():explain(g,tag)
    z=groups['all']
    g=[e for e in z if e.get('old')]
    assert len(g)==634
    a=[e for e in g if e['agree']]
    assert score(a)[:6]==[444,14,3.15,44400,73730,29330]
    for keys in [(),('day',),('v',),('band',),('day','band'),('v','band'),('day','v'),('band','options','marketMatch')]:
        emit('shuffle_'+('_'.join(keys) or 'none'),random_budgets(g,keys))
    emit('shuffle_comp',random_budgets([e for e in g if e['options']>1],('day','band')))
    emit('shuffle_current',random_budgets([e for e in g if e['source']==w.FALLBACK],('day','band')))
    for key in ('day','v'):
        emit('group_'+key,{k:[score([e for e in a if e[key]==k]),score([e for e in g if e[key]==k and not e['agree']])]
            for k in sorted(set(e[key] for e in z))})
    emit('complete',True)
if __name__=='__main__':main()
