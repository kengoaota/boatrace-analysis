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
from x20_windows_20261228 import emit,order
from x20_replay_cash import score,summary,settle,check_cash,basket
LIMIT='2026-12-27'
MAIN=['ref','A','C','D','hybrid','known','consist','noExtra','extraOnly','earlyOnly','lateOnly']
RULES=list(product('ACD','CD',('all','none','warm','hist','priced','agree')))
FITTED=['gain','robust','local','active']
METHODS=MAIN+FITTED
EXACT=['pairs','flip','trained2','blend5','value5','pool','mix']

def alternatives(pred,obs,k):
    q=pred[2];prices=obs['od3'] or {}
    ps=sorted(pred[1],key=lambda p:(-pred[1][p],p))[:5]
    marginal=sorted('123456',key=lambda i:(-sum(x for p,x in q.items() if p[2]==i),i))
    result={t:[] for t in ['plain','filled','cond','market','diverse','value']}
    for p in ps:
        left=[p+i for i in marginal if i not in p]
        best=sorted(left,key=lambda x:(-q[x],x))
        market=sorted(best,key=lambda x:prices[x]) if prices else best
        value=sorted(best,key=lambda x:-q[x]*prices[x]**.5) if prices else best
        extra=[x for x in best if x[2] not in marginal[:2] and x[2] not in (obs['t'] or [])]
        for name,picks in [('plain',[x for x in left if x[2] in marginal[:2]]),('filled',left),('cond',best),('market',market),('diverse',best[:1]+extra+best),('value',best[:1]+value+best)]:
            result[name]+=list(dict.fromkeys(picks))[:2]
    if k:
        from itertools import permutations
        choices=list(dict.fromkeys(''.join(y) for x in k for y in permutations(x)))
        swaps=sorted((x for x in choices if x not in k),key=lambda x:(-q[x],x))
        result.update(original=k, reorder=sorted(choices,key=lambda x:(-q[x],x))[:len(k)], plus=k+swaps[:1],
            cross=list(dict.fromkeys(k+[x[0]+x[2]+x[1] for x in k])),
            flip12=list(dict.fromkeys(k+[x[1]+x[0]+x[2] for x in k])),box=choices)
        for n,fn in {
            'xKnown':lambda x:x[:2] in ps,
            'xDiff':lambda x:x[:2] not in ps,
            'xBest':lambda x:x[2] in marginal[:2],
            'xCover':lambda x:x[2] not in marginal[:2],
            'xHigh':lambda x:prices.get(x,0)>=30,
            'xValue':lambda x:q[x]*prices.get(x,0)>=1,
            'xNear':lambda x:q[x]>=q[x[0]+x[2]+x[1]]*.5,
            'xLead':lambda x:x[0]=='1'
        }.items():result[n]=k+[x for x in result['cross'] if x not in k and fn(x)]
    for n,fn in {
        'v30':lambda p:prices.get(p,0)>=30,
        'v10':lambda p:prices.get(p,0)>10,
        'vOutside':lambda p:p[0]!='1',
        'vSame':lambda p:p[2] in (obs['t'] or []),
        'vPriced':lambda p:bool(prices)
    }.items():
        result[n]=[x for i,p in enumerate(result['cond'][::2]) for x in result['value' if fn(p) else 'cond'][2*i:2*i+2]]
    return result

def order_audit(out):
    saved=json.loads(Path('ledger/2026-12-28/x20.json').read_text())['races']
    for name,lo,hi in [('early','01','20'),('late','21','27'),('today','28','28')]:
        z=[e for e in freeze(out,'prod2') if e['day']<='2026-12-28' and lo<=e['day'][-2:]<=hi]
        groups=[(name,z)]
        if name=='today' and Path('ledger/2026-12-28/x20.json').exists():
            live=[]
            for e in z:
                r=saved.get(e['k'],{});m=r.get('methods',{})
                if r.get('win')==e['w'] and all(m.get(t,{}).get('live') for t in ['third','X20','K3']):
                    live.append(dict(e,prod2=m['X20']['p'],marginal3=m['third']['p'],K3=m['K3']['p']))
            groups.append(('live',live))
            emit('same',sum(e['K3']==e['alt'].get('original') and e['prod2']==[x[:2] for x in e['alt']['cond'][::2]] for e in live))
        for tag,a in groups:
            for mode in ['pay','pay2']:
                for label,test in [('low',lambda x:x<=1000),('mid',lambda x:1000<x<3000),('high',lambda x:x>=3000)]:
                    b=[e for e in a if test(e[mode]) and e['w'][:2] in e['prod2'] and len(e['prior3'])==2]
                    emit('band_'+tag+mode+label,[len(b),*[sum(e['w'][2] in e[t] for e in b) for t in ['prior3','marginal3']],sum(e['w'][2] not in e['prior3'] and e['w'][2] not in e['marginal3'] for e in b),*[sum(e['w'] in e['alt'][t] for e in b) for t in ['filled','cond','market','diverse','value','v30','v10','vOutside','vSame','vPriced']]])
            k=[e for e in a if e.get('K3')]
            emit('recovered_'+tag,{t:sum(e['w'] in e['alt'][t] for e in a if e['w'][:2] in e['prod2'] and e['pay']>=3000 and len(e['prior3'])==2 and e['w'][2] not in e['prior3'] and e['w'][2] not in e['marginal3']) for t in ('cond','diverse','value','v30','v10','vOutside','vSame','vPriced')})
            miss=[e for e in k if e['w'] not in e['K3']]
            emit('wrong_'+tag,[len(k),len(miss),sum(any(sorted(p)==sorted(e['w']) for p in e['K3']) for e in miss)])
            emit('test_'+tag,{t:summary([settle(e,e['alt'][t]) for e in a if t in e['alt']]) for t in sorted(set().union(*(e['alt'] for e in a)))})

def candidates(obs,kind,pred,e):
    if any(obs[k] for k in ('entry','ex','od2','od3')):
        e['marginal3']=order({i:sum(a for p,a in pred[2].items() if p[-1]==i) for i in '123456'})[:2]
        e['prod2']=order(pred[1])[:5]
        e['prior3']=obs['t'] or []
    slots.enrich(obs,kind,pred,e)
    if e.get('pairs'):
        # No final odds. A/B market fallback remains the original model.
        e['pool']=list(dict.fromkeys(e['flip'][:3]+e['trained2']+e['flip']))[:5]
        e['mix']=list(dict.fromkeys(e['trained2'][:3]+e['flip']+e['trained2']))[:5]
        pair=order(pred[1])
        for j in (1,3,5,7,8,9,10,12):
            e['p'+str(j)]=pair[:j]
        e['oneFlip']=e['flip'][:1]
        e['both']=list(dict.fromkeys(e['flip']+e['trained2']))
        e['swapAll']=list(dict.fromkeys(e['pairs']+[p[::-1] for p in e['pairs']]))
        e['reverseAdd']=list(dict.fromkeys(e['trained2']+[p[::-1] for p in e['trained2']]))
    if 'prod2' in e:e['alt']=alternatives(pred,obs,[])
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

    # A known miss in the first 10 on Dec 28 motivated the reverse test.
    # Keep it exploratory. Never use observed order to construct a bet.
    old=e['base']
    reverse=not hist and len(old)>1 and old[1]==old[0][1]+old[0][0]+old[0][2]
    e['restore']=bool(reverse)
    e['missedSlot']=old[1:2] if not hist else []
    e['restoreOnly']=old[1:2] if reverse else []
    e['mirrorA']=a if reverse else e['A']
    e['mirrorC']=e['C']+old[1:2] if reverse else e['C']
    e['mirrorD']=e['D']+old[1:2] if reverse else e['D']
    e['bounded']=e['D']+old[1:2] if reverse and len(old)==2 else e['D']
    e['keepAll']=e['D']+old[1:2] if not hist else e['D']
    e['swapC']=list(dict.fromkeys(e['C']+[p[1]+p[0]+p[2] for p in e['C']]))
    e['lastA']=e['A'][-1:]
    e['lastD']=e['D'][-1:]
    e['lastK']=e['known'][-1:]
    e['lastK2']=e['known'][-1:] if not hist else e['known']
    e['lastK3']=e['known'][-1:] if hist else e['known']
    for m in ['A','C','D','known','lastK']:
        e['project'+m]=list(dict.fromkeys(p[:2] for p in e[m]))
    for name in ('A','C','D'):
        e[name+'3']=e[name][-1:] if hist else e[name]
    e['K']=e['known']
    e['K3']=e['lastK3']
    if 'prod2' in e:e['alt']=alternatives(pred,obs,e['K3'])
    e['K1']=e['lastK']
    for m in ('A3','C3','D3','K3','K1','lastA','lastD','extraOnly'):
        e['project'+m]=list(dict.fromkeys(p[:2] for p in e[m]))
    # Two predeclared alternatives: keep both when market and model agree;
    # when they disagree, retain either the extra or the primary instead.
    e['confirm']=e['K'] if e['agree'] else e['K1']
    e['confirmFirst']=e['K'] if e['agree'] else e['K'][:1]
    e['base2']=e['ref'][:2]
    e['simple']=e['model'][:1] if not hist else e['C'][-1:]
    e['cf']=head['C']==head['D']
    e['regime']='hist' if hist else ('cold3' if len(a)==3 else 'cold2' if len(a)==2 else 'cold1')
    # Protected A tickets. This study sees no outcomes at selection time.
    from x20_high_payout_20270102 import choices as tail_choices
    e['tailPlan']=tail_choices(e['A'], pred[2], obs.get('od3'), e['trained2'])
    from x20_long_check_20270102 import capture as long_capture
    e['longAudit']=long_capture(e['A'],e['tailPlan'][1],pred[2],obs.get('od3'))
    from x20_prefix_watch_20270103 import capture as prefix_capture
    e['prefixTest']=prefix_capture(e['A'],pred[2],obs.get('od2'),obs.get('od3'),e['longAudit'][1].get('model'))
    for name in EXP:
        assert len(e[name])==len(set(e[name]))>0,name

EXP='ref A C D known mirrorA mirrorC mirrorD bounded keepAll swapC lastA extraOnly lastD lastK lastK2 lastK3'.split()
EX2='pairs flip mix trained2 p1 p3 p5 p7 p8 p9 p10 p12 oneFlip both swapAll reverseAdd'.split()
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
        win=np.sort([settle(e,e[m])[4] for e in z])[::-1]
        refunded=st[:,1].sum()-win.sum()
        result[m]=dict(days_up=int((amounts[:,1]>amounts[:,0]).sum()),dd=int(max(dd)),
            zero=[round(float(100*(win[i:].sum()+refunded)/st[:,0].sum()),2) for i in [1,3,5,10]],
            ci=np.percentile(100*gross/cost,[2.5,97.5]).round(2).tolist(),
            cap5000=round(float(100*(np.minimum(win,5000).sum()+refunded)/st[:,0].sum()),2))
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
def second(z,tag):
    emit('pass2_'+tag,sums(z,EXP+['restoreOnly','missedSlot','extra']))
    emit('risk2_'+tag,risk(z,EXP))
    emit('project_'+tag,sums(z,['project'+m for m in ['A','C','D','known','lastK']]))
    if tag in ['past','modern','new']:
        for r in ('cold1','cold2','cold3','hist'):
            a=[e for e in z if e['regime']==r]
            emit('reverse_'+tag+'_'+r,sums(a,['ref','D','missedSlot','restoreOnly','extra','bounded']))
        for name in ('extra','missedSlot','restoreOnly'):
            a=[e for e in z if e[name]]
            emit('attribution_'+tag+'_'+name,[len(a),sum(e['w'][:2]==e[name][0][:2] for e in a),
                sum(e['w'][2]==e[name][0][2] for e in a),sum(e['w'] in e[name] for e in a)])
        for key in ['lastK','known','mirrorD','extraOnly','D']:
            # Within-venue hold-one-out, and realized payout as a percentage of stake if
            # each venue's single largest payout is zeroed but stakes are retained.
            prof=[];st=0;pay=0;big=0
            for v in sorted(set(e['v'] for e in z)):
                rows=[settle(e,e[key]) for e in z if e['v']==v]
                scorev=summary(rows)
                st+=scorev[3];pay+=scorev[4];prof.append(scorev[5]);big+=max(r[4] for r in rows)
            emit('venueRisk_'+tag+'_'+key,[len(prof),sum(x>0 for x in prof),max(prof,default=None),round(100*(pay-big)/st,2) if st else None])


LOCK=['ref','A','C','D','K','K3']
FINAL=LOCK+['A3','C3','D3','K1','confirm','confirmFirst','base2','simple']
def audit(z,tag):
    # Same denominators, alternatives settle only after all decisions.
    emit('final_'+tag,sums(z,FINAL))
    emit('stress_'+tag,risk(z,FINAL))
    emit('two_'+tag,sums(z,['project'+m for m in ('A3','C3','D3','K3','K1','lastA','lastD','extraOnly')]))
    if not z:return
    for m in LOCK:
        assert all(len(e[m])==len(set(e[m])) and 0<len(e[m])<=3 for e in z)
    st=lambda e,m:settle(e,e[m])
    days=sorted(set(e['day'] for e in z))
    vs=sorted(set(e['v'] for e in z))
    if tag in ('past','modern','fresh','strict','six'):
        for v in vs:
            emit('places_'+tag+'_'+v,sums([e for e in z if e['v']==v],LOCK))
        for d in days:
            emit('dates_'+tag+'_'+d,sums([e for e in z if e['day']==d],LOCK))
    byday=np.asarray([[sums([e for e in z if e['day']==d],[m])[m][5] for m in LOCK] for d in days])
    rng=np.random.default_rng(281228)
    # Whole-day resampling preserves same-day dependence. Group results by venue as a separate stress.
    idx=rng.integers(len(days),size=(20000,len(days)))
    byvenue=np.asarray([[sums([e for e in z if e['v']==v],[m])[m][5] for m in LOCK] for v in vs])
    for i,m in enumerate(LOCK):
        delta=byday[:,i]-byday[:,0]
        pair=delta[idx].sum(1)
        top=sum(max(st(e,m)[4] for e in z if e['v']==v) for v in vs)
        big=sum(max(st(e,m)[4] for e in z if e['day']==d) for d in days)
        cost,gross=sums(z,[m])[m][3:5]
        best5=sorted([st(e,m)[4] for e in z],reverse=True)[:5]
        diff=byvenue[:,i]-byvenue[:,0]
        batch=[(int(len(part)),sums(part,[m])[m][6]) for part in ([e for e in z if e['day'] in days[start:start+7]] for start in range(0,len(days),7))]
        omit=np.array([st(e,m)[4] for e in z if len(e[m])==2])
        emit('rob_'+tag+'_'+m,dict(venueUp=int((byvenue[:,i]>0).sum()),venueCount=len(vs),days=len(days),
              dayPlus=int((delta>0).sum()),venuePlus=int((diff>0).sum()),netExBestDay=int(byday[:,i].sum()-byday[:,i].max()),
              netExBestVenue=int(byvenue[:,i].sum()-byvenue[:,i].max()),withoutBestDayGain=int(delta.sum()-delta.max()),
              maxPerVenueZero=round(100*(gross-top)/cost,2),maxPerDayZero=round(100*(gross-big)/cost,2),
              top5=best5,twoCount=len(omit),paired95=np.percentile(pair,[2.5,97.5]).round(2).tolist(),weeks=batch))
    # Equal-weight uncertainty on the extra slot: previous results never select today's tickets.
    for label,keep in [('warm',lambda e:not e.get('history')),('hist',lambda e:e.get('history'))]:
        a=[e for e in z if keep(e) and e['extra']]
        emit('tail_'+tag+'_'+label,sums(a,['K','K3','K1','C','D','extra','prim']))
    if tag in ('past','modern','six','fresh'):
        for m in ['ref','C','K','K3']:
            a=sorted([e for e in z if e['w'] in e[m]],key=lambda e:-e['pay'])[:5]
            emit('top_'+tag+'_'+m,[[e['day'],e['k'],e['pay'],e['source'],e['bucket'],len(e[m]),e['w'] in e['extra']] for e in a])
# Pre-specified next-day checks. K3 was explored after inspecting Dec 28,
# so comparisons for these checks start with the next complete calendar date.
WATCH=['ref','A','C','D','K','K3','A3']
def blocked(z,tag,complete_days=None):
    if not z:
        if tag=='prospective':
            emit('blocked_prospective',{})
            emit('review_signal',dict(days=0,completeDays=0,n=0,places=0,ready=[]))
        return
    days=sorted({e['day'] for e in z})
    V=sorted({e['v'] for e in z})
    rng=np.random.default_rng(122829)
    # Same three-day blocks for each alternative. Wrap only at the boundary.
    idx=(rng.integers(len(days),size=(12000,(len(days)+2)//3,1))+np.arange(3))%len(days)
    idx=idx.reshape(12000,-1)[:,:len(days)]
    vx=rng.integers(len(V),size=(12000,len(V)))
    dd=[];vv=[];report={}
    for m in WATCH:
        b=np.array([settle(e,e[m])[2:6] for e in z])
        a=b[:,:2]
        day=np.array([a[[i for i,e in enumerate(z) if e['day']==k]].sum(0) for k in days])
        ven=np.array([a[[i for i,e in enumerate(z) if e['v']==k]].sum(0) for k in V])
        def intervals(M,x,store):
            s,g=M[x].sum(1).T
            store.append(g-s)
            return [np.percentile(100*g/s,[2.5,97.5]).round(2).tolist(),np.percentile(g-s-store[0],[2.5,97.5]).round(2).tolist()]
        hits=(b[:,2]>0).sum()
        s,g=a.sum(0)
        zero10=round(float(100*(np.sort(b[:,2])[:-10].sum()+b[:,3].sum())/s),2)
        def omit(M):
            best=np.argmax(M[:,1]-M[:,0])
            return int(g-s-M[best,1]+M[best,0])
        report[m]=dict(block=intervals(day,idx,dd),venue=intervals(ven,vx,vv),zero10=zero10,
                       noBestDay=omit(day),noBestVenue=omit(ven),hits=int(hits),net=int(g-s))
    emit('blocked_'+tag,report)
    if tag=='prospective':
        # Initial research gates; report signals, never publish or place a wager.
        n=len(days)
        ready=[]
        for m,row in report.items():
            if m=='ref':continue
            if (n>=14 and complete_days>=14 and len(z)>=1000 and row['zero10']>=100 and row['noBestDay']>0 and row['noBestVenue']>0
                and row['hits']>=report['ref']['hits'] and min(row['block'][0][0],row['venue'][0][0])>100
                and min(row['block'][1][0],row['venue'][1][0])>0):ready.append(m)
        emit('review_signal',dict(days=n,completeDays=complete_days,n=len(z),places=len(V),ready=ready))

def supplemental(z):
    # Exploratory only. Keep the seven registered comparison methods intact.
    ret=defaultdict(list)
    for e in z:
        k=e['K3']
        ret['priceGate'].append(settle(e,e['K'] if e['od3'] else k))
        if e.get('trio') is None:continue
        primary=[] if e['extra'] and len(k)==1 else k[:1]
        assert primary+e['extra']==k
        ret['ordered'].append(settle(e,k))
        ret['trio'].append(basket(e,[],list(dict.fromkeys(''.join(sorted(x)) for x in k))))
        ret['firstAsTrio'].append(basket(e,e['extra'],primary))
        ret['splitStrong'].append(basket(e,e['extra'],primary) if e['agree'] else settle(e,k))
    return {name:summary(b) for name,b in ret.items()}

def main():
    assert w.checks() and check_cash()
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
    # Join refund lanes only after all odds snapshots have produced decisions.
    # Earlier inputs stay byte-identical to the original benchmarks.
    lanes=json.loads((Path(__file__).parent/'x20_refund_lanes_20261227.json').read_text())
    for r in rows:
        refund=lanes.get(r['day']+'/'+r['k'],'') if r['day']<=LIMIT else r.get('refund','')
        assert not set(refund).intersection(r['w'])
        for m in w.MINUTES:
            e=out[m][r['day'],r['k']]
            e.update(refund=refund,trio=r.get('trio'),void3=r.get('trio')==0)
    for tag,part in [('old',lambda e:e['day']<=LIMIT),('new',lambda e:e['day']>LIMIT)]:
        trials=[e for e in freeze(out,'marginal3') if part(e)]
        both=[e for e in trials if len(e['prior3'])==2]
        paired=[e for e in trials if len(e['pairs'])==5]
        emit('productionAudit_'+tag,dict(
            third=[len(trials),sum(e['w'][2] in e['marginal3'] for e in trials)],
            pairedThird=[len(both),*[sum(e['w'][2] in e[t] for e in both) for t in ('prior3','marginal3')]],
            exacta=summary([settle(e,e['prod2']) for e in trials]),
            matched={t:summary([settle(e,e[t]) for e in paired]) for t in ('pairs','prod2')}))
    order_audit(out)
    z=freeze(out,'ref')
    select(z)
    old=[e for e in z if e['day']<=LIMIT]
    future=[e for e in z if e['day']>LIMIT]
    assert sums(old)['C'][:6]==[2472,338,13.67,323900,426010,102110]
    assert sums(old)['A'][:6]==[2472,242,9.79,323900,440430,116530]
    assert sums(old)['ref'][:6]==[2472,258,10.44,407100,493810,86710]
    assert sums(old,['K3'])['K3']==[2472,309,12.5,285900,400100,114200,139.94,123.62,19,3000]
    emit('settlement_columns','races,hits,hit_pct,stake,gross_including_refunds,net,roi_pct,zero3_pct,days,refund_yen')
    compare(old,'past');compare(future,'new')
    for tag,a in [('past',old),('modern',[e for e in old if e['form']=='known']),
                  ('six',[e for e in old if e['source']==w.FALLBACK]),('explicit',[e for e in old if e['dual']]),
                  ('new',future),('week1',[e for e in old if e['day']<'2026-12-16']),
                  ('week2',[e for e in old if '2026-12-16'<=e['day']<'2026-12-23']),
                  ('week3',[e for e in old if e['day']>='2026-12-23'])]:
        second(a,tag)
    emit('grid',RULES)
    for n,group in [('old',old),('later',[e for e in old if e['day']>='2026-12-24']),('new',future)]:
        emit('grid_'+n,[summary([settle(e,e['grid'][i]) for e in group]) for i in range(len(RULES))])
    for tag,keep in [('past',lambda e:e['day']<=LIMIT),('new',lambda e:e['day']>LIMIT)]:
        for times in [(8,),(8,5),(5,),(2,)]:
            tri=[e for e in freeze(out,'ref',times) if keep(e)]
            emit(tag+'_time'+'_'.join(map(str,times)),sums(tri,['A','C','D']))
        exact=[e for e in freeze(out,'pairs') if keep(e)]
        emit(tag+'_exact',sums(exact,EX2))
    for day in manifest:
        g=[e for e in future if e['day']==day]
        n=[e for e in out[8].values() if e['day']==day]
        at5=[e for e in out[5].values() if e['day']==day]
        emit('coverage_'+day,[len(n),sum(bool(e['pairs']) for e in n),sum(bool(e.get('ref')) for e in n),
          sum(e['minute']==5 for e in g),len(g),sum(bool(e['pairs']) for e in at5)])
        emit('ledger_'+day,[[e['k'],e['minute'],e['bucket'],e['source'],e['ref'],e['A'],e['C'],e['D'],e['w'],e['pay']] for e in g])
    for tag,a in [('past',old),('modern',[e for e in old if e['form']=='known']),
                  ('six',[e for e in old if e['source']==w.FALLBACK]),('strict',[e for e in old if e['dual']]),
                  ('legacy',[e for e in old if e['form']=='legacy']),('sameFormat',[e for e in old if e['source']==w.NATIVE]),
                  ('fresh',future),('prospective',[e for e in future if e['day']>'2026-12-28'])]:
        audit(a,tag)
    emit('unchanged',sum(e['K3']==e['D3'] for e in old if e['form']=='known'))
    for day in manifest:
        g=[e for e in future if e['day']==day]
        emit('record_'+day,[[e['k'],e['minute'],e['bucket'],e['source'],e['ref'],e['A'],e['C'],e['D'],e['K'],e['K3'],e['w'],e['pay']] for e in g])
    for tag,a in [('past',old),('modern',[e for e in old if e['form']=='known']),
                  ('six',[e for e in old if e['source']==w.FALLBACK]),
                  ('prospective',[e for e in future if e['day']>'2026-12-28'])]:
        complete_days=sum(day>'2026-12-28' and x['stats']['settled']==x['stats']['scheduled']
                          for day,x in manifest.items() if day in {e['day'] for e in a})
        blocked(a,tag,complete_days)
    # Verify all previous ledgers at the prediction level, not only aggregates.
    pins=json.loads(Path('research/x20_forward_request.json').read_text())
    for day,x in pins.items():
        g=[e for e in future if e['day']==day]
        ledger_rows=sorted([[e['k'],e['minute'],e['source'],e['bucket'],*[e[m] for m in WATCH],e['w'],e['pay']] for e in g])
        digest=hashlib.sha256(json.dumps(ledger_rows,separators=(',',':')).encode()).hexdigest()
        emit('ledgerHash_'+day,digest)
        assert not x.get('ledger') or x['ledger']==digest,(day,'changed ledger')
        emit('watch_'+day,sums(g,WATCH))
        emit('refunds_'+day,{e['k']:e['refund'] for e in g if e['refund']})
        emit('supplemental_'+day,supplemental(g))
    emit('supplemental_prospective',supplemental([e for e in future if e['day']>'2026-12-28']))
    from x20_forward_audit_v1 import verify
    verify(manifest,rows,out,future,freeze,WATCH,EX2,emit)
    # Separate diagnostic after the frozen outputs. Do not feed its choices back.
    from x20_support_watch_20270101 import forward as support_report
    support_report(future,rows,emit)
    # Separate head disagreement diagnostic. Fixed methods have already been scored.
    from x20_head_gap_20270102 import forward as head_gap_report
    head_gap_report(future,rows,emit)
    from x20_high_payout_20270102 import forward as tail_report
    tail_report(z,rows,emit)
    from x20_long_check_20270102 import forward as long_audit
    long_audit(z,emit)
    from x20_rank_tail_20270102 import forward as rank_tail
    rank_tail(z,emit)
    from x20_rank_check_20270102 import forward as rank_check
    rank_check(z,rows,emit)
    from x20_prefix_watch_20270103 import forward as prefix_watch
    prefix_watch(future,emit)
    from x20_partial_market import forward as partial_cash
    partial_cash(manifest,rows,out,w,candidates,WATCH,EX2,emit)
    from x20_sheet_check import verify as verify_sheets
    verify_sheets(rows,max(manifest),emit)
    emit('complete',True)
if __name__=='__main__':main()
