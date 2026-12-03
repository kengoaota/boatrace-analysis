"""Research-only fixed-primary, chronological alternative-ticket grid and temporal holdout."""
from collections import defaultdict
from datetime import date,datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import json,sys,math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.venue_research import Research,START,NAMES,COMBOS,KEYS,methods,monthly_comparison,monthly_gate,applicable,archive_quotes
from model.archives import program,results,text
first=date(2026,9,1);split=date(2026,11,1);last=date(2026,12,2)
raw=Path(sys.argv[1]);odds_dir=sys.argv[2];pairs={}
for bp in raw.rglob('B*.lzh'):
    try:d=datetime.strptime(bp.stem[1:],'%y%m%d').date()
    except ValueError:continue
    kp=bp.with_name('K'+bp.name[1:])
    if START<=d<=last and kp.is_file():pairs[d]=(bp,kp)
days=[START+timedelta(days=n) for n in range((last-START).days+1)]
assert all(d in pairs for d in days)
overlap=np.array([[len(set(a)&set(b)) for b in COMBOS] for a in COMBOS])
windows=(7,14,30,60,90)
configs=[(w,s,weight,n) for w in windows for s in ('global','venue','phase') for weight in (0,.5,.8) for n in ('near','any')]
labels=['model_C_near','model_C_any','model_D_near','model_D_any']+[f'{w}d_{s}_model{weight}_{n}' for w,s,weight,n in configs]
state=Research();rows=[]
for d in days:
    bp,kp=pairs[d];source=text(bp);pp=program(source)
    entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
    if not entries:continue
    forecast=state.predict(entries,d,details=True);X,V,Q,picks,T,P=forecast
    frozen=[]
    if d>=first:
        byg=defaultdict(list);history=defaultdict(list)
        for z in state.ledger:
            assert z[0]<d
            byg[z[1]].append(z)
            age=(d-z[0]).days
            if 1<=age<=90 and z[3]:
                for i,t in enumerate(z[6]):
                    if t>=0 and t!=z[4]:
                        history[i,t].append((age,z[1],z[2]<=6,z[4]))
        plans={};cache={}
        for v in set(V.tolist()):
            sub=SimpleNamespace(ledger=byg[v]);p=methods(sub,v,d);s=p['selected']
            g,_=monthly_gate(monthly_comparison(sub,v,s,d),p['venue_gate'])
            plans[v]=(s,g)
        # Source verifies minute labels, race identity, full 20 odds, scheduled cutoff, not final.
        quotes=archive_quotes(odds_dir,d,source)
        for j,(v,r,b) in enumerate(entries):
            s,g=plans[v]
            if not s or not applicable(s,r):continue
            i=NAMES.index(s[:-1]);t=int(T[j,i])
            if t<0:continue
            mask_near=overlap[t]==2;mask_any=np.arange(20)!=t
            def norm(p):
                p=p.copy();p[t]=0;return p/p.sum()
            c=norm(Q[j,2]);dd=norm(Q[j,3])
            def pick(p,mask):return int(np.argmax(np.where(mask,p,-1)))
            alts=[pick(c,mask_near),pick(c,mask_any),pick(dd,mask_near),pick(dd,mask_any)]
            probs=[c,dd]
            ident=(v,r<=6,i,t)
            if ident not in cache:
                h=np.array(history[i,t],dtype=int).reshape(-1,4)
                ps={}
                for w in windows:
                    a=h[h[:,0]<=w];global_n=np.bincount(a[:,3],minlength=20).astype(float);global_n[t]=0
                    gp=global_n+1;gp[t]=0;gp/=gp.sum()
                    vv=a[a[:,1]==v];vc=np.bincount(vv[:,3],minlength=20).astype(float);vc[t]=0
                    lp=(vc+20*gp)/(vc.sum()+20)
                    ph=vv[vv[:,2]==(r<=6)];pc=np.bincount(ph[:,3],minlength=20).astype(float);pc[t]=0
                    pp=(pc+20*lp)/(pc.sum()+20)
                    ps[w,'global']=gp;ps[w,'venue']=lp;ps[w,'phase']=pp
                cache[ident]=ps
            ps=cache[ident]
            for w,scope,weight,n in configs:
                score=weight*c+(1-weight)*ps[w,scope]
                alts.append(pick(score,mask_near if n=='near' else mask_any))
            q=quotes.get((v,r),{})
            frozen.append((v,r,g,t,alts,q,c.tolist()))
    # No result read until all candidate tickets have been frozen.
    outcomes=results(text(kp));state.learn(d,entries,forecast,outcomes)
    if d>=first:
        settled={(z[1],z[2]):z for z in state.ledger[-len(entries):] if z[0]==d}
        for v,r,g,t,alts,q,c in frozen:
            z=settled.get((v,r))
            if z and z[3]:rows.append({'d':str(d),'v':v,'r':r,'gate':g,'main':t,'actual':z[4],'paid':z[5],'alts':alts,'q':q,'c':c})
def metric(rs,tickets):
    hits=paid=cost=streak=max_streak=0
    for z,ts in zip(rs,tickets):
        ts=set(ts);cost+=100*len(ts)
        if not ts:continue
        if z['actual'] in ts:
            hits+=1;paid+=z['paid'];streak=0
        else:streak+=1;max_streak=max(max_streak,streak)
    return {'races':len(rs),'played':sum(bool(t) for t in tickets),'hits':hits,'hit_pct':100*hits/sum(bool(t) for t in tickets) if cost else None,'invest':cost,'return':paid,'profit':paid-cost,'roi':100*paid/cost if cost else None,'max_losing_streak_day_venue_race':max_streak}
def evaluate(rs,k):
    return {'main':metric(rs,[[z['main']] for z in rs]),'second':metric(rs,[[z['alts'][k]] for z in rs]),'both':metric(rs,[[z['main'],z['alts'][k]] for z in rs])}
gate=[z for z in rows if z['gate']]
dev=[z for z in gate if z['d']<str(split)];test=[z for z in gate if z['d']>=str(split)]
ranking=[(k,evaluate(dev,k)) for k in range(len(labels))]
besthit=max(ranking,key=lambda x:(x[1]['second']['hits'],x[1]['second']['roi'],-x[0]))[0]
bestroi=max(ranking,key=lambda x:(x[1]['second']['roi'],x[1]['second']['hits'],-x[0]))[0]
# Fit alternative conditional probability from development period only, with odds-bin shrinkage.
# Use identical eligible subsets to compare fixed primary, alternative, both, and one-ticket switching.
def odds_test(k,label):
    ds=[z for z in dev if label in z['q']];ts=[z for z in test if label in z['q']]
    def observed(z,which):return z['q'][label][KEYS[z['main'] if which==0 else z['alts'][k]]]
    def bin(o):return 0 if o<5 else 1 if o<10 else 2 if o<20 else 3
    # Market implied probability blended with empirical hit frequency; fixed shrinkage.
    def prob(z,which):
        ticket=z['main'] if which==0 else z['alts'][k];o=observed(z,which)
        if len(ds)<20:return None
        pool=[x for x in ds if bin(observed(x,which))==bin(o)]
        hits=sum(x['actual']==(x['main'] if which==0 else x['alts'][k]) for x in pool)
        market=(1/o)/sum(1/x for x in z['q'][label].values())
        return (hits+20*market)/(len(pool)+20)
    modes=defaultdict(list)
    for z in ts:
        a,b=z['main'],z['alts'][k];p0,p1=prob(z,0),prob(z,1)
        modes['main'].append([a]);modes['second'].append([b]);modes['both'].append([a,b])
        ev0=p0*observed(z,0) if p0 is not None else 0;ev1=p1*observed(z,1) if p1 is not None else 0
        modes['conditional_second'].append([a,b] if ev1>=1 else [a])
        modes['one_ticket_EV'].append([a if ev0>=ev1 else b] if max(ev0,ev1)>=1 else [])
    return {'dev_quotes':len(ds),'test_quotes':len(ts),'results':{m:metric(ts,tk) for m,tk in modes.items()}}
out={'period':[str(first),str(last)],'split':str(split),'configs':len(labels),'all_rows':len(rows),'gate_rows':len(gate),'development':len(dev),'evaluation':len(test),'baseline':metric(gate,[[z['main']] for z in gate]),'selected':{},'odds':{},'venue':{}}
for criterion,k in [('hit',besthit),('roi',bestroi)]:
    out['selected'][criterion]={'method':labels[k],'dev':evaluate(dev,k),'test':evaluate(test,k),'all':evaluate(gate,k),'months':{m:evaluate([z for z in gate if z['d'].startswith(m)],k) for m in ('2026-09','2026-10','2026-11','2026-12')}}
    out['odds'][criterion]={label:odds_test(k,label) for label in ('15exact','8exact','8asof')}
    out['venue'][criterion]={str(v):evaluate([z for z in test if z['v']==v],k) for v in sorted({z['v'] for z in test})}
out['note']='Predeclared grid; Sep-Oct selection, Nov-Dec2 chronological evaluation. Prior audit already examined this calendar period, not a fully untouched prospective holdout. No archived exhibition in this run. Historical odds minutes only, no official exact-second claims. Main ticket unchanged, no production writes.'
Path('second-candidate-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('SECOND_RESULT '+json.dumps({k:v for k,v in out.items() if k!='venue'},ensure_ascii=False),flush=True)
