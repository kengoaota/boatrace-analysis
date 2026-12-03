"""Chronological near-miss audit. Keep the original ticket frozen, compare second candidates."""
from collections import defaultdict,Counter
from datetime import date,datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.venue_research import Research,START,NAMES,COMBOS,KEYS,methods,monthly_comparison,monthly_gate,applicable
from model.archives import program,results,text

first=date(2026,9,1);last=date(2026,12,2)
raw=Path(sys.argv[1]);pairs={}
for bp in raw.rglob('B*.lzh'):
    try:d=datetime.strptime(bp.stem[1:],'%y%m%d').date()
    except ValueError:continue
    kp=bp.with_name('K'+bp.name[1:])
    if START<=d<=last and kp.is_file():pairs[d]=(bp,kp)
days=[START+timedelta(days=n) for n in range((last-START).days+1)]
assert all(d in pairs for d in days)
overlap=np.array([[len(set(a)&set(b)) for b in COMBOS] for a in COMBOS])
near={t:[i for i in range(20) if overlap[t,i]==2] for t in range(20)}
other={t:[i for i in range(20) if i!=t] for t in range(20)}
assert all(len(v)==9 for v in near.values())
state=Research();rows=[];names=('model_C_near','global_near','venue_near','venue_any')
for d in days:
    bp,kp=pairs[d];pp=program(text(bp))
    entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
    if not entries:continue
    forecast=state.predict(entries,d,details=True);X,V,Q,picks,T,P=forecast
    frozen=[]
    if d>=first:
        # All lookups use only already-settled historical days.
        byg=defaultdict(list); global_counts=defaultdict(Counter); venue_counts=defaultdict(Counter)
        for z in state.ledger:
            assert z[0]<d
            byg[z[1]].append(z)
            if not z[3] or z[0]<d-timedelta(days=60):continue
            for i,t in enumerate(z[6]):
                if t<0 or z[4]==t:continue
                global_counts[i,t][z[4]]+=1
                venue_counts[z[1],i,t][z[4]]+=1
        plans={}
        for v in set(V.tolist()):
            sub=SimpleNamespace(ledger=byg[v]);p=methods(sub,v,d);s=p['selected']
            g,_=monthly_gate(monthly_comparison(sub,v,s,d),p['venue_gate'])
            plans[v]=(s,g)
        for j,(v,r,b) in enumerate(entries):
            s,g=plans[v]
            if not s or not applicable(s,r):continue
            i=NAMES.index(s[:-1]);t=int(T[j,i])
            if t<0:continue
            gc=global_counts[i,t];vc=venue_counts[v,i,t]
            # Uniform pseudocounts over all 19 distinct alternative tickets.
            den=sum(gc.values())+19
            gp={a:(gc[a]+1)/den for a in other[t]}
            lp={a:(vc[a]+20*gp[a])/(sum(vc.values())+20) for a in other[t]}
            a=int(max(near[t],key=lambda x:(Q[j,2,x],-x)))
            b=int(max(near[t],key=lambda x:(gp[x],Q[j,2,x],-x)))
            c=int(max(near[t],key=lambda x:(lp[x],Q[j,2,x],-x)))
            e=int(max(other[t],key=lambda x:(lp[x],Q[j,2,x],-x)))
            frozen.append((v,r,s,g,t,(a,b,c,e)))
    # Outcome is read only AFTER candidates and gate are frozen.
    outcomes=results(text(kp));state.learn(d,entries,forecast,outcomes)
    if d>=first:
        settled={(z[1],z[2]):z for z in state.ledger[-len(entries):] if z[0]==d}
        for v,r,s,g,t,alts in frozen:
            z=settled.get((v,r))
            if not z or not z[3]:continue
            rows.append({'date':str(d),'v':v,'r':r,'gate':g,'method':s,'main':t,'actual':z[4],'paid':z[5],'alts':alts})
def stats(rs):
    n=len(rs);dist=Counter(int(overlap[z['main'],z['actual']]) for z in rs)
    hit=dist[3];miss=n-hit
    def rate(a,b):return 100*a/b if b else None
    counts=Counter((z['main'],z['actual']) for z in rs if z['main']!=z['actual'])
    main123=[z for z in rs if z['main']==0]
    c123=Counter(KEYS[z['actual']] for z in main123 if z['actual']!=0)
    subs=Counter((tuple(set(COMBOS[z['main']])-set(COMBOS[z['actual']]))[0],tuple(set(COMBOS[z['actual']])-set(COMBOS[z['main']]))[0]) for z in rs if overlap[z['main'],z['actual']]==2)
    out={'n':n,'main_hits':hit,'main_hit_rate':rate(hit,n),'overlap':{str(i):dist[i] for i in range(4)},'two_of_three_among_misses':rate(dist[2],miss),'main123_n':len(main123),'main123_hits':sum(z['actual']==0 for z in main123),'main123_miss_top':c123.most_common(10),'replacements':[(f'{a}->{b}',k) for (a,b),k in subs.most_common(12)],'main_paid':sum(z['paid'] for z in rs if z['actual']==z['main']),'alternatives':{}}
    for i,name in enumerate(names):
        h=sum(z['actual']==z['alts'][i] for z in rs)
        paid=sum(z['paid'] for z in rs if z['actual']==z['alts'][i])
        out['alternatives'][name]={'hits':h,'hit_rate':rate(h,n),'rescue_miss_rate':rate(h,miss),'combined_hits':hit+h,'combined_hit_rate':rate(hit+h,n),'paid':paid,'combined_roi_2tickets':(out['main_paid']+paid)/(2*n) if n else None}
    return out
result={'period':[str(first),str(last)],'all':stats(rows),'gate':stats([z for z in rows if z['gate']]),'months':{m:stats([z for z in rows if z['date'].startswith(m)]) for m in ('2026-09','2026-10','2026-11','2026-12')},'note':'Retrospective chronological B/K replay, venue selection uses only previous dates. Not actual live saved forecasts; no odds-filter evaluation. Alternative parameters predeclared (60 days, smoothing 20); not optimized on test outcomes.'}
print('NEAR_MISS_RESULT '+json.dumps(result,ensure_ascii=False),flush=True)
Path('near-miss-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
