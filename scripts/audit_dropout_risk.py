"""Fixed primary; causal per-boat dropout audit. No live production changes."""
from collections import defaultdict,Counter
from datetime import date,datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import sys,json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.venue_research import Research,START,NAMES,COMBOS,KEYS,M,methods,monthly_comparison,monthly_gate,applicable
from model.archives import program,results,text
first=date(2026,9,1); split=date(2026,11,1); last=date(2026,12,2); train_start=date(2026,7,1)
raw=Path(sys.argv[1]);pairs={}
for bp in raw.rglob('B*.lzh'):
    try:d=datetime.strptime(bp.stem[1:],'%y%m%d').date()
    except ValueError:continue
    kp=bp.with_name('K'+bp.name[1:])
    if START<=d<=last and kp.is_file():pairs[d]=(bp,kp)
days=[START+timedelta(days=n) for n in range((last-START).days+1)]
assert all(d in pairs for d in days)
sets=[set(c) for c in COMBOS];near={t:[j for j in range(20) if len(sets[t]&sets[j])==2] for t in range(20)}
groups={t:{a:[j for j in near[t] if a not in sets[j]] for a in COMBOS[t]} for t in range(20)}
state=Research();training=[];rows=[]
models={};model_through=None
names=['outer_lane','weak_national','weak_motor','C_marginal','C_conditional','history_global','history_venue','logistic_conditional','boost_conditional','boost_all','blend_history_boost','blend_C_boost']
def score_features(v,r,t,b,Q,state):
    feat=[]
    for a in COMBOS[t]:
        rid,grade,n,local,m,z=b[a]
        hh=state.hist[v,rid]; nn=len(hh)
        st=[s for s,_,_ in hh if s is not None and 0<=s<=.6]
        fin=[fin for _,_,fin in hh]
        row=[a,n,local,m,z,float(grade=='A1'),float(grade=='A2'),float(grade=='B1'),nn,
             (sum(st)+.17*8)/(len(st)+8),(sum(x<=3 for x in fin)+4)/(nn+8),
             (sum(fin)+28)/(nn+8),r,t]
        for k in (2,3,4,5):
            own=b[a][k]; vals=[b[i][k] for i in COMBOS[t]]
            row += [own-np.mean(vals),own-np.mean([b[i][k] for i in range(1,7) if i not in sets[t]])]
        for q in Q:
            row += [1-float(q@M[:,a-1]),float(q[groups[t][a]].sum()/max(q[near[t]].sum(),1e-15))]
        row += [float(v==i) for i in range(1,25)]
        feat.append(row)
    return np.asarray(feat,dtype=np.float64)
def normalize(x):
    x=np.asarray(x,dtype=float);return x/max(x.sum(),1e-15)
for d in days:
    if d>=first and d.day==1:
        # Fit only records from strictly earlier days, limited to 90-day lookback.
        fit=[z for z in training if d-timedelta(days=90)<=z[0]<d]
        assert fit and all(z[0]<d for z in fit)
        x=np.concatenate([z[1] for z in fit]);y=np.concatenate([z[2] for z in fit])
        cond=[z for z in fit if sum(z[2])==1]
        xc=np.concatenate([z[1] for z in cond]);yc=np.concatenate([z[2] for z in cond])
        models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=300)).fit(xc,yc),
                'boost_cond':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,min_samples_leaf=50,random_state=1).fit(xc,yc),
                'boost_all':HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,min_samples_leaf=50,random_state=1).fit(x,y)}
        model_through=d-timedelta(days=1)
        print('FIT',d,'races',len(fit),'conditional',len(cond),flush=True)
    bp,kp=pairs[d];pp=program(text(bp))
    entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
    if not entries:continue
    forecast=state.predict(entries,d,details=True);X,V,Q,picks,T,P=forecast
    pending=[];frozen=[]
    if d>=train_start:
        # Generate examples from distinct fixed-model tickets, before reading same-day outcomes.
        for j,(v,r,b) in enumerate(entries):
            for t in sorted(set(int(x) for x in T[j] if x>=0)):
                pending.append((v,r,t,score_features(v,r,t,b,Q[j],state)))
    if d>=first:
        assert model_through<d
        byv=defaultdict(list);gc=defaultdict(Counter);vc=defaultdict(Counter)
        for z in state.ledger:
            assert z[0]<d
            byv[z[1]].append(z)
            if not z[3] or z[0]<d-timedelta(days=90):continue
            for i,t in enumerate(z[6]):
                if t<0 or z[4]==t:continue
                gc[i,t][z[4]]+=1;vc[z[1],i,t][z[4]]+=1
        plans={}
        for v in set(V.tolist()):
            sub=SimpleNamespace(ledger=byv[v]);p=methods(sub,v,d);s=p['selected']
            g,_=monthly_gate(monthly_comparison(sub,v,s,d),p['venue_gate'])
            plans[v]=(s,g)
        features=[];meta=[]
        for j,(v,r,b) in enumerate(entries):
            s,g=plans[v]
            if not s or not applicable(s,r):continue
            i=NAMES.index(s[:-1]);t=int(T[j,i])
            if t<0:continue
            feat=score_features(v,r,t,b,Q[j],state);features.append(feat)
            glob=gc[i,t];loc=vc[v,i,t]
            gp=np.asarray([(glob[k]+1)/(sum(glob.values())+19) if k!=t else 0 for k in range(20)])
            lp=np.asarray([(loc[k]+20*gp[k])/(sum(loc.values())+20) if k!=t else 0 for k in range(20)])
            meta.append((v,r,g,t,b,Q[j,2],gp,lp))
        if features:
            xx=np.concatenate(features)
            lg=models['logistic'].predict_proba(xx)[:,1].reshape(-1,3)
            bc=models['boost_cond'].predict_proba(xx)[:,1].reshape(-1,3)
            ba=models['boost_all'].predict_proba(xx)[:,1].reshape(-1,3)
            for j,(v,r,g,t,b,c,gp,lp) in enumerate(meta):
                boats=COMBOS[t]
                conditional=normalize([c[groups[t][a]].sum() for a in boats])
                hg=normalize([gp[groups[t][a]].sum() for a in boats])
                hv=normalize([lp[groups[t][a]].sum() for a in boats])
                scores=[np.array(boats),np.array([-b[a][2] for a in boats]),np.array([-b[a][4] for a in boats]),
                        1-c@M[:,np.asarray(boats)-1],conditional,hg,hv,normalize(lg[j]),normalize(bc[j]),normalize(ba[j]),
                        .5*hv+.5*normalize(bc[j]),.5*conditional+.5*normalize(bc[j])]
                drops=[boats[int(np.argmax(s))] for s in scores]
                alts=[max(groups[t][a],key=lambda k:(c[k],-k)) for a in drops]
                # For every dropout method, also compare a prior-only venue/model blend for the incoming boat.
                cp=normalize(np.where(np.arange(20)==t,0,c))
                joint=.5*cp+.5*lp
                alts_blend=[max(groups[t][a],key=lambda k:(joint[k],-k)) for a in drops]
                prev=max(near[t],key=lambda k:(lp[k],c[k],-k))
                direct=max(near[t],key=lambda k:(c[k],-k))
                frozen.append((v,r,g,t,drops,alts,alts_blend,prev,direct))
    # Only here load current-day outcomes. Training never uses current day before forecasting.
    outcomes=results(text(kp));state.learn(d,entries,forecast,outcomes)
    def valid_actual(v,r):
        lanes,pay,_=outcomes.get((v,r),({}, {},''))
        b=pp.get((v,r),{})
        p=pay.get('３連複',{})
        if set(lanes)!=set(b) or set(b)!=set(range(1,7)) or any(lanes[a][0]!=b[a][0] for a in b):return None
        if {x[1] for x in lanes.values() if isinstance(x[1],int)}!=set(range(1,7)) or len(p)!=1:return None
        actual=next(iter(p))
        if actual not in COMBOS or p[actual]<70:return None
        return COMBOS.index(actual),int(p[actual])
    for v,r,t,f in pending:
        y=valid_actual(v,r)
        if y is not None:
            training.append((d,f,np.array([a not in sets[y[0]] for a in COMBOS[t]],dtype=np.int8)))
    for v,r,g,t,drops,alts,blend,prev,direct in frozen:
        y=valid_actual(v,r)
        if y is None:continue
        rows.append({'d':str(d),'v':v,'r':r,'gate':g,'main':t,'actual':y[0],'paid':y[1],
                     'drops':drops,'alts':alts,'blend':blend,'prev':prev,'direct':direct})
def metrics(rs,name,i=None,mode='alts'):
    n=len(rs);m=sum(z['main']==z['actual'] for z in rs);miss=n-m
    one=[z for z in rs if len(sets[z['main']]-sets[z['actual']])==1]
    def alt(z):return z[mode][i] if i is not None else z[mode]
    def drop(z):return z['drops'][i] if i is not None else next(iter(sets[z['main']]-sets[alt(z)]))
    h1=sum(drop(z) not in sets[z['actual']] for z in one)
    hm=sum(drop(z) not in sets[z['actual']] for z in rs if z['main']!=z['actual'])
    hits=sum(alt(z)==z['actual'] for z in rs)
    paid=sum(z['paid'] for z in rs if alt(z)==z['actual']);main_paid=sum(z['paid'] for z in rs if z['main']==z['actual'])
    return {'name':name,'n':n,'main_hits':m,'main_paid':main_paid,'one_drop_n':len(one),'one_drop_correct':h1,
            'one_drop_accuracy':100*h1/len(one) if one else None,'miss_n':miss,'any_miss_correct':hm,
            'any_miss_accuracy':100*hm/miss if miss else None,'unconditional_drop_accuracy':100*hm/n if n else None,
            'second_hits':hits,'second_hit_rate':100*hits/n if n else None,'second_paid':paid,'second_roi':paid/n if n else None,
            'combined_hits':m+hits,'combined_hit_rate':100*(m+hits)/n if n else None,'combined_roi':(paid+main_paid)/(2*n) if n else None}
def table(rs):
    return [metrics(rs,n,i) for i,n in enumerate(names)]+[metrics(rs,n+'_incoming_blend',i,'blend') for i,n in enumerate(names)]+[metrics(rs,'previous_90d_venue',None,'prev'),metrics(rs,'direct_C_near',None,'direct')]
gate=[z for z in rows if z['gate']];dev=[z for z in gate if z['d']<str(split)];test=[z for z in gate if z['d']>=str(split)]
a=table(dev);b=table(test);allg=table(gate);allr=table(rows)
# Selection on development only; report frozen rules in later period.
chosen={k:max(range(len(a)),key=lambda i:(a[i][k],a[i]['one_drop_accuracy'],-i)) for k in ('one_drop_accuracy','second_hit_rate','second_roi')}
out={'dates':[str(first),str(last)],'split':str(split),'all_rows':len(rows),'gate_rows':len(gate),'dev':len(dev),'test':len(test),'development':a,'evaluation':b,'full_gate':allg,'full_all':allr,'chosen':{k:{'dev':a[i],'test':b[i],'all':allg[i]} for k,i in chosen.items()},
     'limitations':'Monthly models fitted exclusively on prior 90 days, training on distinct model tickets. September–October selection; November–December 2 chronological evaluation, previously examined period, not untouched prospective holdout. No archived exhibition/odds used. No production changes. Exactly-one-drop accuracy excludes full matches and multi-drop races; all misses and unconditional accuracy also reported.'}
Path('dropout-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('DROPOUT_RESULT '+json.dumps(out,ensure_ascii=False),flush=True)
