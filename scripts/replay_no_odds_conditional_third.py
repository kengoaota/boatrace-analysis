"""Research replay of a conditional third-boat model. No observed odds; day-frozen training."""
import argparse,json,gzip,csv
from collections import defaultdict,Counter
from datetime import date,timedelta
from pathlib import Path
from itertools import combinations
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS,soft
pairs=list(combinations(range(1,7),2)); pi={a:i for i,a in enumerate(pairs)}; ci={a:i for i,a in enumerate(COMBOS)}
P=np.array([[i for i,c in enumerate(COMBOS) if set(a)<=set(c)] for a in pairs])
T=np.array([[next(t for t in COMBOS[j] if t not in a)-1 for j in P[i]] for i,a in enumerate(pairs)])
def run(raw,first,last,out):
    S=defaultdict(lambda:[0,0,0,0,0]);cov=Counter();state=Research();G=np.zeros(13);V=np.zeros((24,13));counts=np.ones((24,20));changes=Counter();missing=[]
    def record(k,tix,y,p):
        z=S[k];z[0]+=1;z[1]+=len(tix);a=p if y in tix else 0;z[2]+=int(a>0);z[3]+=a;z[4]=max(z[4],a)
    def fit(X,Y,vs):
        nonlocal G,V
        for _ in range(3):
            p=soft(X@G);p[np.arange(len(Y)),Y]-=1;G-=.12*(np.einsum('ij,ijk->k',p,X)/len(Y)+.02*G)
        for v in np.unique(vs):
            m=vs==v;x=X[m];y=Y[m]
            for _ in range(2):
                p=soft(x@V[v]);p[np.arange(len(y)),y]-=1;V[v]-=.08*(np.einsum('ij,ijk->k',p,x)/len(y)+.12*(V[v]-G))
    with gzip.open(out.with_name('no_odds_conditional_third_details.csv.gz'),'wt',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['date','venue','race','actual','original','anchor_type','anchors','rule','virtual_tickets','hit','stake','paid','profit'])
        for i in range((last-first).days+1):
            d=first+timedelta(days=i);bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(str(d));continue
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
            if not entries:continue
            forecast=state.predict(entries,d,details=True);Q=forecast[2];outcome=results(text(kp));xs=[];ys=[];vs=[];pending=[]
            for j,(v,r,b) in enumerate(entries):
                lanes,pay,_=outcome.get((v,r),({}, {},''));p=pay.get('３連複',{})
                if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):cov['excluded']+=1;continue
                actual=tuple(sorted(t for t in lanes if lanes[t][1]<=3))
                if set(p)!={actual} or p[actual]<70:cov['excluded']+=1;continue
                y=ci[actual];cov['valid']+=1;q=Q[j,3];orig=int(q.argmax());c=COMBOS[orig]
                form=np.array([[b[a][2]-5,(b[a][3] or b[a][2])-5,(b[a][4]-35)/15 if b[a][4] else 0,(b[a][5]-35)/15 if b[a][5] else 0,b[a][1]=='A1',b[a][1]=='A2'] for a in range(1,7)])
                qcond=q[P]/np.maximum(q[P].sum(1,keepdims=True),1e-100);xx=np.concatenate([np.eye(6)[T],form[T],np.clip(np.log(np.maximum(qcond,1e-8)),-6,0)[...,None]],axis=-1)
                pri=(counts[v-1]+50*counts.sum(0)/counts.sum())[P];pri/=pri.sum(1,keepdims=True);mix=.65*soft(xx@(.5*G+.5*V[v-1]))+.35*pri
                best=max(combinations(c,2),key=lambda a:q[P[pi[a]]].sum());scopes=['all',str(d)[:7],'dev' if d.month<10 else 'eval','v:'+str(v),'ve:'+str(v) if d.month>=10 else 'vd:'+str(v),'vm:'+str(v)+':'+str(d)[:7]]
                if c==(1,2,3):scopes+=['123_all','123_eval' if d.month>=10 else '123_dev']
                for typ,a in [('numeric',c[:2]),('confidence',best)]:
                    h=pi[a];inds=P[h];old=list(inds).index(orig);rr=list(np.argsort(-mix[h],kind='stable'));alt=[j for j in rr if j!=old];raw=[j for j in np.argsort(-qcond[h],kind='stable') if j!=old];a1=int(inds[alt[0]]);ratio=mix[h,alt[0]]/max(mix[h,old],1e-12)
                    rules={'original':[orig],'raw_alt1':[int(inds[raw[0]])],'learned_alt1':[a1],'learned_top1':[int(inds[rr[0]])],'learned_top2':list(inds[rr[:2]]),'learned_alt2':list(inds[alt[:2]]),'all4':list(inds),'conditional_2':[orig,a1] if .8<=ratio<=1.25 else [int(inds[rr[0]])]}
                    for threshold in (1.1,1.25,1.5):rules['switch_'+str(threshold)]=[a1 if ratio>=threshold else orig]
                    for method,tix in rules.items():
                        for sc in scopes:record((sc,typ,method),tix,y,p[actual])
                        hit=y in tix;stake=100*len(tix);paid=p[actual] if hit else 0
                        writer.writerow([str(d),v,r,''.join(map(str,actual)),''.join(map(str,c)),typ,''.join(map(str,a)),method,';'.join(''.join(map(str,COMBOS[z])) for z in tix),int(hit),stake,paid,paid-stake])
                    changes[typ]+=int(ratio>=1.25)
                for a in combinations(actual,2):
                    h=pi[a];xs.append(xx[h]);ys.append(list(P[h]).index(y));vs.append(v-1)
                pending.append((v-1,y))
            if xs:fit(np.stack(xs),np.asarray(ys),np.asarray(vs))
            for v,y in pending:counts[v,y]+=1
            state.learn(d,entries,forecast,outcome)
    res={}
    for k,(n,t,h,p,mx) in S.items():res['|'.join(k)]={'n':n,'tickets':t,'hits':h,'hit_pct':round(100*h/n,2),'stake':t*100,'paid':p,'roi':round(p/t,2),'profit':p-t*100,'roi_without_max':round((p-mx)/t,2)}
    chosen={}
    for v in range(1,25):
        opts=[(k,z) for k,z in res.items() if k.startswith(f'vd:{v}|') and z['n']>=100 and not k.endswith(('original','all4'))]
        if opts:
            k,z=max(opts,key=lambda x:(x[1]['roi_without_max'],x[0]));chosen[str(v)]={'rule':k.split('|',1)[1],'development':z,'evaluation':res.get(k.replace('vd:','ve:',1))}
    return {'start':str(first),'end':str(last),'coverage':dict(cov),'missing':missing,'changes':dict(changes),'policy':'Prior-day conditional third model; 11 rules for two anchor types; no odds; 100 yen virtual per ticket; Jan-Sep development and Oct onward retrospective evaluation, not untouched prospective validation. Same eligible ordinary results for every rule.','results':res,'development_only_venue_choice':chosen}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();j=run(a.raw,a.start,a.end,a.output);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(j['coverage'],j['missing'])
