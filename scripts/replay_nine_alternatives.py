"""Nine alternatives to an original trio; research-only chronological replay."""
import argparse,json,csv,gzip
from datetime import date,timedelta
from collections import defaultdict,Counter,deque
from pathlib import Path
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS,soft
C=np.array(COMBOS);mask=np.eye(6)[C-1].sum(1);alts=[np.flatnonzero(mask@mask[i]==2) for i in range(20)]
assert all(len(a)==9 for a in alts)
def run(raw,start,end,out):
    state=Research();g=np.zeros(12);vweights=np.zeros((24,12));cnt=np.ones((24,20));cash=np.zeros((24,20));num=np.zeros((24,20));S=defaultdict(lambda:np.zeros(5,dtype=np.int64));hist=defaultdict(lambda:deque(maxlen=70));coverage=Counter();missing=[];rules=[f'{rank}{k}' for rank in ('prob','value','blend') for k in (1,2,3)]
    def record(key,tix,y,p):
        z=S[key];hit=int(y in tix);paid=p*hit;z+=np.array([1,len(tix),hit,paid,0]);z[4]=max(z[4],paid)
    def select(rows,minimum):
        options=[]
        for r in rules:
            n,t,h,p,mx=np.sum([z[r] for _,z in rows],axis=0) if rows else [0]*5
            if n>=minimum and t and (p-mx)/(100*t)>=1:
                options.append(((p-mx+75*40)/(100*(t+40)),r))
        return max(options,default=(0,None))[1]
    def pack(z):
        n,t,h,p,mx=map(int,z)
        return dict(races=n,tickets=t,hits=h,hit_rate=round(100*h/n,2) if n else None,stake=t*100,paid=p,profit=p-t*100,roi=round(p/t,2) if t else None,roi_without_max=round((p-mx)/t,2) if t else None)
    with gzip.open(out.with_name('nine_alternatives_details.csv.gz'),'wt',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['date','venue','race','actual','original','rule','virtual_tickets','hit','stake','paid'])
        for step in range((end-start).days+1):
            d=start+timedelta(days=step);mo=str(d)[:7];bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(str(d));continue
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
            if not entries:continue
            fc=state.predict(entries,d,details=True);Q=fc[2];actuals=results(text(kp));daily=defaultdict(lambda:defaultdict(lambda:np.zeros(5,dtype=np.int64)));X=[];Y=[];V=[];pending=[]
            # All selections frozen before outcomes on this day.
            prev=str(d.replace(day=1)-timedelta(days=1))[:7]
            selection={}
            for v in {v for v,r,b in entries}:
                selection[v]={'global_prior':select(list(hist[0]),300),'venue_prior':select(list(hist[v]),60),'venue_month_prior':select([(dd,z) for dd,z in hist[v] if str(dd)[:7]==prev],30)}
            for i,(v,r,b) in enumerate(entries):
                lanes,pay,_=actuals.get((v,r),({}, {},''));p=pay.get('３連複',{})
                if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):coverage['excluded']+=1;continue
                ac=tuple(sorted(t for t in lanes if lanes[t][1]<=3))
                if set(p)!={ac} or p[ac]<70:coverage['excluded']+=1;continue
                y=COMBOS.index(ac);payout=p[ac];q=Q[i,3];orig=int(q.argmax());a=alts[orig];coverage['valid']+=1
                # The only eligible candidates share exactly two boats with original.
                add=(mask[a]-mask[orig])==1;drop=(mask[a]-mask[orig])==-1
                form=np.array([[b[t][2]-5,(b[t][3] or b[t][2])-5,(b[t][4]-35)/15 if b[t][4] else 0,b[t][1]=='A1'] for t in range(1,7)])
                prior=(cnt[v-1]+40*cnt.sum(0)/cnt.sum())[a];prior/=prior.sum()
                x=np.column_stack([add@np.arange(1,7)/6,drop@np.arange(1,7)/6,add@form,drop@form,np.clip(np.log(np.maximum(q[a],1e-8)),-8,0),np.log(prior)])
                learned=soft(x@(.6*g+.4*vweights[v-1]));prob=.7*learned+.3*prior
                gp=(cash.sum(0)+1500*10)/(num.sum(0)+10);ph=(cash[v-1]+30*gp)/(num[v-1]+30);ph=np.minimum(ph[a],5000)
                scores={'prob':prob,'value':prob*ph,'blend':prob*np.sqrt(ph)}
                tickets={name+str(k):a[np.argsort(-score,kind='stable')[:k]].tolist() for name,score in scores.items() for k in (1,2,3)}
                tickets['original']=[orig];tickets['all9']=a.tolist()
                for name,tix in tickets.items():
                    for scope in ('all',mo,'venue:'+str(v),'venue_month:'+str(v)+':'+mo,'holdout' if d.month>=10 else 'development'):record((scope,name),tix,y,payout)
                    if name in rules:
                        hit=int(y in tix);paid=payout*hit
                        for vv in (0,v):
                            z=daily[vv][name];z[:4]+=np.array([1,len(tix),hit,paid]);z[4]=max(z[4],paid)
                    w.writerow([str(d),v,r,''.join(map(str,ac)),''.join(map(str,COMBOS[orig])),name,';'.join(''.join(map(str,COMBOS[j])) for j in tix),int(y in tix),len(tix)*100,payout if y in tix else 0])
                for name,rule in selection[v].items():
                    if rule is None:continue
                    tix=tickets[rule]
                    for sc in ('all',mo,'venue:'+str(v),'venue_month:'+str(v)+':'+mo,'holdout' if d.month>=10 else 'development'):record((sc,name),tix,y,payout)
                    w.writerow([str(d),v,r,''.join(map(str,ac)),''.join(map(str,COMBOS[orig])),name+':'+rule,';'.join(''.join(map(str,COMBOS[j])) for j in tix),int(y in tix),len(tix)*100,payout if y in tix else 0])
                if y in a:X.append(x);Y.append(list(a).index(y));V.append(v-1);coverage['exact_two']+=1
                pending.append((v-1,y,payout))
            if X:
                x=np.stack(X);y=np.array(Y);vs=np.array(V)
                def grad(x,y,beta):
                    p=soft(x@beta);p[np.arange(len(y)),y]-=1;return np.einsum('ij,ijk->k',p,x)/len(y)
                for _ in range(3):g-=.09*(grad(x,y,g)+.04*g)
                for vv in np.unique(vs):
                    m=vs==vv;vweights[vv]-=.09*(grad(x[m],y[m],vweights[vv])+.15*(vweights[vv]-g))
            for v,y,p in pending:cnt[v,y]+=1;cash[v,y]+=min(p,5000);num[v,y]+=1
            for v,z in daily.items():hist[v].append((d,z))
            state.learn(d,entries,fc,actuals)
    return {'start':str(start),'end':str(end),'coverage':dict(coverage),'missing':missing,'policy':'Original recent model; exactly-two overlap only. Daily prior-only model and historical payout proxies, no observed odds. Global and venue trailing history, prior completed venue month. Selection uses conservative sum of daily max-excluded returns; no future results, no real betting. October onward retrospective holdout, not independent future validation.','results':{'|'.join(k):pack(z) for k,z in S.items()}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));p.add_argument('--output',type=Path,required=True);a=p.parse_args();j=run(a.raw,a.start,a.end,a.output);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(j['coverage'])
