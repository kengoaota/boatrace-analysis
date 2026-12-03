"""Research-only venue/method switching; never emits a formal purchase decision."""
from datetime import date, datetime, timedelta
from pathlib import Path
from functools import lru_cache
from collections import defaultdict, deque
from itertools import combinations
import numpy as np
from .archives import program, results, text

NAMES = ('123','A','B','C','D','E','F','H','H一致')
COMBOS = list(combinations(range(1,7),3))
M = np.eye(6)[np.array(COMBOS)-1].sum(1)
I = np.eye(6)
KEYS = ['-'.join(map(str,x)) for x in COMBOS]
BASE = (2.1,3.1,3.25,3.5,4.0,4.55)
# November retrospective candidates: research fallback, not validated live rules.
NOV = ('123後','123前','A前','H後','H一致後','123後','C前','123前','B後','D後','123前','B後','A後','123後','B前','123後','A前','B後','C前','123後','H後','B前','123後','123後')
START = date(2026,5,1)

def soft(x):
    z=np.exp(x-x.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

class Research:
    def __init__(self):
        self.g=np.zeros(39)
        self.l=np.zeros((24,39))
        self.fast=self.l.copy()
        self.hist=defaultdict(lambda:deque(maxlen=20))
        self.history=deque(maxlen=60)
        self.sums=np.zeros((24,20))
        self.counts=self.sums.copy()
        self.ledger=[]
    def features(self,b,v):
        xx=[]
        for a in range(1,7):
            rid,grade,n,local,m,z=b[a]
            hh=self.hist[v,rid]; nn=len(hh)
            ss=[s for s,_,_ in hh if s is not None and 0<=s<=.6]
            lane=(a-3.5)/2.5; motor=(m-35)/15 if m else 0
            xx.append([*I[a-1],n-5,np.clip((local or n)-n,-3,3),motor,
                       (z-35)/15 if z else 0,(sum(ss)-.17*len(ss))/(8+len(ss))*10,
                       sum(BASE[aa-1]-fin for _,aa,fin in hh)/(8+nn),
                       grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*m,
                       (sum(fin<=3 for _,_,fin in hh)-.5*nn)/(8+nn),nn/20])
        return np.concatenate([M@np.asarray(xx),np.eye(20)],axis=1)
    def predict(self,entries,day):
        X=np.array([self.features(b,v) for v,r,b in entries])
        v=np.array([v for v,r,b in entries]); ii=np.arange(len(v))
        a=soft(X@self.g)
        b=soft(np.einsum('ijk,ik->ij',X,self.l[v-1]))
        c=(a+b)/2
        d=(a+soft(np.einsum('ijk,ik->ij',X,self.fast[v-1])))/2
        Q=np.stack([a,b,c,d],axis=1); picks=Q.argmax(2)
        e=np.empty_like(a); f=e.copy()
        for vv in np.unique(v):
            z=[item for dt,items in self.history if dt>=day-timedelta(days=30)
               for item in items if item[0]==vv]
            n=len(z); prior=np.log([.15,.15,.55,.15])
            loss=np.sum([x[1] for x in z],axis=0) if n else np.zeros(4)
            ret=np.sum([x[2] for x in z],axis=0) if n else np.zeros(4)
            mask=v==vv
            e[mask]=soft(prior-5*loss/(n+50))@Q[mask]
            f[mask]=soft(prior+2*(ret/100-n)/(n+50))@Q[mask]
        hp=(self.sums.sum(0)+15000)/(self.counts.sum(0)+30)
        hp=(self.sums+30*hp)/(self.counts+30)
        payhat=hp[v-1]; j=c.argmax(1); k=e.argmax(1); fj=f.argmax(1)
        fixed=np.where(c[ii,j]*payhat[ii,j]>=100,j,np.where(e[ii,k]*payhat[ii,k]>=100,k,-1))
        agree=np.where((fixed==fj)&(fixed>=0),fixed,-1)
        T=np.column_stack([np.zeros(len(v),int),picks,k,fj,fixed,agree])
        return X,v,Q,picks,T
    def learn(self,day,entries,forecast,outcomes):
        X,v,Q,picks,T=forecast
        valid=[]; Y=[]; daily=[]; pending=[]
        for i,(vv,r,boats) in enumerate(entries):
            lanes,pay,_=outcomes.get((vv,r),({}, {},''))
            p=pay.get('３連複',{})
            normal=(set(lanes)==set(boats) and all(lanes[t][0]==boats[t][0] for t in boats)
                    and {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7))
                    and len(p)==1 and next(iter(p)) in COMBOS and next(iter(p.values()))>=70)
            y=COMBOS.index(next(iter(p))) if normal else -1
            payment=int(next(iter(p.values()))) if normal else 0
            if normal:
                valid.append(i); Y.append(y)
                daily.append((vv,-np.log(np.maximum(Q[i,:,y],1e-12)),np.minimum((picks[i]==y)*payment,500)))
                self.sums[vv-1,y]+=payment; self.counts[vv-1,y]+=1
                for t in boats: pending.append(((vv,boats[t][0]),(lanes[t][3],t,lanes[t][1])))
            if day>=date(2026,9,1):
                self.ledger.append((day,vv,r,normal,y,payment,T[i].tolist()))
        def grad(x,y,w):
            p=soft(x@w); p[np.arange(len(y)),y]-=1
            return np.einsum('ij,ijk->k',p,x)/len(y)
        if valid:
            x=X[valid]; y=np.array(Y); vs=v[valid]
            for _ in range(4): self.g-=.065*(grad(x,y,self.g)+.015*self.g)
            for vv in np.unique(vs):
                z=vs==vv; ix=vv-1
                for _ in range(3):
                    self.l[ix]-=.045*(grad(x[z],y[z],self.l[ix])+.04*(self.l[ix]-self.g))
                    self.fast[ix]-=.085*(grad(x[z],y[z],self.fast[ix])+.10*(self.fast[ix]-self.g))
        for key,val in pending: self.hist[key].append(val)
        self.history.append((day,daily))

@lru_cache(maxsize=1)
def replay(raw,day):
    if not raw: return None,'archive path missing'
    pairs={}
    for bp in Path(raw).rglob('B*.lzh'):
        try: d=datetime.strptime(bp.stem[1:],'%y%m%d').date()
        except ValueError: continue
        kp=bp.with_name('K'+bp.name[1:])
        if START<=d<day and kp.is_file(): pairs[d]=(bp,kp)
    required=[START+timedelta(days=i) for i in range(max(0,(day-START).days))]
    missing=[d for d in required if d not in pairs]
    if missing: return None,f'{len(missing)} pre-day archive pairs missing; first {missing[0]}'
    state=Research()
    for d in required:
        bp,kp=pairs[d]
        pp=program(text(bp))
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()})
                 for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not entries: continue
        forecast=state.predict(entries,d)
        state.learn(d,entries,forecast,results(text(kp)))
    return state,None

def methods(state,venue,day):
    # Previous completed calendar month only; minimum settled count 25.
    end=day.replace(day=1); start=(end-timedelta(days=1)).replace(day=1)
    rows=[z for z in state.ledger if z[1]==venue and start<=z[0]<end]
    def metrics(rows,i,part):
        planned=[z for z in rows if z[6][i]>=0 and (part=='全' or (z[2]<=6)==(part=='前'))]
        settled=[z for z in planned if z[3]]
        paid=sum(z[5] for z in settled if z[4]==z[6][i])
        return {'settled':len(settled),'unresolved':len(planned)-len(settled),
                'roi':paid/len(settled) if settled else None,
                'conservative_roi':paid/len(planned) if planned else None}
    stats={}
    for i,name in enumerate(NAMES):
        for part in ('全','前','後'):
            m=metrics(rows,i,part)
            recent=[z for z in state.ledger if z[1]==venue and day-timedelta(days=14)<=z[0]<day]
            older=[z for z in state.ledger if z[1]==venue and day-timedelta(days=28)<=z[0]<day-timedelta(days=14)]
            m['recent_14d']=metrics(recent,i,part)
            m['previous_14d']=metrics(older,i,part)
            stats[name+part]=m
    eligible=[k for k,m in stats.items() if m['settled']>=25]
    selected=max(eligible,key=lambda k:(stats[k]['roi'],stats[k]['settled'],k)) if eligible else None
    return {'selected':selected,'methods':stats,'evaluation_month':str(start)[:7]}

def applicable(method,race):
    return bool(method) and (method.endswith('全') or (race<=6)==method.endswith('前'))

def publish(root,races,raw,read,write_json,boat_data,now):
    day=date.fromisoformat(root.name)
    if now.date()!=day or not races: return
    plan_path=root/'research_venue_plan.json'
    plan=read(plan_path)
    state,error=replay(raw,day)
    if plan is None:
        plans={str(v):methods(state,v,day) if state is not None else
               {'selected':NOV[v-1] if day.year==2026 and day.month==12 else None,'methods':{},
                'evaluation_month':'2026-11' if day.year==2026 and day.month==12 else None}
               for v in range(1,25)}
        plan={'date':root.name,'locked_at':now.isoformat(),'policy':'research-v1',
              'source':'prior-month archive replay' if state is not None else 'November retrospective fallback',
              'archive_error':error,'venues':plans}
        write_json(plan_path,plan)
    path=root/'research_venue_latest.json'
    prior=read(path,{})
    saved={x['key']:x for x in prior.get('races',[])}
    entries=[]; keys=[]
    for key,row in races.items():
        v,r=map(int,key.split('-'))
        cutoff=row.get('deadline_jst')
        if row.get('status')!='scheduled' or not cutoff: continue
        deadline=datetime.fromisoformat(f'{day}T{cutoff}:00+09:00')
        if now>=deadline: continue
        entry=read(root/'morning_entries'/f'{key}.json',{})
        boats=boat_data(entry) if entry.get('status')=='saved' else {}
        if key in saved:
            if saved[key].get('all_methods') or state is None or set(boats)!=set(range(1,7)): continue
        if state is not None and set(boats)==set(range(1,7)):
            entries.append((v,r,boats)); keys.append(key)
        selected=plan['venues'][str(v)]['selected']
        if not applicable(selected,r): candidate=None
        elif selected.startswith('123'): candidate='1-2-3'
        else: candidate=None
        saved[key]={'key':key,'venue':v,'race':r,'cutoff':deadline.isoformat(),
                    'calculated_at':now.isoformat(),'selected':selected,'quality':'reference',
                    'decision':'hold','combination':candidate,
                    'reason':'research only; no validated prospective return',
                    'candidates':{'123'+part:'1-2-3' for part in ('全','前','後') if applicable('123'+part,r)}}
    if state is not None and entries:
        T=state.predict(entries,day)[-1]
        for key,t in zip(keys,T):
            row=saved[key]; r=row['race']
            row['candidates']={name+part:KEYS[int(t[i])] if t[i]>=0 else None
                 for i,name in enumerate(NAMES) for part in ('全','前','後') if applicable(name+part,r)}
            row['combination']=row['candidates'].get(row['selected'])
            row['all_methods']=True
    payload={'date':root.name,'quality':'reference','policy':'research-v1','plan':plan_path.name,
             'archive_error':error,'races':sorted(saved.values(),key=lambda x:(x['cutoff'],x['key']))}
    if prior!=payload: write_json(path,payload)
