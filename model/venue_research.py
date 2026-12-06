"""Research-only venue/method switching; never emits a formal purchase decision."""
from datetime import date, datetime, timedelta
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
from collections import defaultdict, deque
from itertools import combinations
import numpy as np
from .archives import program, results, text, DIGITS
import gzip, hashlib, json, math, re

POLICY="research-selected-v2"
MIN_PROB=.06
MAX_ODDS=15.
MIN_MONTH=25
MIN_TREND=10
CALIBRATION='prior-bin-v1'
CAL_BINS=(0.,.10,.20,.30,.40,.60,.80,.95,1.000001)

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
        self.calibration_cache={}
    def features(self,b,v):
        xx=[]
        for a in range(1,7):
            rid,grade,n,local,m,z=b[a]
            hh=self.hist[v,rid]; nn=len(hh)
            ss=[s for s,_,_ in hh if s is not None and 0<=s<=.6]
            lane=(a-3.5)/2.5; motor=(m-35)/15 if m else 0
            xx.append([*I[a-1],n-5,min(3,max(-3,(local or n)-n)),motor,
                       (z-35)/15 if z else 0,(sum(ss)-.17*len(ss))/(8+len(ss))*10,
                       sum(BASE[aa-1]-fin for _,aa,fin in hh)/(8+nn),
                       grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*m,
                       (sum(fin<=3 for _,_,fin in hh)-.5*nn)/(8+nn),nn/20])
        return np.concatenate([M@np.asarray(xx),np.eye(20)],axis=1)
    def predict(self,entries,day,details=False):
        X=np.array([self.features(b,v) for v,r,b in entries])
        v=np.array([v for v,r,b in entries]); ii=np.arange(len(v))
        a=soft(X@self.g)
        b=soft(np.einsum('ijk,ik->ij',X,self.l[v-1]))
        c=(a+b)/2
        d=(a+soft(np.einsum('ijk,ik->ij',X,self.fast[v-1])))/2
        Q=np.stack([a,b,c,d],axis=1); picks=Q.argmax(2)
        e=np.empty_like(a); f=e.copy()
        grouped=defaultdict(list)
        since=day-timedelta(days=30)
        for dt,items in self.history:
            if dt>=since:
                for item in items:grouped[item[0]].append(item)
        for vv in np.unique(v):
            z=grouped[vv]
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
        # 123 is a fixed ticket; use C probability for this ticket, not a new pick.
        hpick=np.where(fixed==j,c[ii,j],e[ii,k])
        P=np.column_stack([c[:,0],a[ii,picks[:,0]],b[ii,picks[:,1]],c[ii,picks[:,2]],
                           d[ii,picks[:,3]],e[ii,k],f[ii,fj],hpick,hpick])
        P[T<0]=0
        return (X,v,Q,picks,T,P) if details else (X,v,Q,picks,T)
    def learn(self,day,entries,forecast,outcomes,quotes=None):
        X,v,Q,picks,T=forecast[:5]
        P=forecast[5] if len(forecast)>5 else None
        quotes=quotes or {}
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
            if day>=date(2026,8,1):
                flags={label:[gate(float(P[i,j]),odds.get(KEYS[int(t)])) if t>=0 else False
                              for j,t in enumerate(T[i])] for label,odds in quotes.get((vv,r),{}).items()} if P is not None else {}
                self.ledger.append((day,vv,r,normal,y,payment,T[i].tolist(),flags,P[i].tolist() if P is not None else []))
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

def calibrated(state,day):
    """Fit on earlier dates; test on the previous completed month. Never change picks."""
    if day in state.calibration_cache: return state.calibration_cache[day]
    boundary=day.replace(day=1)
    validation_start=(boundary-timedelta(days=1)).replace(day=1)
    rows=[z for z in state.ledger if z[0]<day and z[3] and len(z)>8 and len(z[8])==len(NAMES)]
    def bin_id(p): return min(len(CAL_BINS)-2,max(0,bisect_right(CAL_BINS,p)-1))
    out={}
    for i,name in enumerate(NAMES):
        fit=[(float(z[8][i]),int(z[4]==z[6][i])) for z in rows if z[0]<validation_start and z[6][i]>=0]
        test=[(float(z[8][i]),int(z[4]==z[6][i])) for z in rows if validation_start<=z[0]<boundary and z[6][i]>=0]
        if len(fit)<100 or len(test)<100: continue
        prior=(sum(y for p,y in fit)+1)/(len(fit)+2)
        groups=[[] for _ in CAL_BINS[:-1]]
        for p,y in fit: groups[bin_id(p)].append(y)
        rates=[(sum(g)+30*prior)/(len(g)+30) for g in groups]
        raw=float(np.mean([(p-y)**2 for p,y in test]))
        corrected=float(np.mean([(rates[bin_id(p)]-y)**2 for p,y in test]))
        out[name]={'rates':rates,'fit_n':len(fit),'test_n':len(test),'raw_brier':raw,'calibrated_brier':corrected,
                   'validated':corrected<raw,'fit_through':str(validation_start-timedelta(days=1)),
                   'test_through':str(boundary-timedelta(days=1))}
    state.calibration_cache[day]=out
    return out

def calibrated_probability(cal,name,p):
    rule=cal.get(name,{})
    if not rule.get('validated') or p is None or not math.isfinite(p) or not 0<=p<=1: return None
    i=min(len(CAL_BINS)-2,max(0,bisect_right(CAL_BINS,p)-1))
    return rule['rates'][i]

def monthly_gate(comparison,base_gate):
    """Completed-month trend plus MTD only when sufficiently sampled."""
    if not base_gate: return False,'previous-month/14-day gate unmet'
    months=list(comparison.get('months',{}).values())
    if len(months)!=3: return False,'monthly history unavailable'
    a,b,c=months
    if min(a['settled'],b['settled'])>=MIN_MONTH and a['roi'] is not None and b['roi'] is not None and b['roi']<a['roi']:
        return False,'completed-month trend declining'
    if c['settled']>=MIN_MONTH and c['roi'] is not None and (c['roi']<100 or (b['roi'] is not None and c['roi']<b['roi'])):
        return False,'current-month return declining or below 100%'
    return True,'MTD provisional' if c['settled']<MIN_MONTH else 'monthly gate passed'

def gate(prob,odds):
    return (isinstance(prob,(float,int)) and math.isfinite(prob) and MIN_PROB<=prob<=1
            and type(odds) in (int,float) and math.isfinite(odds) and 1.1<=odds<=MAX_ODDS
            and prob*odds>=1)

def minute(s):
    try:
        h,m=map(int,s.split(':'))
        return h*60+m if 0<=h<24 and 0<=m<60 else None
    except (AttributeError,TypeError,ValueError):
        return None

def archive_quotes(directory,day,program_text):
    """Historical minute labels are only scheduled-cutoff proxies, never live formal data."""
    if not directory: return {}
    folder=Path(directory); f=folder/f'{day}.json.gz'; m=folder/f'{day}.manifest.json'
    if not f.is_file() or not m.is_file(): return {}
    raw=f.read_bytes(); meta=json.loads(m.read_text())
    if meta.get('date')!=str(day) or hashlib.sha256(raw).hexdigest()!=meta.get('sha256'):
        raise ValueError(f'historical odds hash mismatch {day}')
    races=json.loads(gzip.decompress(raw))['races']
    if len(races)!=meta['saved_races'] or len({(r['venue'],r['race']) for r in races})!=len(races):
        raise ValueError(f'historical odds identity mismatch {day}')
    times={}; v=0
    for line in program_text.splitlines():
        match=re.match(r'^(\d{2})BBGN',line)
        if match: v=int(match[1]); continue
        match=re.match(r'^(\d{1,2})R\b.*締切予定(\d\d):(\d\d)',line.translate(DIGITS).strip())
        if match: times[v,int(match[1])]=60*int(match[2])+int(match[3])
    out={}
    for r in races:
        if r['date']!=str(day): raise ValueError('historical odds day mismatch')
        key=r['venue'],r['race']; cutoff=times.get(key)
        if cutoff is None or minute(r.get('source_race_time'))!=cutoff: continue
        observations={}
        for o in r.get('series',{}).get('trio',{}).get('observations',[]):
            t=minute(o.get('time')); odds=o.get('odds',{})
            if o.get('final') or t is None or set(odds)!=set(KEYS): continue
            if not all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in odds.values()): continue
            observations[cutoff-t]=odds
        for label,low,high in [('8exact',8,8),('8asof',8,13),('15exact',15,15)]:
            candidates=[g for g in observations if low<=g<=high]
            if candidates: out.setdefault(key,{})[label]=observations[min(candidates)]
    return out

def replay(raw,day,odds_dir=None):
    """Reference-only fallback for a missing recent suffix; never bridge older gaps."""
    if not raw:return None,'archive path missing'
    names={p.name for p in Path(raw).rglob('*.lzh')}
    for lag in range(3):
        end=day-timedelta(days=lag)
        prev=end-timedelta(days=1)
        if not all(k+prev.strftime('%y%m%d')+'.lzh' in names for k in 'BK'):continue
        state,error=_replay_complete(raw,end,odds_dir)
        if state is None:
            _replay_complete.cache_clear()
            return state,error
        if lag:return state,f'{lag} latest archive day(s) missing; reference history through {prev}'
        return state,error
    return None,'no archive endpoint within two missing days'

@lru_cache(maxsize=3)
def _replay_complete(raw,day,odds_dir=None):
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
        source=text(bp)
        pp=program(source)
        entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()})
                 for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not entries: continue
        forecast=state.predict(entries,d,details=True)
        # Only the completed prior calendar month is needed for historical odds stats.
        month_start=day.replace(day=1)
        prior_start=(month_start-timedelta(days=1)).replace(day=1)
        quotes=archive_quotes(odds_dir,d,source) if prior_start<=d<month_start else {}
        state.learn(d,entries,forecast,results(text(kp)),quotes)
    state.training_through=str(day-timedelta(days=1))
    return state,None

# Preserve the original cache control API for benchmark and worker callers.
replay.cache_clear=_replay_complete.cache_clear
replay.cache_info=_replay_complete.cache_info

def methods(state,venue,day):
    # Previous completed calendar month only; minimum settled count 25.
    end=day.replace(day=1); start=(end-timedelta(days=1)).replace(day=1)
    venue_rows=[z for z in state.ledger if z[1]==venue]
    rows=[z for z in venue_rows if start<=z[0]<end]
    lower=day-timedelta(days=14); upper=day-timedelta(days=28)
    recent=[z for z in venue_rows if lower<=z[0]<day]
    older=[z for z in venue_rows if upper<=z[0]<lower]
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
            m['recent_14d']=metrics(recent,i,part)
            m['previous_14d']=metrics(older,i,part)
            stats[name+part]=m
            old,new=m['previous_14d'],m['recent_14d']
            a,b=old['roi'],new['roi']
            m['trend']=('insufficient' if min(old['settled'],new['settled'])<MIN_TREND else
                        'rising' if round(b,2)>round(a,2) else 'stable' if round(b,2)==round(a,2) else 'falling')
            m['venue_gate']=bool(m['settled']>=MIN_MONTH and m['roi']>=100 and m['trend'] in ('rising','stable'))
            m['odds_filtered']={}
            for label in ('8exact','8asof','15exact'):
                eligible_rows=[z for z in rows if len(z)>7 and z[7].get(label,[False]*9)[i]]
                m['odds_filtered'][label]=metrics(eligible_rows,i,part)
    qualified=[k for k,m in stats.items() if m['venue_gate']]
    references=[k for k,m in stats.items() if m['settled']>=MIN_MONTH]
    pool=qualified or references
    selected=max(pool,key=lambda k:(round(stats[k]['roi'],2),stats[k]['settled'],k)) if pool else None
    return {'selected':selected,'methods':stats,'evaluation_month':str(start)[:7],
            'venue_gate':bool(selected and stats[selected]['venue_gate'])}

def monthly_comparison(state, venue, selected, day, count=3):
    """Compare the same selected method/scope, using only dates before forecast day."""
    months={}
    starts=[day.replace(day=1)]
    for _ in range(count-1):
        starts.insert(0,(starts[0]-timedelta(days=1)).replace(day=1))
    for start,stop in zip(starts,starts[1:]+[day]):
        label=start.strftime('%Y-%m')
        months[label]={'roi':None,'settled':0,'unresolved':0}
        if state is None or not selected:
            continue
        name,part=selected[:-1],selected[-1]
        if name not in NAMES or part not in ('全','前','後'):
            continue
        i=NAMES.index(name)
        planned=[z for z in state.ledger if z[1]==venue and start<=z[0]<stop
                 and z[6][i]>=0 and (part=='全' or (z[2]<=6)==(part=='前'))]
        settled=[z for z in planned if z[3]]
        paid=sum(z[5] for z in settled if z[4]==z[6][i])
        months[label]={'roi':paid/len(settled) if settled else None,
                       'settled':len(settled),'unresolved':len(planned)-len(settled)}
    a,b=list(months.values())[-2:]
    delta=round(b['roi']-a['roi'],1) if a['roi'] is not None and b['roi'] is not None else None
    trend='insufficient' if delta is None else 'rising' if delta>0 else 'falling' if delta<0 else 'stable'
    return {'selected':selected,'through':getattr(state,'training_through',str(day-timedelta(days=1))) if state is not None else None,
            'basis':'same_method_scope_before_live_odds_filter','months':months,
            'delta_pp':delta,'trend':trend,'provisional':min(a['settled'],b['settled'])<MIN_MONTH}


def select_half(stats,part):
    """Select independently for 1–6R or 7–12R from pre-day replay stats."""
    candidates={k:m for k,m in stats.items()
                if k.endswith(part) and m.get('settled',0)>=MIN_MONTH
                and m.get('roi') is not None}
    qualified=[k for k,m in candidates.items() if m.get('venue_gate')]
    pool=qualified or list(candidates)
    return max(pool,key=lambda k:(round(candidates[k]['roi'],2),candidates[k]['settled'],k)) if pool else None


def applicable(method,race):
    return bool(method) and (method.endswith('全') or (race<=6)==method.endswith('前'))

def stamp_time(value):
    try:
        t=datetime.fromisoformat(value)
        return t if t.tzinfo else None
    except (TypeError,ValueError):
        return None

def publish(root,races,raw,read,write_json,boat_data,now,odds_dir=None,clock=None):
    day=date.fromisoformat(root.name)
    if now.date()!=day or not races: return
    plan_path=root/'research_venue_plan_v2.json'
    plan=read(plan_path)
    state,error=replay(raw,day,odds_dir)
    now=clock() if clock else now
    if now.date()!=day: return
    training_through=getattr(state,'training_through',str(day-timedelta(days=1))) if state is not None else None
    stale=bool(state is not None and (error or training_through!=str(day-timedelta(days=1))))
    verified=state is not None and not stale
    if plan is None or (not plan.get('verified_replay') and state is not None and
                        (verified or plan.get('training_through')!=training_through)):
        from types import SimpleNamespace
        byvenue=defaultdict(list)
        if state is not None:
            for item in state.ledger: byvenue[item[1]].append(item)
        plans={str(v):methods(SimpleNamespace(ledger=byvenue[v]),v,day) if state is not None else
               {'selected':None,'methods':{},'venue_gate':False,'evaluation_month':None}
               for v in range(1,25)}
        plan={'date':root.name,'locked_at':now.isoformat(),'policy':POLICY,
              'verified_replay':verified,'training_through':training_through,'source':'prior-day B/K replay' if verified else 'stale prior B/K reference' if stale else 'archive incomplete',
              'archive_error':error,'venues':plans,
              'historical_odds_source':'verified day files; official scheduled cutoff minute; not live validation' if odds_dir else None}
        if state is None:
            seed=read(Path(__file__).with_name('venue_alignment_dec03.json'),{})
            if seed.get('date')==root.name:
                plan['venues']=seed['venues']
                plan['source']='verified offline replay; live inference pending archive restore'
        # Lock two independent selections on creation; never rewrite a verified old plan.
        plan['selection_policy']='half-day-reference-v1'
        for p in plan['venues'].values():
            p['selected_by_half']={part:select_half(p.get('methods',{}),part)
                                   for part in ('前','後')}
        write_json(plan_path,plan)
    path=root/'research_venue_latest_v2.json'
    prior=read(path,{})
    saved={x['key']:x for x in prior.get('races',[])}
    entries=[]; keys=[]; comparisons={}
    for key,row in races.items():
        v,r=map(int,key.split('-'))
        cutoff=row.get('deadline_jst')
        if row.get('status')!='scheduled' or not cutoff: continue
        deadline=datetime.fromisoformat(f'{day}T{cutoff}:00+09:00')
        if now>=deadline: continue
        p=plan['venues'][str(v)]
        split=plan.get('selection_policy')=='half-day-reference-v1'
        selected=(p.get('selected_by_half',{}).get('前' if r<=6 else '後')
                  if split else p['selected'])
        chosen=p['methods'].get(selected,{})
        if (v,selected) not in comparisons:
            comparisons[v,selected]=monthly_comparison(state,v,selected,day)
        comparison=comparisons[v,selected]
        if (v,selected,4) not in comparisons:
            comparisons[v,selected,4]=monthly_comparison(state,v,selected,day,count=4)
        display_monthly=comparisons[v,selected,4]
        # Preserve a frozen live prediction. An archive-only reference can be
        # replaced by a separately timestamped live entry before cutoff.
        has_live_entry=any(read(root/folder/f'{key}.json',{}).get('status')=='saved'
                           for folder in ('morning_entries','recovery_entries'))
        has_live_entry=has_live_entry or any(
            read(root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json',{}).get('pages',{}).get('racelist',{}).get('status')=='saved'
            for slot in (20,8))
        if (key in saved and saved[key].get('cutoff')==deadline.isoformat() and saved[key].get('all_methods')
            and (saved[key].get('entry_source')!='archive program' or not has_live_entry)
            and not (training_through and (saved[key].get('training_through') or '')<training_through)):
            if state is not None or not saved[key].get('monthly_comparison'):
                saved[key]['monthly_comparison']=comparison
                saved[key]['display_monthly_comparison']=display_monthly
            continue
        sources=[('morning',read(root/'morning_entries'/f'{key}.json',{})),
                 ('recovery',read(root/'recovery_entries'/f'{key}.json',{}))]
        for slot in (20,8):
            sources.append((f'{slot}-minute entry',read(root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json',{}).get('pages',{}).get('racelist',{})))
        sources.append(('archive program',read(root/'archive_entries'/f'{key}.json',{})))
        entry_source=None; boats={}
        for source,entry in sources:
            received=stamp_time(entry.get('fetched_at'))
            if entry.get('status')=='saved' and received and received<=now and received<deadline:
                boats=boat_data(entry)
                if set(boats)==set(range(1,7)):
                    entry_source=source; entry_at=received.isoformat();break
        if state is not None and set(boats)==set(range(1,7)):
            entries.append((v,r,boats)); keys.append(key)
        elif key in saved and saved[key].get('cutoff')==deadline.isoformat() and saved[key].get('selected')==selected:
            if state is not None or not saved[key].get('monthly_comparison'):
                saved[key]['monthly_comparison']=comparison
                saved[key]['display_monthly_comparison']=display_monthly
            continue
        candidate='1-2-3' if selected and selected.startswith('123') and applicable(selected,r) else None
        saved[key]={'key':key,'venue':v,'race':r,'cutoff':deadline.isoformat(),
                    'calculated_at':now.isoformat(),'selected':selected,'quality':'reference',
                    'policy':POLICY,'decision':'hold','combination':candidate,'probability':None,
                    'venue_gate':bool(chosen.get('venue_gate',False)) if split else p.get('venue_gate',False),
                    'selection_policy':plan.get('selection_policy','single-venue-legacy'),
                    'monthly':chosen,'evaluation_month':p.get('evaluation_month'),
                    'monthly_comparison':comparison,'display_monthly_comparison':display_monthly,
                    'training_through':training_through,'history_status':'stale_reference' if stale else 'complete_BK' if verified else 'unavailable',
                    'reason':'selected method input unavailable' if state is None or not entry_source else 'calculation pending',
                    'entry_source':entry_source,'entry_at':entry_at if entry_source else None}
    if state is not None and entries:
        cal=calibrated(state,day)
        *_,T,P=state.predict(entries,day,details=True)
        calculated=clock() if clock else now
        for key,t,probs in zip(keys,T,P):
            row=saved[key]; r=row['race']
            if calculated>=datetime.fromisoformat(row['cutoff']):
                del saved[key];continue
            row['calculated_at']=calculated.isoformat()
            row['candidates']={name+part:KEYS[int(t[i])] if t[i]>=0 else None
                 for i,name in enumerate(NAMES) for part in ('全','前','後') if applicable(name+part,r)}
            row['candidate_probabilities']={name+part:float(probs[i]) if t[i]>=0 else None
                 for i,name in enumerate(NAMES) for part in ('全','前','後') if applicable(name+part,r)}
            row['combination']=row['candidates'].get(row['selected'])
            row['raw_probability']=row['candidate_probabilities'].get(row['selected'])
            row['calibration_policy']=CALIBRATION
            name=row['selected'][:-1] if row['selected'] else ''
            row['probability']=calibrated_probability(cal,name,row['raw_probability'])
            row['calibration_validation']=cal.get(name)
            row['probability_kind']='calibrated' if row['probability'] is not None else 'unavailable'
            if row['combination'] and row['probability'] is None and row['raw_probability'] is not None and 0<row['raw_probability']<=1:
                row['probability']=row['raw_probability'];row['probability_kind']='unvalidated_raw_reference'
            row['venue_gate_original']=row['venue_gate']
            row['venue_gate'],row['monthly_gate_reason']=monthly_gate(row['monthly_comparison'],row['venue_gate'])
            if stale or row['probability_kind']=='unvalidated_raw_reference':row['venue_gate']=False
            row['all_methods']=True
            row['forecast_kind']=('archive_program_reference' if row['entry_source']=='archive program' else
                                  'morning' if row['entry_source']=='morning' and calculated.hour<8 else 'intraday_reference')
            row['reason']='selected candidate awaiting odds' if row['combination'] else 'selected method does not apply to this race or abstained'
            if stale:row['reason']='stale B/K reference; purchase gate disabled'
            elif row['probability_kind']=='unvalidated_raw_reference':row['reason']='raw probability reference; calibration not validated'
            elif row['combination'] and row['probability'] is None:row['reason']='probability calibration has not passed holdout validation'
            if row['combination']:
                archive_only=row['entry_source']=='archive program'
                folder='research_archive_reference' if archive_only else 'research_venue_only'
                path0=root/folder/key/f'{datetime.fromisoformat(row["cutoff"]):%H%M}.json'
                if not path0.exists():
                    write_json(path0,{**row,'shadow_eligible':bool(row['venue_gate']) and not archive_only,'slot':0})
    payload={'date':root.name,'quality':'reference','policy':POLICY,'plan':plan_path.name,
             'archive_error':error,'races':sorted(saved.values(),key=lambda x:(x['cutoff'],x['key']))}
    if prior!=payload: write_json(path,payload)

def update_aligned(root,key,base,records,cutoff,now,read,write_json):
    """Use exactly the selected method's ticket; do not re-rank via another model."""
    if not base or base.get('entry_source')=='archive program' or base.get('policy')!=POLICY or base.get('cutoff')!=cutoff.isoformat() or now>=cutoff:
        return
    if not base.get('all_methods') or not base.get('combination') or base.get('probability') is None:
        return
    if not base.get('training_through') or base['training_through']>=str(cutoff.date()):
        return
    calc=stamp_time(base.get('calculated_at')); entry=stamp_time(base.get('entry_at'))
    if not calc or not entry or not entry<=calc<=now: return
    for record in records:
        slot=record.get('slot')
        if slot not in (15,8) or record.get('deadline')!=cutoff.isoformat(): continue
        planned=cutoff-timedelta(minutes=slot)
        page=record.get('pages',{}).get('odds3f',{})
        fetched=stamp_time(page.get('fetched_at')); published=stamp_time(page.get('publisher_at'))
        odds=page.get('odds',{})
        if (stamp_time(record.get('planned_at'))!=planned or page.get('status')!='saved'
            or not fetched or not published or not planned<=fetched<=planned+timedelta(seconds=55)
            or not published<=fetched<=now<cutoff or entry>fetched
            or now>planned+timedelta(seconds=90) or set(odds)!=set(KEYS)
            or not all(type(o) in (int,float) and math.isfinite(o) and o>0 for o in odds.values())):
            continue
        path=root/'research_selected'/key/f'{cutoff:%H%M}-{slot:02}.json'
        if path.exists(): continue
        combo=base['combination']; prob=base['probability']; quote=odds[combo]
        eligible=bool(base['venue_gate'] and gate(prob,quote))
        reason=('venue selection threshold unmet' if not base['venue_gate'] else
                'selected ticket expected return/probability/odds condition unmet' if not eligible else
                '15-minute reference; 8-minute pending' if slot==15 else
                'same-policy prospective validation not established')
        decision='hold' if eligible else 'skip'
        payload={k:base[k] for k in ('key','venue','race','cutoff','selected','policy','combination','probability',
                                     'evaluation_month','monthly','venue_gate','training_through','forecast_kind')}
        payload.update(history_status=base.get('history_status'),probability_kind=base.get('probability_kind'),selection_policy=base.get('selection_policy','single-venue-legacy'),calibration_policy=base.get('calibration_policy','raw-v2'),raw_probability=base.get('raw_probability'),monthly_comparison=base.get('monthly_comparison'),slot=slot,calculated_at=now.isoformat(),base_calculated_at=base['calculated_at'],
                       odds_at=fetched.isoformat(),publisher_at=published.isoformat(),observed_odds=quote,
                       expected_return=prob*quote,expectation_kind='selected_method_probability_times_observed_odds',
                       quality='reference',decision=decision,reason=reason,shadow_eligible=eligible,validated=False)
        write_json(path,payload)

def aligned_summary(root,key,base,cutoff,read):
    if not base or base.get('policy')!=POLICY: return None
    updates=[read(root/'research_selected'/key/f'{cutoff}-{slot:02}.json') for slot in (15,8)] if cutoff else []
    latest=next((x for x in reversed(updates) if x and x.get('selected')==base.get('selected')
                 and x.get('cutoff')==base.get('cutoff')),None)
    return {'base':base,'latest':latest,'patterns':{'venue_only':base,'15':updates[0] if updates else None,'8':updates[1] if updates else None},'policy':POLICY,'quality':'reference',
            'decision':latest['decision'] if latest else 'hold',
            'reason':latest['reason'] if latest else base.get('reason')}
