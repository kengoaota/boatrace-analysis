"""Compare intraday hybrid selection and abstention using saved shadow ledger."""
import sys,json,itertools
from pathlib import Path
from datetime import datetime,date,timedelta
from collections import Counter,defaultdict
import numpy as np
ledger,coefpath,root,code,state,prior_grid=sys.argv[1:]
root=Path(root);code=Path(code).resolve();state=Path(state)
sys.path[:0]=[str(code),str(code/'scripts')]
from model.exhibition14_features import base_features,shape_and_raw,past_row,extra,ORD
from model.exhibition14_dual import settle_trio
from model.trifecta import settle
from model.preview_policy import select_preview
from model.runtime import boat_data
from exhibition14_import import fetch
from exhibition14_recovery import index_day,time_only
from today_exhibition_inputs import entry,read,DAY
old=json.loads(Path(ledger).read_text())
cohorts=old['shadow_predictions']
coef=json.loads(Path(coefpath).read_text())['coefficients']
names=['A_current','B_first_lane','C_outer_top3','D_venue_lane','E_exhibition_lane']
w=read(state/'weights.json');h=read(state/'history.json')
assert h['as_of_day']==DAY and h['history_through']=='2026-12-06'
assert w['training_n']==27459 and set(coef)==set(names)
W=np.asarray(w['weights'])
def predictions(b,v,a,rider,local):
    times=np.array([[z[2] for z in sorted(a)]])
    shape,raw=shape_and_raw(times);past=np.zeros((1,6,5))
    for l,reg,t in a:
        aa,n=rider.get(str(reg),[0,0]);bb,m=local.get(f'{reg}:{v}',[0,0])
        past[0,l-1]=past_row(raw[0,l-1],aa,n,bb,m)
    x=np.concatenate([base_features(b,v)[None,:,:],extra(times,past)],axis=2)
    lane=np.eye(6)[None,:,:]
    features={'B_first_lane':lane,'C_outer_top3':lane[:,:,4:],
        'D_venue_lane':np.concatenate([lane,x[:,:,13:157]],axis=2),
        'E_exhibition_lane':np.concatenate([(lane[:,:,:,None]*np.concatenate([shape,past],axis=2)[:,:,None,:]).reshape(1,6,-1),shape[:,:,0:1]*x[:,:,9:13]],axis=2)}
    z=np.stack([x@a for a in W],axis=1)
    out={}
    for name in names:
        zz=z.copy()
        for j,c in coef[name].items():zz[:,int(j)-1,:]+=features[name]@np.asarray(c)
        e=np.exp(np.clip(zz,-30,30));i,j,k=ORD.T
        q=e[:,0,i]/e[:,0].sum(axis=1)[:,None]
        q*=e[:,1,j]/(e[:,1].sum(axis=1)[:,None]-e[:,1,i])
        q*=e[:,2,k]/(e[:,2].sum(axis=1)[:,None]-e[:,2,i]-e[:,2,j])
        assert np.allclose(q.sum(axis=1),1)
        order=ORD[q[0].argmax()]+1
        out[name]=('-'.join(map(str,order)),'-'.join(map(str,sorted(order))))
    return out

# Only one additional public day file; no direct official fallback.
_,doc,url,sha,err=fetch(date.fromisoformat(DAY))
idx=index_day(doc);added=Counter()
for key,r in sorted(read(root/'schedule.json').get('races',{}).items()):
    raw=read(root/'results'/f'{key}.json')
    if raw.get('status')!='confirmed':added['unconfirmed']+=1;continue
    try:
        cut=datetime.fromisoformat(f"{DAY}T{r['deadline_jst']}:00+09:00")
        known=datetime.fromisoformat(raw['fetched_at'])
        if known.tzinfo is None or known<cut:raise ValueError('time')
    except (KeyError,TypeError,ValueError):added['bad_time']+=1;continue
    v,n=map(int,key.split('-'));rev=cut.strftime('%H%M')
    records=[read(root/'timed'/key/f'{rev}-{m:02}.json') for m in (20,15,10,8)]+[read(root/'exhibition_live'/key/f'{rev}.json')]
    choices=[read(root/f/f'{key}.json') for f in ('morning_entries','recovery_entries')]+[z.get('pages',{}).get('racelist',{}) for z in records]
    b=next((x for e in choices if (x:=entry(e,cut))),{})
    if not b:added['missing_entry']+=1;continue
    verified=[]
    for e in choices:
        try:
            at=datetime.fromisoformat(e['fetched_at'])
            if e.get('status')=='saved' and at.tzinfo is not None and at<cut and boat_data(e)==b:verified.append(at)
        except (KeyError,TypeError,ValueError):pass
    preview=select_preview(records,cut,cut-timedelta(microseconds=1))
    saved=None
    if preview:
        saved=[(int(z['boat']),b[int(z['boat'])][0],float(z['exhibition_time'])) for z in preview['preview']['boats']]
    a=None
    try:a=time_only(DAY,v,n,idx[v,n],{l:z[0] for l,z in b.items()})
    except (KeyError,TypeError,ValueError,AttributeError):pass
    a=a or saved
    variants=[]
    if a:variants.append(('retrospective',a,cut-timedelta(minutes=10)))
    else:added['missing_preview']+=1
    if saved and verified:
        pa=datetime.fromisoformat(preview['fetched_at'])
        variants.append(('strict_saved_exhibition',saved,max(cut-timedelta(minutes=10),pa,min(verified))))
    for cohort,aa,decision in variants:
        if decision>=cut:continue
        pred=predictions(b,v,aa,h['rider'],h['local'])
        paid={};hits={}
        for name,(t,f) in pred.items():
            z=settle(t,raw);q=settle_trio(f,raw)
            if z is None or q is None:break
            paid[name]=z[0]+q[0];hits[name]=[z[1],q[1]]
        if len(paid)!=5:added['unresolved_settlement']+=1;continue
        cohorts[cohort].append(dict(day=DAY,venue=v,race=n,decision=decision.isoformat(),known=known.isoformat(),pred=pred,paid=paid,hits=hits))
        added[cohort]+=1
# Build only causal features from already observed shadow results. Score = capped payout plus trend.
def prepare(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['day']].append(r)
    out=[]
    for d,rr in sorted(grouped.items()):
        rr=sorted(rr,key=lambda a:(a['decision'],a['venue'],a['race']))
        known_order=sorted(rr,key=lambda a:a['known'])
        for r in rr:
            past=[a for a in known_order if a['known']<r['decision'] and a['decision']<r['decision']]
            local=[a for a in past if a['venue']==r['venue']]
            def features(a):
                y=np.asarray([[z['paid'][m] for m in names] for z in a],float).reshape(-1,5)
                result={}
                for window in (10,20,40,0):
                    p=y[-window:] if window else y
                    if len(p)==0:result[window]=(None,None,None);continue
                    cap=np.minimum(p,2000)/2;actual=p.mean(axis=0)/2
                    score=cap.mean(axis=0)
                    mid=len(p)//2
                    trend=cap[mid:].mean(axis=0)-cap[:mid].mean(axis=0) if mid>=2 else np.zeros(5)
                    result[window]=(actual,score,trend)
                return result
            out.append((r,len(past),len(local),features(past),features(local)))
    return out
# all settings fixed before evaluation, minimum coverage enforced on development.
# Use a capped score to rank; use actual shadow payout for the "all weak" condition.
rules=[dict(national=0,venue=0,window=0,trend=0,skip=0,name='fixed_A')]
for ng,nl,win,tr,skip in itertools.product((10,20,30,40),(3,4,6),(10,20,40,0),(0,.5),(0,80,90,100)):
    rules.append(dict(national=ng,venue=nl,window=win,trend=tr,skip=skip,name=f'g{ng}_v{nl}_w{win}_t{tr}_s{skip}'))
def run(prepared,rule):
    rows=[];current={};last_count={}
    for r,ng,nl,g,l in prepared:
        k=(r['day'],r['venue']);old=current.get(k,0);choice=old;abstain=False
        if rule['name']!='fixed_A' and ng>=rule['national']:
            w=rule['window'];a,s,t=g[w]
            if nl>=rule['venue']:
                aa,ss,tt=l[w]
                # shrink small venue samples toward nationwide performance
                weight=min(.75,nl/(nl+4))
                a=(1-weight)*a+weight*aa;s=(1-weight)*s+weight*ss;t=(1-weight)*t+weight*tt
            score=s+rule['trend']*t
            best=int(np.argmax(score))
            if a[old]<95 and score[best]>=score[old]+5:choice=best
            current[k]=choice
            abstain=bool(rule['skip'] and float(np.max(a))<rule['skip'])
        name=names[choice];paid=r['paid'][name];base=r['paid'][names[0]]
        rows.append(dict(day=r['day'],venue=r['venue'],race=r['race'],decision=r['decision'],model=name,skip=abstain,switched=choice!=old,paid=0 if abstain else paid,base_paid=base,base_same=0 if abstain else base,hits=[0,0] if abstain else r['hits'][name]))
    return rows
def metrics(rows):
    n=len(rows);kept=sum(not r['skip'] for r in rows);paid=sum(r['paid'] for r in rows);b=sum(r['base_paid'] for r in rows);bs=sum(r['base_same'] for r in rows)
    return dict(eligible=n,n=kept,skipped=n-kept,coverage_pct=round(100*kept/n,2) if n else None,stake=200*kept,paid=paid,profit=paid-200*kept,roi=round(paid/(2*kept),2) if kept else None,base_roi=round(b/(2*n),2) if n else None,base_same_roi=round(bs/(2*kept),2) if kept else None,base_profit=b-200*n,delta_profit=paid-200*kept-(b-200*n),switches=sum(r['switched'] for r in rows),hits3t=sum(r['hits'][0] for r in rows),hits3f=sum(r['hits'][1] for r in rows))
def split(rows):
    return dict(development=metrics([r for r in rows if r['day']<='2026-12-03']),evaluation=metrics([r for r in rows if '2026-12-04'<=r['day']<='2026-12-06']),extension_dec7=metrics([r for r in rows if r['day']==DAY]),all=metrics(rows))

# Reproduce only the previously selected rule; do not search the old grid again.
prior=json.loads(Path(prior_grid).read_text())['report']
def shadow_stats(rr,m):
    n=len(rr);paid=sum(r['paid'][m] for r in rr)
    return dict(n=n,stake=200*n,paid=paid,profit=paid-200*n,roi=round(paid/(2*n),2) if n else None,hits3t=sum(r['hits'][m][0] for r in rr),hits3f=sum(r['hits'][m][1] for r in rr))
def groups(rr,key):
    g=defaultdict(list)
    for r in rr:g[str(key(r))].append(r)
    return {k:{m:shadow_stats(a,m) for m in names} for k,a in sorted(g.items())}
def agreement(r,idx):
    c=Counter(tuple(r['pred'][m])[idx] for m in names)
    return max(c.values())
def hindsight(rr):
    n=len(rr);paid=sum(max(r['paid'].values()) for r in rr)
    return dict(n=n,paid=paid,roi=round(paid/(2*n),2) if n else None,profit=paid-200*n,warning='future outcome selects per-race best, not a usable forecast')
def dated(rr):return [r for r in rr if r['day']<='2026-12-03'],[r for r in rr if '2026-12-04'<=r['day']<='2026-12-06'],[r for r in rr if r['day']==DAY]
def key(r):return (r['day'],r['venue'],r['race'])
def summary(add,rr):
    n=len(add);paid=sum(r['paid'][m] for r,m in add)
    return dict(eligible=len(rr),resumed=n,stake=200*n,paid=paid,profit=paid-200*n,roi=round(paid/(2*n),2) if n else None,methods=dict(Counter(m for r,m in add)))
def part(add,rr):
    return dict(development=summary([(r,m) for r,m in add if r['day']<='2026-12-03'],dated(rr)[0]),evaluation=summary([(r,m) for r,m in add if '2026-12-04'<=r['day']<='2026-12-06'],dated(rr)[1]),extension=summary([(r,m) for r,m in add if r['day']==DAY],dated(rr)[2]),all=summary(add,rr))
out={};detail={}
for c,rs in cohorts.items():
    rs=sorted(rs,key=lambda r:(r['decision'],r['venue'],r['race']))
    prepared=prepare(rs);ref=prior[c]['results'][prior[c]['selected']]
    base=run(prepared,ref['rule']);check=metrics(base)
    for fld in ('eligible','n','skipped','stake','paid','profit'):assert check[fld]==ref['all'][fld],(c,fld,check[fld],ref['all'][fld])
    sk={key(r) for r in base if r['skip']};rr=[r for r in rs if key(r) in sk]
    # Decision-time features: previous calendar day / trailing seven days, only known results.
    # Current cohort only; no invented observations before Dec1.
    feature=[]
    for r in rr:
        now=datetime.fromisoformat(r['decision']);day=date.fromisoformat(r['day'])
        seen=[a for a in rs if a['known']<r['decision'] and a['decision']<r['decision']]
        current=sorted([a for a in seen if a['day']==r['day']],key=lambda a:a['known'])
        prior1=[a for a in seen if a['day']==(day-timedelta(days=1)).isoformat()]
        prior7=[a for a in seen if (day-timedelta(days=7)).isoformat()<=a['day']<r['day']]
        def score(a):
            if not a:return None
            y=np.array([[z['paid'][m] for m in names] for z in a],float)/2
            return y.mean(axis=0)
        cur=current[-10:];s=score(cur);older=score(current[-20:-10]);tr=None if s is None or older is None else s-older
        local=[a for a in current if a['venue']==r['venue']][-6:]
        loc=score(local);p1=score(prior1);p7=score(prior7);l7=score([a for a in prior7 if a['venue']==r['venue']])
        # Smooth local evidence towards national average when only a few races exist.
        if p7 is not None and l7 is not None:
            cnt=sum(a['venue']==r['venue'] for a in prior7);wt=cnt/(cnt+12);p7=(1-wt)*p7+wt*l7
        feature.append(dict(r=r,current=s,trend=tr,local=loc,prior1=p1,prior7=p7,n_current=len(cur),n_prior1=len(prior1),n_prior7=len(prior7),n_prior_days=len(set(a['day'] for a in prior7)),agreement3t=agreement(r,0),agreement3f=agreement(r,1)))
    # Predetermined policy families: previous-day or trailing-history support, recovery trend,
    # and agreement. All policies see only the skipped subset and must have positive development
    # profit and at least 10 resumed races before selection. Never pick by evaluation profit.
    candidates=[dict(name='remain_skipped',mode='none')]
    for source,threshold,agree,trend in itertools.product(('current','prior1','prior7','blend'),(80,90,100,110),(1,4,5),(False,True)):
        candidates.append(dict(name=f'{source}_{threshold}_agree{agree}_trend{int(trend)}',mode=source,threshold=threshold,agree=agree,trend=trend))
    def recover(rule):
        a=[]
        if rule['mode']=='none':return a
        for f in feature:
            r=f['r']
            if f['agreement3f']<rule['agree']:continue
            mode=rule['mode']
            if mode=='blend':
                if f['prior7'] is None or f['current'] is None or f['n_prior7']<20:continue
                value=.5*f['current']+.5*f['prior7']
            else:
                value=f[mode]
                if mode=='prior7' and f['n_prior7']<20:continue
                if mode=='prior1' and f['n_prior1']<10:continue
            if value is None:continue
            m=int(np.argmax(value))
            if value[m]<rule['threshold']:continue
            if rule['trend'] and (f['trend'] is None or f['trend'][m]<=0):continue
            a.append((r,names[m]))
        return a
    evaluated={}
    for rule in candidates:
        add=recover(rule);evaluated[rule['name']]=dict(rule=rule,**part(add,rr))
    eligible=[k for k,v in evaluated.items() if k=='remain_skipped' or (v['development']['resumed']>=10 and v['development']['profit']>0)]
    selected=max(eligible,key=lambda k:evaluated[k]['development']['profit'])
    recovered=recover(evaluated[selected]['rule'])
    recovered_keys={key(r):m for r,m in recovered}
    final=[dict(r,skip=False,paid=next(z for z in rr if key(z)==key(r))['paid'][recovered_keys[key(r)]],model=recovered_keys[key(r)],hits=next(z for z in rr if key(z)==key(r))['hits'][recovered_keys[key(r)]]) if key(r) in recovered_keys else r for r in base]
    # Descriptive groups: minimum ten races for compact report; keep full groups in artifact.
    byvenue=groups(rr,lambda r:r['venue'])
    byagreement3t=groups(rr,lambda r:agreement(r,0))
    byagreement3f=groups(rr,lambda r:agreement(r,1))
    byhour=groups(rr,lambda r:r['decision'][11:13])
    byday=groups(rr,lambda r:r['day'])
    bypattern=groups(rr,lambda r:'all_same_order' if agreement(r,0)==5 else 'same_three_different_order' if agreement(r,1)==5 else 'different_three')
    def above(g):
        return [dict(group=k,model=m,**a) for k,b in g.items() for m,a in b.items() if a['n']>=10 and a['roi']>=100]
    hist={m:shadow_stats(rr,m) for m in names}
    out[c]=dict(baseline=check,skipped_by_model=hist,oracle=hindsight(rr),
        skipped_by_day=byday,agreement_trifecta=byagreement3t,agreement_trio=byagreement3f,patterns=bypattern,
        retrospective_groups_above100={'venue':above(byvenue),'hour':above(byhour),'pattern':above(bypattern)},
        selected_policy=selected,selected_result=evaluated[selected],combined=split(final),
        prior_coverage=dict(prior_day_available=sum(f['n_prior1']>=10 for f in feature),trailing_available=sum(f['n_prior7']>=20 for f in feature),full_seven_days=sum(f['n_prior_days']>=7 for f in feature)),
        tested=len(candidates),dev_positive_eligible=len(eligible)-1)
    detail[c]=dict(all_rules=evaluated,venue=byvenue,hour=byhour,skipped_rows=rr,combined_rows=final)
report=dict(report=out,limitations=['All skipped-race method/group returns are retrospective descriptive; oracle chooses from future results and is infeasible.','Policy selection uses Dec1-3 only; Dec4-6 evaluation and Dec7 extension are previously explored historical data, not prospective validation.','No timestamps before Dec1; trailing seven days are partial. Strict cohort has no Dec1-2.','No change to production and no real wagers.'])
Path('skipped-recovery-audit.json').write_text(json.dumps({**report,'details':detail},ensure_ascii=False,indent=2))
# compact log with all five skipped-model rates, grouped winners and selected policy.
print(json.dumps({**report,'report':{c:{**a,'skipped_by_day':{d:{m:{'n':z['n'],'roi':z['roi']} for m,z in b.items()} for d,b in a['skipped_by_day'].items()},'agreement_trifecta':{d:{m:{'n':z['n'],'roi':z['roi']} for m,z in b.items()} for d,b in a['agreement_trifecta'].items()},'agreement_trio':{d:{m:{'n':z['n'],'roi':z['roi']} for m,z in b.items()} for d,b in a['agreement_trio'].items()}} for c,a in out.items()}},ensure_ascii=False))
