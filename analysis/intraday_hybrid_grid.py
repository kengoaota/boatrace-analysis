"""Compare intraday hybrid selection and abstention using saved shadow ledger."""
import sys,json,itertools
from pathlib import Path
from datetime import datetime,date,timedelta
from collections import Counter,defaultdict
import numpy as np
ledger,coefpath,root,code,state=sys.argv[1:]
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
out={};full={}
for c,rs in cohorts.items():
    prepared=prepare(rs);summaries={};byname={r['name']:r for r in rules}
    for rule in rules:summaries[rule['name']]=split(run(prepared,rule))
    viable=[k for k,v in summaries.items() if (v['development']['coverage_pct'] or 0)>=70]
    # select net profit on a common eligible cohort; avoid picking a high ROI on a handful of races
    chosen=max(viable,key=lambda k:(summaries[k]['development']['profit'],-summaries[k]['development']['switches']))
    ns=[k for k in viable if byname[k]['skip']==0]
    chosen_no_skip=max(ns,key=lambda k:(summaries[k]['development']['profit'],-summaries[k]['development']['switches']))
    top=sorted(viable,key=lambda k:summaries[k]['development']['profit'],reverse=True)[:5]
    selected={}
    for k in dict.fromkeys(['fixed_A',chosen,chosen_no_skip]+top):
        rr=run(prepared,byname[k]);selected[k]=dict(rule=byname[k],**summaries[k],daily={d:metrics([r for r in rr if r['day']==d]) for d in sorted({r['day'] for r in rr})})
    out[c]=dict(selected=chosen,selected_no_skip=chosen_no_skip,results=selected,counts_by_day=dict(Counter(r['day'] for r in rs)),tested=len(rules))
    full[c]=summaries
report=dict(report=out,added_dec7=dict(added),public_day_error=err,limitations=['development Dec1-3 only; Dec4-6 evaluation; Dec7 extension already observed in earlier research, not prospective','strict cohort requires saved entries and exhibition; historical rider histories still retrospective','result fetch time strictly precedes decision; no result data used in forecasts','skip thresholds are hypothetical coverage experiments, not profit guarantees','selection uses common cohort net profit and >=70% development coverage; no evaluation re-selection','no saved intraday result timestamps before Dec1 in live branch'])
Path('intraday-hybrid-grid.json').write_text(json.dumps({**report,'all_rules':full},ensure_ascii=False,indent=2))
print(json.dumps({**report,'report':{c:{**a,'results':{k:v for k,v in a['results'].items() if k in ('fixed_A',a['selected'],a['selected_no_skip'])}} for c,a in out.items()}},ensure_ascii=False))
