"""Independent forward-only quant fixed recorder using the restored prior-day state.
The relaxed quote window is explicitly a new research policy, not a production model.
"""
import argparse,collections,hashlib,json,math,sys
from datetime import datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import quant_weekly_recovery as weekly_recovery
from quant_history_quality import FULL,PARTIAL,history_status,missing_records
JST=ZoneInfo('Asia/Tokyo')
POLICY='quant-fixed-verified-history-flex-window-v1'
def read(p,default=None):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return default
def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    s=json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n'
    if p.exists() and p.read_text()==s:return
    t=p.with_suffix('.tmp');t.write_text(s);t.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pair(rec,cut,now,keys):
    try:
        if not cut-timedelta(minutes=20)<=now<cut or datetime.fromisoformat(rec['deadline'])!=cut:return False
        if rec.get('slot') not in (8,9,10,15,20):return False
        pub=[];fetch=[]
        for name,expected in keys.items():
            x=rec['pages'][name];p=datetime.fromisoformat(x['publisher_at']);f=datetime.fromisoformat(x['fetched_at'])
            if not cut-timedelta(minutes=20)<=p<=f<=now<cut:return False
            if x.get('status')!='saved' or set(x['odds'])!=expected or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0 for v in x['odds'].values()):return False
            pub.append(p);fetch.append(f)
        return abs(pub[0]-pub[1])<=timedelta(seconds=120) and abs(fetch[0]-fetch[1])<=timedelta(seconds=120)
    except (ValueError,KeyError,TypeError,OverflowError):return False
def compute(x,v,rec,report,core):
    """Same fixed trio weights and rule; only the admissible input window differs."""
    f=rec['pages']['odds3f']['odds'];t=rec['pages']['odds3t']['odds']
    od=np.array([f[core.KEY(c)] for c in core.C]);market=1/od;market/=market.sum()
    p3=np.array([1/t[core.KEY(c)] for c in core.O])@core.G;p3/=p3.sum()
    w=report['weights'];base=core.probs(x,w['base']);local=core.probs(x,w['local_base'][str(v)])
    z=np.log(np.maximum(np.stack([base,local,market,p3],1),1e-12))@w['global_blend']
    q=np.exp(z-z.max());q/=q.sum()
    ratio=np.clip(np.stack([np.ones(20),np.log(od),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],1)@w['payout'],.35,1.5)
    ev=q*od*ratio;valid=(od>=1.1)&(od<=15)&(q>=.06)
    j=int(np.argmax(np.where(valid,ev,-1))) if valid.any() else int(q.argmax())
    trio=core.KEY(core.C[j]);orders=[core.KEY(o) for o in core.O if tuple(sorted(o))==core.C[j]]
    rank=max(orders,key=lambda k:1/t[k]);cond=(1/t[rank])/sum(1/t[k] for k in orders)
    if not np.isfinite(q).all() or not np.isclose(q.sum(),1):raise ValueError('probability check')
    return dict(trio=trio,trio_probability=float(q[j]),trifecta=rank,trifecta_probability=float(q[j]*cond),order_kind='conditional_market_reference',original_rule_pass=bool(valid[j] and ev[j]>=.9))
def run(a,clock=lambda:datetime.now(JST)):
    today=clock().date();through=str(today-timedelta(days=1));root=a.live/str(today);dest=a.out/str(today)
    pinned=a.pinned.resolve();sys.path.insert(0,str(pinned/'generations/v3.0-entry-repair-20261205'))
    from connect_verified import entry_rows,canonical
    import connect_saved as core
    manifest=read(a.state/'manifest.json',{});state=read(a.state/'history.json',{})
    reportpath=pinned/'generations/v3.0/quant_v3_report.json'
    if digest(reportpath)!=core.REPORT_SHA:raise ValueError('baseline report mismatch')
    sch=read(root/'schedule.json',{}).get('races',{})
    quality=history_status(manifest,state,through)
    status=quality in (FULL,PARTIAL)
    omissions=missing_records(manifest.get('days',[]))
    hist=collections.defaultdict(lambda:collections.deque(maxlen=20))
    if status:
        for v,r,rows in state['histories']:
            hist[int(v),int(r)].extend((st,tuple(lf)) for st,lf in rows)
    keys={'odds3f':{core.KEY(x) for x in core.C},'odds3t':{core.KEY(x) for x in core.O}}
    report=read(reportpath);latest=[];weekly_latest=[]
    sys.path.insert(0,str(pinned/'generations/v3.0-weekly-live-20261205'))
    import weekly
    weekly_plan=weekly_recovery.plan(a.out,a.live,today,weekly,clock)
    for key,r in sorted(sch.items()):
        try:cut=datetime.fromisoformat(f"{today}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
        except (KeyError,TypeError,ValueError):continue
        rev=cut.strftime('%H%M');path=dest/'predictions'/key/f'{rev}.json';saved=read(path,{});now=clock();reason='waiting for valid predeadline inputs'
        if not saved and not status:reason='prior-day history not verified'
        wp=dest/'weekly_candidates'/key/f'{rev}.json';ws=read(wp,{})
        if (not saved or not ws) and status and r.get('status')=='scheduled' and cut-timedelta(minutes=12)<=now<cut:
            records=[read(root/'timed'/key/f'{rev}-{slot:02}.json',{}) for slot in (8,9,10,15,20)]
            usable=[x for x in records if pair(x,cut,now,keys)]
            if usable:
                rec=max(usable,key=lambda x:min(datetime.fromisoformat(x['pages'][k]['publisher_at']) for k in keys))
                candidates=[read(root/f/f'{key}.json',{}) for f in ('archive_entries','morning_entries','recovery_entries')]+[x.get('pages',{}).get('racelist',{}) for x in records]
                accepted=[]
                for e in candidates:
                    try:
                        at=datetime.fromisoformat(e['fetched_at'])
                        if at.astimezone(JST).date()!=today or not at<=now:continue
                        boats=entry_rows(e,today,v,n);accepted.append((at,boats,e))
                    except (KeyError,TypeError,ValueError,IndexError):continue
                if accepted and all(canonical(x[1])==canonical(accepted[0][1]) for x in accepted):
                    try:
                        et,boats,entry=max(accepted,key=lambda x:x[0])
                        features=core.features(boats,v,hist)
                        prediction=compute(features,v,rec,report,core)
                        at=clock()
                        if not ws and now<=at<cut and pair(rec,cut,at,keys):
                            try:ws=weekly_recovery.capture(dest,key,cut,now,rec,features,v,report,weekly,core,weekly_plan,through,a.source_sha,a.state_sha,clock,history_status=quality,history_missing=omissions)
                            except (KeyError,TypeError,ValueError,ArithmeticError) as ex:reason='weekly: '+str(ex)
                        at=clock()
                        if not saved and now<=at<cut and pair(rec,cut,at,keys):
                            saved=dict(key=key,model='quant-v3.0-fixed-rule',policy=POLICY,status='saved',research_only=True,virtual_only=True,odds_used=True,history_through=through,history_status=quality,history_missing=omissions,history_state_sha=a.state_sha,source_sha=a.source_sha,cutoff=cut.isoformat(),calculated_at=at.isoformat(),entry_at=et.isoformat(),odds_at={k:rec['pages'][k]['fetched_at'] for k in keys},publisher_at={k:rec['pages'][k]['publisher_at'] for k in keys},source_slot=rec['slot'],**prediction)
                            put(path,saved)
                    except (KeyError,TypeError,ValueError,ArithmeticError) as ex:reason=str(ex)
                else:reason='entry unavailable or conflicting'
            else:reason='complete timestamped odds pair unavailable'
        latest.append(saved or dict(key=key,cutoff=cut.isoformat(),status='pending' if now<cut else 'unavailable',reason=reason))
        weekly_latest.append(weekly_recovery.display(ws) if ws else dict(key=key,cutoff=cut.isoformat(),status='pending' if now<cut else 'unavailable',reason=reason,prior_bets=weekly_plan['venues'][str(v)]['prior_bets'],plan_status=weekly_plan['venues'][str(v)]['status']))
    put(dest/'latest.json',dict(date=str(today),policy=POLICY,history_through=manifest.get('history_through'),history_verified=(quality==FULL),history_usable=status,history_status=quality,history_missing=omissions,research_only=True,races=sorted(latest,key=lambda x:(x['cutoff'],x['key']))))
    put(dest/'weekly_latest.json',dict(date=str(today),policy=weekly_recovery.POLICY,research_only=True,week_start=weekly_plan['week_start'],settled_prior_races=weekly_plan['settled_races'],races=sorted(weekly_latest,key=lambda x:(x['cutoff'],x['key']))))
    print(json.dumps(dict(date=str(today),history_verified=(quality==FULL),history_usable=status,history_status=quality,history_missing=omissions,saved=sum(x['status']=='saved' for x in latest),weekly_recorded=sum(x.get('calculated_at') is not None for x in weekly_latest),weekly_selected=sum(x['status']=='saved' for x in weekly_latest),weekly_prior_races=weekly_plan['settled_races']),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('state','pinned','live','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--state-sha',required=True);p.add_argument('--source-sha',required=True)
    run(p.parse_args())
