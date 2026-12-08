"""Entry-only research reference: frozen v0.3 weights, verified prior-day history.
No odds, exhibition, or same-day result features. Never overwrite legacy forecasts."""
import argparse,collections,hashlib,json,math,sys
from datetime import date,datetime,timedelta
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import JST,boat_data,entry_only_reference
from model.trifecta import settle
from model.exhibition14_dual import settle_trio
POLICY='entry-only-verified-prior-day-v1'
def read(p,default=None):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return default
def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    s=json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n'
    if p.exists() and p.read_text()==s:return
    t=p.with_suffix('.tmp');t.write_text(s);t.replace(p)
def project(state):
    """Course is deliberately absent: the entry-only feature path never accesses it."""
    out=collections.defaultdict(lambda:collections.deque(maxlen=20))
    for v,r,rows in state['histories']:
        key=(int(v),int(r))
        if key in out or len(rows)>20:raise ValueError('duplicate or oversized history')
        for st,lf in rows:
            l,f=lf
            if l not in range(1,7) or f not in range(1,7) or (st is not None and not math.isfinite(st)):raise ValueError('invalid history row')
            out[key].append((l,f,None,st))
    return out
def verified(m,s,day):
    through=str(day-timedelta(days=1))
    return bool(m.get('status')=='verified_saved_history' and m.get('history_through')==s.get('history_through')==through and m.get('source_commit') and m['source_commit']==s.get('source_commit') and not any(x.get('missing') for x in m.get('days',[])))
def candidates(root,key,rev,now):
    xs=[(f,read(root/f/f'{key}.json',{})) for f in ('morning_entries','recovery_entries','archive_entries')]
    xs.extend(('timed',read(root/'timed'/key/f'{rev}-{i:02}.json',{}).get('pages',{}).get('racelist',{})) for i in (20,15,10,8))
    valid=[]
    for src,e in xs:
        try:
            at=datetime.fromisoformat(e['fetched_at']);b=boat_data(e)
            if e.get('status')!='saved' or at.tzinfo is None or at>now or at.astimezone(JST).date()!=now.date():continue
            if set(b)!=set(range(1,7)) or len({x[0] for x in b.values()})!=6 or any(not all(math.isfinite(z) for z in x[2:]) for x in b.values()):continue
            valid.append((src,e,b))
        except (KeyError,ValueError,TypeError,IndexError):continue
    if valid and all(tuple(x[2][i][0] for i in range(1,7))==tuple(valid[0][2][i][0] for i in range(1,7)) for x in valid):return valid[0][:2]
    return None,None
def run(a,clock=lambda:datetime.now(JST)):
    today=clock().date();root=a.live/str(today);dest=a.out/str(today)
    m=read(a.state/'manifest.json',{});s=read(a.state/'history.json',{});ok=verified(m,s,today)
    hist=project(s) if ok else {}
    rows=[];sch=read(root/'schedule.json',{}).get('races',{})
    for key,r in sorted(sch.items()):
        try:cut=datetime.fromisoformat(f"{today}T{r['deadline_jst']}:00+09:00")
        except (KeyError,ValueError,TypeError):continue
        rev=cut.strftime('%H%M');p=dest/'predictions'/key/f'{rev}.json';saved=read(p,{});now=clock()
        reason='prior-day history unverified' if not ok else 'entry unavailable or conflicting'
        if not saved and ok and r.get('status')=='scheduled' and now<cut:
            src,e=candidates(root,key,rev,now)
            if e:
                q=entry_only_reference(e,key,cut,hist,(today-timedelta(days=1)).strftime('%Y%m%d'),now,'morning' if src=='morning_entries' else src)
                at=clock()
                if q and now<=at<cut:
                    saved=dict(q,key=key,policy=POLICY,status='saved',virtual_only=True,calculated_at=at.isoformat(),history_status='verified_prior_day',history_source='quant recovered lane/finish/ST projection',history_state_sha=a.state_sha,source_sha=a.source_sha)
                    if at.hour>=8 and saved['phase']=='morning_observed':saved['phase']='intraday_reference'
                    put(p,saved)
        rows.append(saved or dict(key=key,cutoff=cut.isoformat(),status='pending' if now<cut else 'unavailable',reason=reason))
    put(dest/'latest.json',dict(date=str(today),policy=POLICY,history_verified=ok,history_through=m.get('history_through'),races=rows))
    for day in (today-timedelta(days=1),today):
        dd=a.out/str(day);rr=a.live/str(day);score=[]
        for p in dd.glob('predictions/*/*.json'):
            q=read(p,{});raw=read(rr/'results'/f"{q.get('key')}.json",{})
            try:
                if not datetime.fromisoformat(q['entry_at'])<=datetime.fromisoformat(q['calculated_at'])<datetime.fromisoformat(q['cutoff'])<=datetime.fromisoformat(raw['fetched_at']):continue
                t=settle(q['trifecta']['combination'],raw);f=settle_trio(q['trio']['combination'],raw)
                if t is None or f is None:continue
                score.append(dict(key=q['key'],trifecta_paid=t[0],trifecta_hit=t[1],trio_paid=f[0],trio_hit=f[1]))
            except (ValueError,KeyError,TypeError):continue
        if dd.exists():
            n=len(score);metrics=dict(n=n,stake=n*100)
            for k in ('trifecta','trio'):
                y=sum(x[k+'_paid'] for x in score)
                metrics.update({k+'_paid':y,k+'_hits':sum(x[k+'_hit'] for x in score),k+'_roi':y/n if n else None,k+'_profit':y-n*100})
            put(dd/'score.json',dict(policy=POLICY,metrics=metrics,races=score))
    print(json.dumps(dict(date=str(today),history_verified=ok,saved=sum(x['status']=='saved' for x in rows)),ensure_ascii=False),flush=True)
def self_test():
    d=date(2026,12,8);m={'status':'verified_saved_history','history_through':'2026-12-07','source_commit':'x','days':[{'missing':[]}]};s={'history_through':'2026-12-07','source_commit':'x','histories':[[1,1234,[[.16,[2,3]]]]]}
    assert verified(m,s,d) and not verified(m,s,d+timedelta(days=1))
    assert list(project(s)[1,1234])==[(2,3,None,.16)]
    from model.runtime import features
    b={i:(1234+i-2,'A1',6.,5.5,35.,35.) for i in range(1,7)}
    real={(1,1234):[(2,3,4,.16)]}
    import numpy as np
    assert np.array_equal(features(b,1,real)[0],features(b,1,project(s))[0])
    print('entry-only feature projection tests passed')
if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:self_test();raise SystemExit(0)
    p=argparse.ArgumentParser()
    for x in ('state','live','out'):p.add_argument('--'+x,type=Path,required=True)
    for x in ('state-sha','source-sha'):p.add_argument('--'+x,required=True)
    run(p.parse_args())
