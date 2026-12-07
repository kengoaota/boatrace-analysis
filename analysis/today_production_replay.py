"""Replay frozen production model, no retraining and no result features."""
import json,sys
from datetime import date,datetime,timedelta
from pathlib import Path
from collections import Counter,defaultdict
from math import isfinite
ROOT=Path(sys.argv[1]);CODE=Path(sys.argv[2]).resolve();STATE=Path(sys.argv[3])
sys.path[:0]=[str(CODE),str(CODE/'scripts')]
from model.exhibition14_dual import predict,settle_trio
from model.trifecta import settle
from model.preview_policy import select_preview
from exhibition14_import import fetch
from exhibition14_recovery import index_day,time_only,recover_official
from today_exhibition_inputs import entry,payout,read,valid_times,DAY
w=read(STATE/'weights.json');h=read(STATE/'history.json')
assert h['as_of_day']==DAY and h['history_through']==(date.fromisoformat(DAY)-timedelta(days=1)).isoformat()
state=(w,h,'99f8a3f5d696c2aa240263f0e8978ee669d79be1')
schedule=read(ROOT/'schedule.json')['races']
stats=Counter();rows=[];candidates={};missing={};raws={}
for key,r in sorted(schedule.items()):
    raw=read(ROOT/'results'/f'{key}.json')
    if raw.get('status')=='cancelled':stats['cancelled']+=1;continue
    if raw.get('status')!='confirmed':continue
    stats['confirmed']+=1
    if not payout(raw):stats['unresolved_payout']+=1;continue
    try:cut=datetime.fromisoformat(f"{DAY}T{r['deadline_jst']}:00+09:00")
    except (KeyError,ValueError,TypeError):stats['missing_cutoff']+=1;continue
    v,n=map(int,key.split('-'));k=(v,n);rev=cut.strftime('%H%M')
    records=[read(ROOT/'timed'/key/f'{rev}-{s:02}.json') for s in (20,15,10,8)]+[read(ROOT/'exhibition_live'/key/f'{rev}.json')]
    choices=[read(ROOT/f/f'{key}.json') for f in ('morning_entries','recovery_entries')]+[z.get('pages',{}).get('racelist',{}) for z in records]
    b=next((x for a in choices if (x:=entry(a,cut))),{})
    if not b:stats['missing_entry']+=1;continue
    raws[k]=raw
    preview=select_preview(records,cut,cut-timedelta(microseconds=1))
    if preview:candidates[k]=(b,preview['preview'],'saved_predeadline_exhibition')
    else:missing[k]=b
if missing:
    _,doc,url,sha,err=fetch(date.fromisoformat(DAY))
    stats['public_source_available']=int(doc is not None)
    idx=index_day(doc)
    for k,b in list(missing.items()):
        try:
            if k not in idx:continue
            times=time_only(DAY,*k,idx[k],{l:z[0] for l,z in b.items()})
            candidates[k]=(b,{'boats':[{'boat':l,'exhibition_time':t} for l,reg,t in times]},'retrospective_public')
            del missing[k]
        except (ValueError,KeyError,TypeError,AttributeError):pass
    if err not in ('http_401','http_403','http_429'):
        recovered,errors,denied=recover_official(DAY,sorted(missing),{k:{l:z[0] for l,z in b.items()} for k,b in missing.items()})
        for k,times in recovered.items():
            candidates[k]=(missing.pop(k),{'boats':[{'boat':l,'exhibition_time':t} for l,reg,t in times]},'retrospective_official')
        stats.update({'official_'+k:v for k,v in errors.items()})
stats['missing_exhibition']=len(missing)
for (v,n),(b,preview,source) in sorted(candidates.items()):
    raw=raws[v,n];p=predict(b,v,preview,state)
    a=settle(p['trifecta'],raw);f=settle_trio(p['trio'],raw)
    if a is None or f is None:stats['unresolved_settlement']+=1;continue
    result,pay=payout(raw)
    true_trio='-'.join(sorted(result.split('-')))
    win3f=settle_trio(true_trio,raw)
    rows.append(dict(venue=v,race=n,result=result,odds3t=pay/100,odds3f=win3f[0]/100 if win3f else None,
        source=source,trifecta=p['trifecta'],trio=p['trio'],trifecta_paid=a[0],trio_paid=f[0],trifecta_hit=a[1],trio_hit=f[1],refunds=a[2]+f[2]))
def summary(a):
    n=len(a);t=sum(x['trifecta_paid'] for x in a);f=sum(x['trio_paid'] for x in a)
    return dict(n=n,trifecta_hits=sum(x['trifecta_hit'] for x in a),trio_hits=sum(x['trio_hit'] for x in a),
        stake=200*n,trifecta_paid=t,trio_paid=f,paid=t+f,profit=t+f-200*n,roi=round((t+f)/(2*n),2) if n else None,
        trifecta_roi=round(t/n,2) if n else None,trio_roi=round(f/n,2) if n else None)
actual=read(ROOT/'exhibition14_dual_backtest_day.json')
out=dict(day=DAY,live_sha='33ef56dd7effbd742994a8080e63d2e2234e7721',state_sha=state[2],coverage=dict(stats),replay=summary(rows),
    by_source={k:summary([r for r in rows if r['source']==k]) for k in sorted(set(r['source'] for r in rows))},
    by_venue={str(v):summary([r for r in rows if r['venue']==v]) for v in sorted(set(r['venue'] for r in rows))},
    actual_saved=actual.get('metrics'),actual_rows=actual.get('races'),rows=rows,
    limitation='Retrospective replay uses frozen production model; not historical issued predictions. Missing races excluded. 100 yen per market; virtual only.')
Path('today-production-replay.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
