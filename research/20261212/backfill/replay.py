"""Offline sidecar replay; no writes to live branches. Run with repo and frozen analysis adapters on PYTHONPATH."""
from pathlib import Path
from types import SimpleNamespace
from datetime import date,datetime,timedelta
from collections import Counter
from urllib.parse import urlsplit,parse_qs
import json,hashlib,gzip,joblib,numpy as np,sys
from scripts.research_shadow import entry,records,read,summarize
from scripts.independent_live import append_history,NAMES
from scripts.chain_live_runtime import load_chain,extend_predictions
from scripts.axis_eight import history_counts,select,high_odds_axis
from scripts.x20_research_bridge import exclusion_summary
from independent_live_features import indices,build,predict,base,ORD
from model.preview_policy import select_preview
from model.runtime import JST
live=Path('cache/boatrace-live/live')
saved=Path('cache/research-independent-live')
s=Path('tmp')
dest=Path('sidecar')
dest.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def dump(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def freeze(path,x):
    b=(dump(x)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=b:raise ValueError('immutable generation conflict '+str(path))
    else:
        with path.open('xb') as f:f.write(b)
def valid(page,name):
    q=parse_qs(urlsplit(page.get('source','')).query)
    return q.get('hd')==[day.replace('-','')] and q.get('jcd')==[key[:2]] and q.get('rno')==[str(n)] and page.get('page')==name and datetime.fromisoformat(page['deadline'])==cut
def ts(t):return datetime.fromisoformat(t)
def ok(x):
    return x.get('status')=='saved' and x['key']==key and ts(x['cutoff'])==cut and ts(x['calculated_at']).date()==dt and ts(x['calculated_at'])<cut
manifest=read(s/'full.json')
for p,h in manifest['files'].items():
    assert digest((s/p).read_bytes())==h
assert read(s/'manifest.json')['fit_through']<'2026-12-01'
weights=read(s/'linear.json')
models=joblib.load(s/'G.joblib')
src=json.loads(gzip.decompress((s/'history.json.gz').read_bytes()))
a=SimpleNamespace(chain=s/'chain',context_parity=s,t1=s/'t1',vstate=s/'vstate',live=live,recovered=s/'recovered')
def supplement(state,dt):
    from scripts.independent_live import winners
    import re,unicodedata
    used=Counter()
    for num in range(7,dt.day):
        d=date(2026,12,num);dr=live/str(d)
        past=read(s/'recovered'/str(d)/'history.json',{})
        assert past['retrospective'] and past['date']==str(d) and past['source_sha256']
        known={tuple(r[:3]) for r in state['exhibitions']}
        for key,row in read(dr/'schedule.json')['races'].items():
            v,n=map(int,key.split('-'));idx=(d.toordinal(),v,n)
            if idx in known or not row.get('deadline_jst'):continue
            race=read(dr/'results'/(key+'.json'),{})
            if race.get('status')!='confirmed' or ts(race['fetched_at']).date()>=dt:continue
            if (race['venue'],race['race'])!=(v,n):continue
            cutoff=ts(str(d)+'T'+row['deadline_jst']+':00+09:00')
            if not cutoff<ts(race['fetched_at']):continue
            ids={}
            for table in race['tables']:
                if not table or table[0][:3]!=['着','枠','ボートレーサー']:continue
                for r in table[1:]:
                    if len(r)<3:continue
                    l=unicodedata.normalize('NFKC',r[1]).strip()
                    z=re.match(r'^(\d{4})\b',r[2].strip())
                    if z and l in list('123456'):ids[int(l)]=int(z[1])
            if len(ids)!=6 or len(set(ids.values()))!=6:continue
            p=select_preview(records(dr,key,cutoff.strftime('%H%M')),cutoff,cutoff-timedelta(microseconds=1))
            if p:times={int(z['boat']):float(z['exhibition_time']) for z in p['preview']['boats']}
            else:
                times={l:et for l,reg,et,*_ in past['races'].get(key,{}).get('exhibition',[]) if ids.get(l)==reg and 5<et<9}
            if len(times)!=6:continue
            state['exhibitions'].append([*idx,[[l,ids[l],times[l]] for l in range(1,7)]])
            win=winners(race)
            if win:state['short'].append([*idx,[[l,ids[l],int(l==win[0]),int(l in win)] for l in range(1,7)]])
            used[str(d)]+=1
    return used

for j in map(int,sys.argv[1:]):
    dt=date(2026,12,j);day=str(dt);root=live/day
    out=dest/(day+'.json')
    if out.exists():continue
    state={k:[r for r in rows if r[0]<dt.toordinal()] for k,rows in src.items()}
    cov=append_history(state,date(2026,12,6),live,dt,datetime.combine(dt,datetime.min.time(),JST),s/'recovered')
    extra=supplement(state,dt)
    idx=indices(state)
    chain=load_chain(a,dt)
    assert 'history' in chain,chain['status']
    for group in chain['history'].values():
        for reg,items in group.items():group[reg]=[x for x in items if x[0]<dt.toordinal()]
    def index(f):return {x['key']:x for x in read(saved/day/f,{}).get('races',[])}
    old=index('latest.json');xx=index('x20_latest.json')
    counts=history_counts(live,day) if xx else None
    check=Counter();gaps=Counter();rows={}
    for key,r in sorted(read(root/'schedule.json')['races'].items()):
        if not r.get('deadline_jst'):continue
        cut=ts(day+'T'+r['deadline_jst']+':00+09:00');v,n=map(int,key.split('-'));rev=cut.strftime('%H%M')
        # Accept records through nine minutes before cutoff. Do not use 8-minute snapshots.
        limit=cut-timedelta(minutes=9)
        rr=records(root,key,rev)
        b,e=entry(root,key,rr,limit)
        if not b or not valid(e,'racelist'):b={}
        p=select_preview(rr,cut,limit)
        if p and not valid(p,'beforeinfo'):p=None
        seen=old.get(key,{}).get('methods',{})
        originals={m:x['trifecta'].replace('-','') for m,x in seen.items() if ok(x)}
        pred={};detail={'cutoff':cut.isoformat(),'add':pred}
        if not b:gaps['entry']+=1
        elif not p:gaps['preview']+=1
        if b:
            detail['entry_at']=e['fetched_at']
            detail['entry_hash']=digest(dump(e).encode())
            if p:
                detail['ex_at']=p['fetched_at'];detail['ex_hash']=digest(dump(p).encode())
                times=np.array([float(z['exhibition_time']) for z in sorted(p['preview']['boats'],key=lambda z:int(z['boat']))])
                full=predict(build(b,v,times,idx,dt.toordinal()),weights,models)
                full.update(extend_predictions(chain,full,b,v,n,times,p['preview'],dt))
                assert set(full)==set(NAMES)
                tickets={m:summarize(q)['trifecta'].replace('-','') for m,q in full.items()}
            else:
                x=base(b,v);z=np.exp(np.clip(np.asarray(weights['E_venue'])@np.c_[x[:,:6],x[:,13:157]].T,-30,30))
                i,h,k=ORD.T
                q=z[0,i]/z[0].sum()*z[1,h]/(z[1].sum()-z[1,i])*z[2,k]/(z[2].sum()-z[2,i]-z[2,h])
                tickets={'E_venue':summarize(q)['trifecta'].replace('-','')}
            for m,t in tickets.items():
                if m in originals:check[m+('/same' if t==originals[m] else '/different')]+=1
                elif seen.get(m,{}).get('status')!='saved':pred[m]=t
        x=xx.get(key,{})
        if ok(x):
            summary=x.get('exclusion24')
            if not summary:
                raw=read(saved/day/'x20_predictions'/key/rev/'X20_60d_venue_frozen.json',{})
                if ok(raw) and raw['calculated_at']==x['calculated_at'] and summarize(np.array(raw['probabilities']))['trifecta']==x['trifecta']:
                    summary=exclusion_summary(raw['probabilities'],ORD)
            detail['x_at']=x['calculated_at'];detail['x_hash']=digest(dump(x).encode())
            q=originals.get('Q',pred.get('Q'))
            t=x['trifecta'].replace('-','')
            if q:
                pred['QX']=t if q[0]==t[0] else q
                detail['q_at']=seen['Q']['calculated_at'] if 'Q' in originals else 'replay'
            if summary:
                first=select(summary,key[:2],counts)
                i=first['tickets'][0]
                if x.get('optimized_i'):check['I/same' if x['optimized_i']['ticket']==i else 'I/different']+=1
                else:pred['I']=i
                orig=x.get('production_axis8') or {}
                if orig.get('policy')!=first['policy']:pred['8old']=first['tickets']
                else:check['8old/same' if first['tickets']==orig['tickets'] else '8old/different']+=1
                if not orig.get('odds_used'):
                    high=high_odds_axis(summary,key,counts,rr,cut,limit)
                    if high:
                        pred['8high']=high['tickets'];detail['odds_at']=high['odds_at'];detail['odds']=high['ticket_odds']
                    else:gaps['odds']+=1
                else:
                    high=high_odds_axis(summary,key,counts,rr,cut,ts(orig['calculated_at']))
                    if high and high['odds_at']==orig['odds_at']:check['8high/same' if high['tickets']==orig['tickets'] else '8high/different']+=1
        if pred:rows[key]=detail
    print(day,len(rows),gaps,check,flush=True)
    meta=dict(supplement=extra) if j>=8 else {}
    freeze(out,dict(date=day,virtual_only=True,production_eligible=False,retrospective=True,policy=('replay-v2' if j>=8 else 'replay-v1'),**meta,prior_coverage=cov,course_coverage=chain['coverage'],history_gap_1206=j>6,checks=check,gaps=gaps,rows=rows))
