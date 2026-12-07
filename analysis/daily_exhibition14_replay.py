"""Daily chronological replay of the frozen production exhibition14 model."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from datetime import date,timedelta,datetime
from collections import defaultdict,Counter
from math import isfinite
dbpath,live,code,st=sys.argv[1:]
live=Path(live);code=Path(code).resolve();st=Path(st)
sys.path[:0]=[str(code),str(code/'scripts')]
from model.exhibition14_dual import predict,settle_trio
from model.trifecta import settle
from model.runtime import read,boat_data
from model.preview_policy import select_preview
from exhibition14_build import live_identity
from exhibition14_import import fetch,normalize
from exhibition14_recovery import index_day,time_only,recover_official
w=read(st/'weights.json',{})
assert w['training_n']==27459 and w['training_end']=='2026-06-30'
start=date(2026,12,1);end=date(2026,12,6)
days=[start-timedelta(days=14)+timedelta(days=i) for i in range(20)]
obs={};coverage={};entries={};pay={};results={}
def nums(c):return tuple(int(n) for n in re.findall('[1-6]',unicodedata.normalize('NFKC',str(c))))
def good(b):
    return set(b)==set(range(1,7)) and len({x[0] for x in b.values()})==6 and all(x[1] in ('A1','A2','B1','B2') and all(isinstance(a,(int,float)) and isfinite(a) for a in x[2:]) for x in b.values())
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for day in days:
        ds=day.isoformat();root=live/ds
        li,sv,scheduled,ls,cancelled=live_identity(live,ds)
        all_b=defaultdict(dict);conflicts=set();pp=defaultdict(lambda:defaultdict(set))
        for v,r,l,reg,g,n,loc,m,b in db.execute('SELECT DISTINCT venue,race,lane,registration,grade,national,local,motor_rate,boat_rate FROM entries WHERE day=?',(ds,)):
            k=(v,r);z=(reg,g,n,loc,m,b)
            if l in all_b[k] and all_b[k][l]!=z:conflicts.add(k)
            all_b[k][l]=z
        for v,r,market,c,y in db.execute("SELECT DISTINCT venue,race,market,combination,yen FROM payouts WHERE day=? AND market IN ('3連単','３連単','3連複','３連複') AND yen>0",(ds,)):
            a=nums(c);m=unicodedata.normalize('NFKC',market)
            if len(a)==len(set(a))==3:pp[v,r][m].add((tuple(sorted(a)) if m=='3連複' else a,int(y)))
        schedule=read(root/'schedule.json',{}).get('races',{})
        rr={}
        for key,r in schedule.items():
            k=tuple(map(int,key.split('-')))
            raw=read(root/'results'/f'{key}.json',{})
            if raw.get('status')=='confirmed':rr[k]=raw
            if k in conflicts:continue
            if k in li and k in all_b and set(all_b[k])==set(range(1,7)) and {l:z[0] for l,z in all_b[k].items()}!=li[k]:conflicts.add(k);continue
            if good(all_b.get(k,{})):continue
            rev=(r.get('deadline_jst') or '').replace(':','')
            rec=[read(root/'timed'/key/f'{rev}-{s:02}.json',{}) for s in (20,15,10,8)]
            choices=[read(root/f/f'{key}.json',{}) for f in ('morning_entries','recovery_entries')]+[z.get('pages',{}).get('racelist',{}) for z in rec]
            for a in choices:
                if a.get('status')!='saved':continue
                b=boat_data(a)
                if good(b):all_b[k]=b;break
        ids={k:{l:z[0] for l,z in b.items()} for k,b in all_b.items() if k not in conflicts and set(b)==set(range(1,7))}
        for k,b in li.items():
            if k not in conflicts and k not in ids:ids[k]=b
        settled={k for k,p in pp.items() if p.get('3連単')}|ls|set(rr)
        if settled&cancelled:raise ValueError('contradictory result/cancellation '+ds)
        for k in cancelled:ids.pop(k,None)
        _,doc,url,sha,err=fetch(day)
        if err in ('http_401','http_403','http_429'):raise ValueError('source denied '+err)
        idx=index_day(doc);matched={};source=Counter()
        for k,b in ids.items():
            a=None
            if k in idx:
                try:a=time_only(ds,*k,idx[k],b);source['public']+=1
                except (ValueError,TypeError,KeyError,AttributeError):pass
            if a is None and k in sv:a=sv[k];source['saved']+=1
            if a:matched[k]=a
        # Official source denied access in the previous run. Do not retry or bypass.
        recovered,errors,denied={}, {'skipped_after_access_denial':len((set(ids)&settled)-set(matched))},False
        matched.update(recovered);source['official']=len(recovered)
        obs[ds]=matched;entries[ds]={k:b for k,b in all_b.items() if k in ids and good(b)};pay[ds]=pp;results[ds]=rr
        coverage[ds]=dict(settled=len(settled),matched_settled=len(set(matched)&settled),observed=len(matched),sources=dict(source),missing_exhibition=len(settled-set(matched)),missing_identity=len(settled-set(ids)),source_error=err,official_errors=errors,source_sha=sha)
        print(json.dumps({'coverage_day':ds,**coverage[ds]},ensure_ascii=False),flush=True)
def summarize(rows):
    n=len(rows);t=sum(x['paid3t'] for x in rows);f=sum(x['paid3f'] for x in rows)
    return dict(n=n,hits3t=sum(x['hit3t'] for x in rows),hits3f=sum(x['hit3f'] for x in rows),stake=200*n,paid3t=t,paid3f=f,paid=t+f,profit=t+f-200*n,roi3t=round(t/n,2) if n else None,roi3f=round(f/n,2) if n else None,roi=round((t+f)/(2*n),2) if n else None)
out={};allrows=[]
for day in days:
    if not start<=day<=end:continue
    ds=day.isoformat();rider=defaultdict(lambda:[0.,0]);local=defaultdict(lambda:[0.,0])
    for i in range(14,0,-1):
        d=(day-timedelta(days=i)).isoformat()
        assert d<ds
        for (v,r),a in obs[d].items():
            mean=sum(z[2] for z in a)/6
            for l,reg,t in a:
                for store,k in ((rider,str(reg)),(local,f'{reg}:{v}')):
                    store[k][0]+=(mean-t)/.1;store[k][1]+=1
    state=(w,dict(rider=dict(rider),local=dict(local),history_through=(day-timedelta(days=1)).isoformat()),'99f8a3f5d696c2aa240263f0e8978ee669d79be1')
    rows=[];excluded=Counter()
    for k in sorted(set(pay[ds])|set(results[ds])):
        v,r=k;b=entries[ds].get(k);a=obs[ds].get(k)
        if not b or not a:excluded['missing_entry_or_preview']+=1;continue
        if any(b[l][0]!=reg for l,reg,t in a):excluded['identity_conflict']+=1;continue
        pp=pay[ds].get(k,{});raw=results[ds].get(k)
        t=pp.get('3連単',set());f=pp.get('3連複',set())
        if raw:
            # Live official settlement includes refunds; use its result only after prediction.
            pass
        elif len(t)!=1 or len(f)!=1:excluded['missing_or_multiple_payout']+=1;continue
        p=predict(b,v,{'boats':[{'boat':l,'exhibition_time':t} for l,reg,t in a]},state)
        if raw:
            s=settle(p['trifecta'],raw);q=settle_trio(p['trio'],raw)
            if s is None or q is None:excluded['unresolved_live_settlement']+=1;continue
        else:
            order,pt=next(iter(t));trio,pf=next(iter(f))
            if tuple(sorted(order))!=trio:excluded['payout_conflict']+=1;continue
            hit=nums(p['trifecta'])==order;hitf=nums(p['trio'])==trio
            s=(pt if hit else 0,int(hit),0);q=(pf if hitf else 0,int(hitf),0)
        rows.append(dict(day=ds,venue=v,race=r,prediction=p['trifecta'],paid3t=s[0],paid3f=q[0],hit3t=s[1],hit3f=q[1],refunds=s[2]+q[2],settlement='live' if raw else 'archive'))
    allrows+=rows;out[ds]=dict(**summarize(rows),coverage=coverage[ds],excluded=dict(excluded),history_through=state[1]['history_through'],history_observed=sum(len(obs[(day-timedelta(days=i)).isoformat()]) for i in range(1,15)),archive_only_settlements=sum(r['settlement']=='archive' for r in rows))
report=dict(days=out,total=summarize(allrows),coverage=coverage,rows=allrows,model_state='99f8a3f5d696c2aa240263f0e8978ee669d79be1',limitations=['retrospective replay using fixed Jan-Jun weights, earlier calendar days only for history','archive settlement uses single winning payouts and may not represent refunds; live result settlement includes refunds','missing inputs excluded; virtual 100 yen per market','official fallback disabled after access denial; use independently saved observations and public historical day files only'])
Path('daily-exhibition14-replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('rows','coverage')},ensure_ascii=False),flush=True)
