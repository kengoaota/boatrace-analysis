"""Daily chronological replay of the frozen production exhibition14 model."""
import sys,json,sqlite3,re,unicodedata
from pathlib import Path
from datetime import date,timedelta,datetime
from collections import defaultdict,Counter
from math import isfinite
dbpath,live,code,st,coefpath=sys.argv[1:]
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

# Frozen residual coefficients from July-August calibration; no refit on December.
import numpy as np
from model.exhibition14_features import base_features,shape_and_raw,past_row,extra,probabilities,ORD
coef=json.loads(Path(coefpath).read_text())['coefficients']
names=['A_current','B_first_lane','C_outer_top3','D_venue_lane','E_exhibition_lane']
assert set(coef)==set(names)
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
cohorts={'retrospective':[],'strict_saved_exhibition':[]}; exclusions=Counter()
for day in days:
    if not start<=day<=end:continue
    ds=day.isoformat();root=live/ds
    rider=defaultdict(lambda:[0.,0]);local=defaultdict(lambda:[0.,0])
    for i in range(14,0,-1):
        d=(day-timedelta(days=i)).isoformat();assert d<ds
        for (v,r),a in obs[d].items():
            mean=sum(z[2] for z in a)/6
            for l,reg,t in a:
                for store,k in ((rider,str(reg)),(local,f'{reg}:{v}')):
                    store[k][0]+=(mean-t)/.1;store[k][1]+=1
    schedule=read(root/'schedule.json',{}).get('races',{})
    for (v,r),raw in sorted(results[ds].items()):
        key=f'{v:02}-{r:02}';b=entries[ds].get((v,r));a=obs[ds].get((v,r))
        if not b or not a:exclusions['missing_input']+=1;continue
        if any(b[l][0]!=reg for l,reg,t in a):exclusions['identity_conflict']+=1;continue
        try:
            cut=datetime.fromisoformat(f"{ds}T{schedule[key]['deadline_jst']}:00+09:00")
            known=datetime.fromisoformat(raw['fetched_at'])
            if known.tzinfo is None or known<cut:raise ValueError('invalid result time')
        except (ValueError,KeyError,TypeError):exclusions['invalid_time']+=1;continue
        rev=cut.strftime('%H%M')
        records=[read(root/'timed'/key/f'{rev}-{n:02}.json',{}) for n in (20,15,10,8)]+[read(root/'exhibition_live'/key/f'{rev}.json',{})]
        preview=select_preview(records,cut,cut-timedelta(microseconds=1))
        # For the strict cohort require a saved pre-deadline preview AND actual saved entry.
        entry_choices=[read(root/f/f'{key}.json',{}) for f in ('morning_entries','recovery_entries')]+[z.get('pages',{}).get('racelist',{}) for z in records]
        verified=[]
        for e in entry_choices:
            try:
                bt=boat_data(e);at=datetime.fromisoformat(e['fetched_at'])
                if e.get('status')=='saved' and at.tzinfo is not None and at<cut and good(bt) and bt==b:verified.append(at)
            except (KeyError,ValueError,TypeError):pass
        variants=[('retrospective',a,cut-timedelta(minutes=10))]
        if preview and verified:
            pa=datetime.fromisoformat(preview['fetched_at'])
            aa=[(int(z['boat']),b[int(z['boat'])][0],float(z['exhibition_time'])) for z in preview['preview']['boats']]
            variants.append(('strict_saved_exhibition',aa,max(cut-timedelta(minutes=10),pa,min(verified))))
        for cohort,aa,decision in variants:
            if decision>=cut:continue
            pred=predictions(b,v,aa,rider,local)
            paid={};hits={}
            for name,(t,f) in pred.items():
                z=settle(t,raw);q=settle_trio(f,raw)
                if z is None or q is None:break
                paid[name]=z[0]+q[0];hits[name]=[z[1],q[1]]
            if len(paid)!=5:exclusions['unresolved_settlement']+=1;continue
            cohorts[cohort].append(dict(day=ds,venue=v,race=r,decision=decision.isoformat(),known=known.isoformat(),pred=pred,paid=paid,hits=hits))
# Candidate rules declared before evaluation. No outcome-based selection on evaluation days.
rules=[dict(name='fixed_A',scope='global',mode='fixed')]
for hour in (11,12,13,14):rules.append(dict(name=f'clock_{hour}',scope='global',mode='clock',hour=hour,min_n=10,threshold=95,gap=5))
for n in (10,20,30,40):rules.append(dict(name=f'count_{n}',scope='global',mode='once',min_n=n,threshold=95,gap=5))
for threshold in (80,90,95):
    rules.append(dict(name=f'recheck_{threshold}',scope='global',mode='repeat',min_n=20,threshold=threshold,gap=5))
for n in (10,20,30):
    rules.append(dict(name=f'rolling_{n}',scope='global',mode='repeat',min_n=n,window=n,threshold=95,gap=5))
rules += [dict(name='rolling20_capped',scope='global',mode='repeat',min_n=20,window=20,threshold=95,gap=5,cap=2000),
          dict(name='venue_4',scope='venue',mode='repeat',min_n=4,threshold=95,gap=10),
          dict(name='venue_6',scope='venue',mode='repeat',min_n=6,threshold=95,gap=10),
          dict(name='hybrid_20_4',scope='hybrid',mode='repeat',min_n=4,threshold=95,gap=10)]
def run(rs,rule):
    out=[];switches=[]
    byday=defaultdict(list)
    for r in rs:byday[r['day']].append(r)
    for day,rows in sorted(byday.items()):
        rows=sorted(rows,key=lambda r:(r['decision'],r['venue'],r['race']))
        current=defaultdict(lambda:names[0]);checked=set();lastn=defaultdict(int)
        for r in rows:
            now=r['decision'];scope=rule['scope'];k=0 if scope=='global' else r['venue']
            # Only results observed STRICTLY before decision, no estimated outcome times.
            known=[a for a in rows if a['known']<now and a['decision']<now and (scope=='global' or a['venue']==r['venue'])]
            if scope=='hybrid' and len(known)<rule.get('min_n',0):
                known=[a for a in rows if a['known']<now and a['decision']<now];minimum=20
            else:minimum=rule.get('min_n',0)
            known.sort(key=lambda a:a['known'])
            mode=rule['mode'];due=False
            if mode!='fixed' and len(known)>=minimum:
                if mode=='clock':due=k not in checked and int(now[11:13])>=rule['hour']
                elif mode=='once':due=k not in checked
                elif mode=='repeat':due=len(known)>=lastn[k]+(3 if scope!='global' else 10)
            if due:
                checked.add(k);lastn[k]=len(known)
                z=known[-rule['window']:] if 'window' in rule else known
                roi={m:sum(a['paid'][m] for a in z)/(2*len(z)) for m in names}
                cap=rule.get('cap',10**9)
                ranks={m:sum(min(a['paid'][m],cap) for a in z)/(2*len(z)) for m in names}
                old=current[k];best=max(names,key=lambda m:ranks[m])
                if roi[old]<rule['threshold'] and best!=old and ranks[best]>=ranks[old]+rule['gap']:
                    current[k]=best;switches.append(dict(day=day,at=now,venue=k,old=old,new=best,known=len(known),old_roi=round(roi[old],2),new_roi=round(roi[best],2)))
            chosen=current[k];out.append(dict(day=day,venue=r['venue'],race=r['race'],decision=now,known_n=len(known),model=chosen,paid=r['paid'][chosen],hits=r['hits'][chosen],base_paid=r['paid'][names[0]]))
    return out,switches
def metrics(rows):
    n=len(rows);paid=sum(r['paid'] for r in rows);base=sum(r['base_paid'] for r in rows)
    return dict(n=n,stake=200*n,paid=paid,profit=paid-200*n,roi=round(paid/(2*n),2) if n else None,base_roi=round(base/(2*n),2) if n else None,delta_yen=paid-base,hits3t=sum(r['hits'][0] for r in rows),hits3f=sum(r['hits'][1] for r in rows),model_counts=dict(Counter(r['model'] for r in rows)))
report={};details={}
for cohort,rows in cohorts.items():
    res={};details[cohort]={}
    for rule in rules:
        rr,sw=run(rows,rule);name=rule['name'];details[cohort][name]={'rows':rr,'switches':sw}
        res[name]=dict(**metrics(rr),switches=len(sw),development=metrics([r for r in rr if r['day']<='2026-12-03']),evaluation=metrics([r for r in rr if r['day']>='2026-12-04']),daily={d:metrics([r for r in rr if r['day']==d]) for d in sorted(set(r['day'] for r in rr))})
    chosen=max(res,key=lambda n:res[n]['development']['roi'] if res[n]['development']['roi'] is not None else -1)
    report[cohort]=dict(selected_on_dec1_3=chosen,rules=res,selected_switches=details[cohort][chosen]['switches'])
out=dict(report=report,exclusions=dict(exclusions),limitations=['Dec1-3 exploratory rule selection, Dec4-6 evaluation; tiny already explored sample, no prospective evidence','actual recorded result fetch time, never assume immediately after cutoff','retrospective cohort uses public exhibition values at cutoff minus ten minutes, availability not proven; strict cohort requires saved exhibition and matching saved entry','public historical rider data reconstructed after dates; no race outcomes used as features','no production changes; virtual stakes only'])
Path('intraday-dynamic-audit.json').write_text(json.dumps({**out,'details':details,'shadow_predictions':cohorts},ensure_ascii=False,indent=2))
print(json.dumps({**out,'report':{c:dict(selected_on_dec1_3=a['selected_on_dec1_3'],rules={k:{x:y for x,y in z.items() if x!='daily' or k in ('fixed_A',a['selected_on_dec1_3'])} for k,z in a['rules'].items()},selected_switches=a['selected_switches']) for c,a in report.items()}},ensure_ascii=False))
