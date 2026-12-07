"""Inventory existing odds and compare timestamped market probabilities with frozen models.
Read-only statistical research, no wagering or production changes."""
import sys,json,gzip,csv,itertools,math
from pathlib import Path
from datetime import datetime,timedelta
from collections import defaultdict,Counter
import numpy as np
from annual_order_audit import ORD,TRIOS
prob,report,index,alternate,public,live=sys.argv[1:]
public=Path(public);live=Path(live);alternate=Path(alternate)
z=np.load(prob,allow_pickle=False);prev=json.loads(Path(report).read_text())
keys=[(d,int(v),int(r)) for d,v,r in z['keys']];lookup={k:i for i,k in enumerate(keys)}
assert len(keys)==len(lookup)==24078
markets={'tierce':('3t','od3','3連単_',ORD,'odds3t'),'trio':('3f','od1','3連複_',np.asarray(TRIOS),'odds3f')}
combs={m:['-'.join(str(int(i)+1) for i in a) for a in k[3]] for m,k in markets.items()}
truth={'tierce':z['truth3t'],'trio':z['truth3f']}
data=defaultdict(list);counts=Counter()
with gzip.open(index,'rt',encoding='utf-8') as f:
    for line in f:
        a=json.loads(line);k=(a['date'],int(a['venue']),int(a['race']))
        if k in lookup and a['market'] in markets:data[k,a['market']].append(a)
# Verify index coverage without fetching external odds or treating unknown times as known.
inventory={}
for m in markets:
    inv={}
    for slot in (20,15,10,0):
        for quality in ('exact_timestamp','minute_proxy'):
            matched={k for (k,mm),a in data.items() if mm==m and any(x['slot']==slot and x['quality']==quality for x in a)}
            inv[f'{slot}_{quality}']=len(matched)
    inventory[m]=inv
untimed={m:set() for m in markets}
for day in sorted({k[0] for k in keys}):
    p=alternate/(day+'.json.gz')
    if not p.is_file():continue
    with gzip.open(p,'rt',encoding='utf-8') as f:a=json.load(f)
    if a.get('date')!=day or a.get('status')!='untimed_reference_only':continue
    for r in a.get('races',[]):
        k=(day,int(r['venue']),int(r['race']))
        if k not in lookup:continue
        for m in markets:
            if any(s in r.get('complete_sources',{}).get(m,[]) and r.get('snapshots',{}).get(s,{}).get('observed_at') is None and r['snapshots'][s].get('precutoff_eligible') is False for s in r.get('snapshots',{})):untimed[m].add(k)
# Read exact indexed observations. Prefer the 10-minute window, otherwise retain
# separate any-predeadline cohort. Do not substitute a closing/untimed quote.
csv_cache={}
def read_csv(path):
    if path not in csv_cache:
        with path.open(encoding='utf-8-sig',newline='') as f:
            csv_cache[path]=list(csv.DictReader(f))
    return csv_cache[path]
def get_exact(k,m,a):
    day,v,r=k;label,folder,prefix,_,page=markets[m]
    source=a['source'];gap=float(a['gap_minutes'])
    if source.startswith(folder+'/') and source.endswith('.csv'):
        path=public/source
        if not path.is_file():raise ValueError('csv_file_missing')
        rows=read_csv(path);row=rows[int(a['record'])-2]
        if row['レース日']!=day or int(row['レース場'])!=v or int(row['レース回'].rstrip('R'))!=r or row['レースコード']!=day.replace('-','')+f'{v:02}{r:02}':raise ValueError('csv_identity')
        cut=datetime.fromisoformat(day+'T'+row['締切時刻']+':00+09:00');t=datetime.fromisoformat(row['取得日時'])
        if t.tzinfo is None or not t<cut or abs((cut-t).total_seconds()/60-gap)>1e-5:raise ValueError('csv_time')
        o={c[len(prefix):].replace('=','-'):float(x) for c,x in row.items() if c.startswith(prefix)}
        src='timestamped_csv'
    else:
        path=live/source
        if not path.is_file():raise ValueError('live_file_missing')
        if path.parent.name!=f'{v:02}-{r:02}' or path.parent.parent.parent.name!=day:raise ValueError('live_identity')
        q=json.loads(path.read_text());cut=datetime.fromisoformat(q['deadline']);r0=q.get('pages',{}).get(page,{})
        t=datetime.fromisoformat(r0['fetched_at']);pub=datetime.fromisoformat(r0['publisher_at'])
        if r0.get('status')!='saved' or cut.date().isoformat()!=day or not pub<=t<cut or abs((cut-t).total_seconds()/60-gap)>1e-5:raise ValueError('live_time')
        o=r0.get('odds',{});src='live_verified'
    if set(o)!=set(combs[m]):raise ValueError('incomplete')
    odds=np.array([float(o[c]) for c in combs[m]])
    if not np.isfinite(odds).all() or (odds<=0).any():raise ValueError('invalid_odds')
    return odds,gap,src
cohorts={m:{'10min':{},'any_predeadline':{}} for m in markets}
for (k,m),aa in sorted(data.items()):
    for slot,cohort in ((10,'10min'),(0,'any_predeadline')):
        candidates=[a for a in aa if a['slot']==slot and a['quality']=='exact_timestamp']
        for a in candidates:
            try:cohorts[m][cohort][k]=get_exact(k,m,a);break
            except (ValueError,TypeError,KeyError,OSError,IndexError) as e:counts[m+':'+cohort+':'+str(e)[:100]]+=1
# Live source after the old index cutoff: scan stored timed JSON only.
# Verify stored publication and acquisition timestamps and race schedule.
for day in sorted({k[0] for k in keys if k[0]>='2026-12-01'}):
    folder=live/day
    sched=folder/'schedule.json'
    if not sched.is_file():continue
    schedule=json.loads(sched.read_text()).get('races',{})
    for path in sorted((folder/'timed').glob('*/*.json')):
        try:
            v,r=map(int,path.parent.name.split('-'));k=(day,v,r)
            if k not in lookup:continue
            q=json.loads(path.read_text());cut=datetime.fromisoformat(q['deadline'])
            if cut.date().isoformat()!=day or cut.strftime('%H:%M')!=schedule[path.parent.name]['deadline_jst']:continue
        except (ValueError,KeyError,TypeError):continue
        for m,(_,_,_,_,page) in markets.items():
            try:
                a=q.get('pages',{}).get(page,{})
                if a.get('status')!='saved' or a.get('final') or a.get('is_final'):continue
                t=datetime.fromisoformat(a['fetched_at']);pub=datetime.fromisoformat(a['publisher_at'])
                if not pub<=t<cut:continue
                gap=(cut-t).total_seconds()/60
                o=a['odds']
                if set(o)!=set(combs[m]):continue
                odds=np.array([float(o[c]) for c in combs[m]])
                if not np.isfinite(odds).all() or (odds<=0).any():continue
                for slot,valid in [('10min',9<=gap<=12),('any_predeadline',gap>0)]:
                    if not valid:continue
                    old=cohorts[m][slot].get(k)
                    if old is None or (abs(gap-10) if slot=='10min' else gap)<(abs(old[1]-10) if slot=='10min' else old[1]):
                        cohorts[m][slot][k]=(odds,gap,'live_verified')
            except (ValueError,KeyError,TypeError):continue
def score(q,t):
    idx=np.arange(len(t));a=q[idx,t];c=q.argmax(axis=1)
    return dict(n=len(t),logloss=round(float(-np.log(a.clip(1e-15)).mean()),6),brier=round(float((np.sum(q*q,axis=1)-2*a+1).mean()),6),top_hit_pct=round(100*float((c==t).mean()),3),mean_top_prob_pct=round(100*float(q[idx,c].mean()),3))
out={}
for m,co in cohorts.items():
    out[m]={}
    for label,records in co.items():
        kk=sorted(records);ii=np.array([lookup[k] for k in kk],int)
        if not len(ii):out[m][label]={'n':0};continue
        odds=np.stack([records[k][0] for k in kk]);gap=np.array([records[k][1] for k in kk]);implied=1/odds
        market=implied/implied.sum(axis=1,keepdims=True);t=truth[m][ii]
        prefix='t_' if m=='tierce' else 'f_';code=markets[m][0]
        models={};periods={}
        # Use published calibration parameters from prior audit; never select
        # models by outcome on this subset. No current payout or bet selection.
        for p in z.files:
            if not p.startswith(prefix):continue
            name=p[len(prefix):];q=z[p][ii].astype(float)
            temp=prev['calibration'][code][name]['temperature']
            log=np.log(q.clip(1e-15))/temp;log-=log.max(axis=1,keepdims=True);q=np.exp(log);q/=q.sum(axis=1,keepdims=True)
            a=score(q,t)
            a['top_agreement_pct']=round(100*float((q.argmax(axis=1)==market.argmax(axis=1)).mean()),3)
            a['mean_total_variation']=round(float(np.abs(q-market).sum(axis=1).mean()/2),6)
            models[name]=a
        for month in sorted(set(k[0][:7] for k in kk)):
            mask=np.array([k[0].startswith(month) for k in kk])
            periods[month]={'n':int(mask.sum()),'market':score(market[mask],t[mask])}
        out[m][label]=dict(n=len(ii),sources=dict(Counter(records[k][2] for k in kk)),gap_min_median=round(float(np.median(gap)),3),market=score(market,t),models=models,monthly=periods,mean_inverse_odds_sum=round(float(implied.sum(axis=1).mean()),4))
    inventory[m]['untimed_complete']=len(untimed[m])
paired={label:len(set(cohorts['tierce'][label])&set(cohorts['trio'][label])) for label in ('10min','any_predeadline')}
result=dict(n=len(keys),inventory=inventory,matched_exact=out,paired=paired,rejected=dict(counts),limitations=['index covers Jan1-Dec5, supplementary saved timed live files Dec1-6 only','source CSV acquisition times compared to prior audited scheduled cutoff; actual cutoff changes not independently proven','no untimed/final odds counted as predeadline; no new external collection or raw odds redistribution','historical exhibition forecasts reconstructed; may not have been available at odds capture time','normalized inverse odds is an approximation of market-implied probability, not actual probability','descriptive calibration comparison only, previously explored historical cohort, no prospective claim or production change'])
Path('odds-probability-inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False))
