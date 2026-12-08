"""Inventory existing odds and compare timestamped market probabilities with frozen models.
Read-only statistical research, no wagering or production changes."""
import sys,json,gzip,csv,itertools,math,sqlite3,re,unicodedata
from pathlib import Path
from datetime import datetime,timedelta
from collections import defaultdict,Counter
import numpy as np
from annual_order_audit import ORD,TRIOS
prob,report,index,alternate,public,live,dbpath=sys.argv[1:]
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
assert (public/'od1'/'2026').is_dir() and (public/'od3'/'2026').is_dir(), 'CSV archive path missing'
# Verified scheduled deadline anchors from index and saved live schedule.
anchors={}
observations=defaultdict(dict)
def add_observation(k,m,odds,gap,source):
    # deduplicate exact gaps; prefer live verification in a conflict
    a=observations[k,m];g=round(float(gap),6)
    if g not in a or source=='live_verified':a[g]=(odds,gap,source)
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
        if k in anchors and anchors[k]!=cut:raise ValueError('cutoff_conflict')
        anchors[k]=cut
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
            try:
                value=get_exact(k,m,a);cohorts[m][cohort][k]=value;add_observation(k,m,*value);break
            except (ValueError,TypeError,KeyError,OSError,IndexError) as e:counts[m+':'+cohort+':'+str(e)[:100]]+=1
# Recover all exact indexed time slots, not just 10min and latest.
for (k,m),aa in sorted(data.items()):
    for a in aa:
        if a['quality']!='exact_timestamp' or a['slot'] not in (20,15):continue
        try:add_observation(k,m,*get_exact(k,m,a))
        except (ValueError,TypeError,KeyError,OSError,IndexError) as e:counts[m+':early:'+str(e)[:100]]+=1
# Recover additional timestamped rows from the same verified CSV race/day/cutoff.
# These do not require new requests or new raw data.
for day in sorted({k[0] for k in anchors}):
    for m,(_,folder,prefix,_,_) in markets.items():
        path=public/folder/day[:4]/day[5:7]/(day[8:]+'.csv')
        if not path.is_file():continue
        for row in read_csv(path):
            try:
                k=(day,int(row['レース場']),int(row['レース回'].rstrip('R')))
                if k not in anchors or k not in lookup:continue
                if row['レース日']!=day or row['レースコード']!=day.replace('-','')+f'{k[1]:02}{k[2]:02}':continue
                cut=datetime.fromisoformat(day+'T'+row['締切時刻']+':00+09:00')
                t=datetime.fromisoformat(row['取得日時'])
                if cut!=anchors[k] or t.tzinfo is None or not t<cut:continue
                o={c[len(prefix):].replace('=','-'):float(x) for c,x in row.items() if c.startswith(prefix)}
                if set(o)!=set(combs[m]):continue
                odds=np.array([o[c] for c in combs[m]])
                if not np.isfinite(odds).all() or (odds<=0).any():continue
                add_observation(k,m,odds,(cut-t).total_seconds()/60,'timestamped_csv')
            except (ValueError,KeyError,TypeError):continue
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
                add_observation(k,m,odds,gap,'live_verified')
                for slot,valid in [('10min',9<=gap<=12),('any_predeadline',gap>0)]:
                    if not valid:continue
                    old=cohorts[m][slot].get(k)
                    if old is None or (abs(gap-10) if slot=='10min' else gap)<(abs(old[1]-10) if slot=='10min' else old[1]):
                        cohorts[m][slot][k]=(odds,gap,'live_verified')
            except (ValueError,KeyError,TypeError):continue
# Source completeness guard: previous archive yielded thousands of CSV rows;
# never silently publish a live-only comparison again.
assert sum(1 for x in cohorts['tierce']['10min'].values() if x[2]=='timestamped_csv')>4000, 'historical CSV coverage not restored'
payouts={}
with sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True) as db:
    for m,aliases in [('tierce',('3連単','３連単')),('trio',('3連複','３連複'))]:
        a=defaultdict(set)
        for day,v,r,c,yen in db.execute("SELECT DISTINCT day,venue,race,combination,yen FROM payouts WHERE day>='2026-07-01' AND market IN (?,?) AND yen>0",aliases):
            k=(day,v,r)
            if k not in lookup:continue
            nums=tuple(int(t)-1 for t in re.findall('[1-6]',unicodedata.normalize('NFKC',c)))
            if len(nums)==len(set(nums))==3:a[k].add((nums if m=='tierce' else tuple(sorted(nums)),int(yen)))
        orders=markets[m][3]
        assert all(len(a[k])==1 and next(iter(a[k]))[0]==tuple(orders[truth[m][i]]) for i,k in enumerate(keys))
        payouts[m]=np.array([next(iter(a[k]))[1] for k in keys])
# Evaluate selection rules without changing probability models or tuning on evaluation payouts.
# Keep odds in the selection stage only. Missing odds -> identical probability-only fallback.
def measure(pred,truth,pay,orders,dates,mask):
    n=int(mask.sum())
    if not n:return dict(n=0,roi=None)
    pred=pred[mask];t=truth[mask];p=pay[mask];d=dates[mask]
    hit=pred==t;paid=np.where(hit,p,0);profit=paid-100
    # Order by date only: intraday chronological order unavailable; risk measured at day end.
    days=np.unique(d);daily=np.array([profit[d==day].sum() for day in days]);cum=np.r_[0,np.cumsum(daily)]
    a=dict(n=n,hits=int(hit.sum()),hit_pct=round(100*float(hit.mean()),3),stake=n*100,paid=int(paid.sum()),profit=int(profit.sum()),roi=round(float(paid.mean()),3),first_lane1_pct=round(100*float((orders[pred,0]==0).mean()),3),actual_lane1_pct=round(100*float((orders[t,0]==0).mean()),3),mean_hit_payout=round(float(paid[hit].mean()),2) if hit.any() else None,largest_payout_share=round(float(paid.max()/paid.sum()),4) if paid.sum() else None,day_end_drawdown=int((np.maximum.accumulate(cum)-cum).max()),max_consecutive_losing_days=max((len(list(g)) for k,g in itertools.groupby(daily<0) if k),default=0))
    if len(days)>=10:
        total=np.array([paid[d==day].sum() for day in days]);count=np.array([(d==day).sum() for day in days]);rng=np.random.default_rng(20261208);ix=rng.integers(len(days),size=(1000,len(days)));a['day_bootstrap_roi_95pct']=[round(float(x),3) for x in np.quantile(total[ix].sum(1)/count[ix].sum(1),[.025,.975])]
    return a
dates=np.array([k[0] for k in keys]);venues=np.array([k[1] for k in keys]);n=len(keys)
result=dict(research_only=True,training_period='2026-01-01 through 2026-06-30',evaluation_period='2026-07-01 through 2026-12-06',cohort=n,unit_yen=100,selection_rules={'hit':'max probability','value':'max raw probability times observed odds','balance':'max probability times square root of observed odds'},market={},limitations=['No odds enter the frozen probability models.','No final odds or payout used for selection; actual payout used for settlement only.','Same race cohort for each rule; no filtering on expected return. Missing timestamped quotes use identical probability-only fallback in full-cohort comparison.','Historical exhibition timing not proven for all rows.','Frozen model training Jan-Jun is excluded from out-of-sample evaluation.','Research cohort contains complete ordinary result/exhibition races, not every scheduled race.','Earlier historical data explored; not a prospective validation.','Day-end drawdown and consecutive losing days, not race-level order.'])
for m in markets:
    orders=np.asarray(markets[m][3]);t=truth[m];pay=payouts[m];prefix='t_' if m=='tierce' else 'f_'
    assert len(t)==n and len(pay)==n
    records=cohorts[m]['10min'];kk=sorted(records);ii=np.array([lookup[k] for k in kk],int);od=np.stack([records[k][0] for k in kk]);valid=np.zeros(n,bool);valid[ii]=True
    models={}
    for field in z.files:
        if not field.startswith(prefix):continue
        q=z[field].astype(float);assert q.shape==(n,len(orders)) and np.isfinite(q).all() and np.allclose(q.sum(1),1,atol=1e-5)
        hit=q.argmax(1);value=hit.copy();balance=hit.copy()
        value[ii]=(q[ii]*od).argmax(1);balance[ii]=(q[ii]*np.sqrt(od)).argmax(1)
        pred={'hit':hit,'value':value,'balance':balance}
        masks={'all_with_probability_fallback':np.ones(n,bool),'common_10min':valid,'oct_dec_common_10min':valid&(dates>='2026-10-01')}
        model={label:{rule:measure(c,t,pay,orders,dates,mask) for rule,c in pred.items()} for label,mask in masks.items()}
        model['venue_common_10min']={str(v):{rule:measure(c,t,pay,orders,dates,valid&(venues==v)) for rule,c in pred.items()} for v in range(1,25)}
        model['monthly_common_10min']={month:{rule:measure(c,t,pay,orders,dates,valid&np.char.startswith(dates,month)) for rule,c in pred.items()} for month in sorted({d[:7] for d in dates})}
        models[field[len(prefix):]]=model
    result['market'][m]=dict(n=n,quoted_n=len(ii),fallback_n=n-len(ii),sources=dict(Counter(records[k][2] for k in kk)),models=models)
out=Path('hit-value-balance-report.json');out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps({m:{'quoted_n':a['quoted_n'],'fallback_n':a['fallback_n'],'models':{k:{label:v[label] for label in ('common_10min','all_with_probability_fallback','oct_dec_common_10min')} for k,v in a['models'].items()}} for m,a in result['market'].items()},ensure_ascii=False))
