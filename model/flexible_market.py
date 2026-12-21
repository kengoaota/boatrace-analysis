"""Flexible pre-cutoff market reference; separate from strict exact-8 and odds-free policies."""
from datetime import datetime,timedelta
import math
from .runtime import JST,KEYS,ORDERS,read,write_json
from .preview_policy import select_preview
from .comparison import build as comparison_build
from .trifecta import candidate,settle,MODES

POLICY='five-way-flexible-market-reference-v1'
MAX_AGE=timedelta(minutes=20)
MAX_SKEW=timedelta(seconds=120)

def market_pair(record,cutoff,now):
    """Accept complete, timestamped pairs, irrespective of nominal capture slot."""
    try:
        if cutoff.tzinfo is None or now.tzinfo is None or now>=cutoff:return False
        if datetime.fromisoformat(record['deadline'])!=cutoff:return False
        if record.get('slot') not in (8,9,10,15,20):return False
        fetch=[];publish=[]
        for kind,expected in [('odds3f',set(KEYS)),('odds3t',{'-'.join(map(str,x)) for x in ORDERS})]:
            p=record['pages'][kind]
            a=datetime.fromisoformat(p['fetched_at']);t=datetime.fromisoformat(p['publisher_at'])
            if a.tzinfo is None or t.tzinfo is None or not cutoff-MAX_AGE<=t<=a<=now<cutoff:return False
            if a-t>MAX_AGE or now-t>MAX_AGE:return False
            odds=p['odds']
            if p.get('status')!='saved' or set(odds)!=expected or not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in odds.values()):return False
            if kind=='odds3f':
                sec=p.get('seconds_to_deadline')
                if type(sec) not in (int,float) or not math.isfinite(sec) or abs(sec-(cutoff-a).total_seconds())>2:return False
            fetch.append(a);publish.append(t)
        return abs(fetch[0]-fetch[1])<=MAX_SKEW and abs(publish[0]-publish[1])<=MAX_SKEW
    except (KeyError,TypeError,ValueError,OverflowError):return False

def select_market(records,cutoff,now):
    eligible=[r for r in records if market_pair(r,cutoff,now)]
    if not eligible:return None
    return max(eligible,key=lambda r:min(datetime.fromisoformat(r['pages'][k]['publisher_at']) for k in ('odds3f','odds3t')))

def save(root,key,entry,records,base,cutoff,history,through,now,clock=lambda:datetime.now(JST)):
    path=root/'flexible_market_trifecta'/key/f'{cutoff:%H%M}.json'
    old=read(path,{})
    if old:return old
    if not through or through>=cutoff.strftime('%Y%m%d') or now>=cutoff or entry.get('status')!='saved':return None
    eat=datetime.fromisoformat(entry['fetched_at'])
    if eat.tzinfo is None or not eat<=now<cutoff or eat.astimezone(JST).date()!=cutoff.date():return None
    record=select_market(records,cutoff,now)
    preview=select_preview(records,cutoff,now)
    if not record or not preview:return None
    primary=comparison_build(root,key,entry,record,base,cutoff,history,now,preview_records=records,flexible_market=True)
    if not primary or not primary.get('flexible_market'):return None
    methods={}
    page=record['pages']['odds3t']
    for mode in MODES[:3]:
        methods[mode]=candidate(mode,primary['methods'].get(mode),page['odds'],now.isoformat(),record['slot'])
    # The independent quant source still needs its own verified input adapter.
    # Do not falsely label a substituted probability as the historical quant model.
    for mode in MODES[3:]:
        methods[mode]=dict(combination=None,reason='verified flexible quant source unavailable')
    if not all(methods[m].get('combination') for m in ('current','previous')):return None
    at=clock()
    if not now<=at<cutoff:return None
    p=dict(key=key,policy=POLICY,cutoff=cutoff.isoformat(),calculated_at=at.isoformat(),
           entry_at=eat.isoformat(),exhibition_at=preview['fetched_at'],source_slot=record['slot'],
           odds_at={k:record['pages'][k]['fetched_at'] for k in ('odds3f','odds3t')},
           publisher_at={k:record['pages'][k]['publisher_at'] for k in ('odds3f','odds3t')},
           history_through=through,history_status='prior_day' if through==(cutoff-timedelta(days=1)).strftime('%Y%m%d') else 'stale_reference',
           exact8=bool(primary.get('exact8')),virtual_only=True,odds_used=True,
           publication_target='cutoff_minus_7m' if record['slot']==9 else None,methods=methods)
    write_json(path,p)
    return p

def rows(root,races):
    for key,r in races.items():
        try:cut=datetime.fromisoformat(f'{root.name}T{r["deadline_jst"]}:00+09:00')
        except (KeyError,TypeError,ValueError):continue
        p=read(root/'flexible_market_trifecta'/key/f'{cut:%H%M}.json',{})
        if p and p.get('policy')==POLICY and p.get('cutoff')==cut.isoformat():yield p

def publish(root,races):
    latest=dict(date=root.name,policy=POLICY,virtual_only=True,races=sorted(rows(root,races),key=lambda x:(x['cutoff'],x['key'])))
    f=root/'flexible_market_trifecta_latest.json'
    if read(f)!=latest:write_json(f,latest)

def score(root):
    settled=[]
    races=read(root/'schedule.json',{}).get('races',{})
    for p in rows(root,races):
        try:
            cut=datetime.fromisoformat(p['cutoff']);at=datetime.fromisoformat(p['calculated_at'])
            inputs=[datetime.fromisoformat(p[k]) for k in ('entry_at','exhibition_at')]+[datetime.fromisoformat(x) for x in p['odds_at'].values()]
            result=read(root/'results'/f'{p["key"]}.json',{})
            if not max(inputs)<=at<cut<=datetime.fromisoformat(result['fetched_at']):continue
            for mode,m in p['methods'].items():
                if not m.get('combination'):continue
                s=settle(m['combination'],result)
                if s is None:continue
                paid,hit,refund=s
                provisional=p['history_status']!='prior_day' or m.get('history_status')=='stale_reference' or m.get('probability_kind')=='unvalidated_raw_reference' or bool(m.get('weekly_reference_only'))
                settled.append(dict(key=p['key'],mode=mode,combination=m['combination'],stake=100,revenue=paid,hit=hit,refund=refund,provisional=provisional))
        except (KeyError,TypeError,ValueError):continue
    def metrics(a):
        n=len(a);paid=sum(x['revenue'] for x in a)
        return dict(n=n,stake=n*100,revenue=paid,profit=paid-100*n,hits=sum(x['hit'] for x in a),roi=paid/n if n else None)
    total={m:metrics([x for x in settled if x['mode']==m and not x['provisional']]) for m in MODES}
    provisional={m:metrics([x for x in settled if x['mode']==m and x['provisional']]) for m in MODES}
    venue={v:{m:metrics([x for x in settled if x['key'][:2]==v and x['mode']==m and not x['provisional']]) for m in MODES} for v in sorted({x['key'][:2] for x in settled})}
    f=root/'flexible_market_trifecta_backtest_day.json'
    data=dict(date=root.name,policy=POLICY,virtual_only=True,metrics=total,provisional_metrics=provisional,venue=venue,races=settled)
    if read(f)!=data:write_json(f,data)
