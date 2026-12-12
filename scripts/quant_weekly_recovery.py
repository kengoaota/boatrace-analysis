"""Weekly quant candidate recovery. Same 36 rules, separate flexible-window research ledger.
Never reconstruct a prospective record from already closed races; never replace a missing weekly choice with fixed.
"""
from datetime import date,datetime,timedelta
from pathlib import Path
import json,math,re,unicodedata
from quant_history_quality import FULL,PARTIAL,classify
POLICY='quant-weekly-verified-history-flex-window-v1'
def read(p):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return {}
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n'
    if p.exists() and p.read_text()==raw:return
    t=p.with_suffix('.tmp');t.write_text(raw);t.replace(p)
def immutable(p,x):
    if p.exists():return read(p)
    save(p,x);return x
def result(raw,cut):
    try:
        if raw.get('status')!='confirmed' or datetime.fromisoformat(raw['fetched_at'])<cut:return None
        normalize=lambda x:unicodedata.normalize('NFKC',str(x))
        tables=raw['tables']
        if any(normalize(t[0][0]).strip()=='返還' and any(''.join(map(str,r)).strip() for r in t[1:]) for t in tables if t and t[0]):return None
        rows=[r for t in tables if t and t[0] and normalize(t[0][0])=='勝式' for r in t[1:] if len(r)>=3 and normalize(r[0])=='3連複']
        if len(rows)!=1:return None
        r=rows[0];lanes=re.findall('[1-6]',normalize(r[1]))
        if len(lanes)!=3 or len(set(lanes))!=3:return None
        yen=int(re.sub(r'[^0-9]','',normalize(r[2])))
        if yen<=0:return None
        return '-'.join(sorted(lanes)),yen
    except (KeyError,TypeError,ValueError,IndexError):return None
def ledger(out,live,day,weekly):
    start=weekly.week_start(day);lo=start-timedelta(days=28)
    expected={weekly.rule_key(*r) for r in weekly.RULES}
    rows=[];missing=[];d=lo
    while d<start:
        eligible=0
        for p in sorted((out/str(d)/'weekly_candidates').glob('*/*.json')):
            try:
                x=read(p);key=x['key'];v,r=map(int,key.split('-'));cut=datetime.fromisoformat(x['cutoff']);at=datetime.fromisoformat(x['calculated_at'])
                if x['policy']!=POLICY or x['history_through']!=str(d-timedelta(days=1)) or cut.date()!=d or not cut-timedelta(minutes=20)<=at<cut:continue
                quality=x.get('history_status')
                if quality not in (FULL,PARTIAL) or classify(x.get('history_missing',[]))!=quality or set(x['candidates'])!=expected:continue
                if any(not cut-timedelta(minutes=20)<=datetime.fromisoformat(t)<=at for t in x['odds_at'].values()):continue
                if len(x['odds_at'])!=2:continue
                sch=read(live/str(d)/'schedule.json').get('races',{}).get(key,{})
                if sch.get('deadline_jst')!=cut.strftime('%H:%M'):continue
                y=result(read(live/str(d)/'results'/(key+'.json')),cut)
                if y is None:continue
                if any(c is not None and (not re.fullmatch('[1-6]-[1-6]-[1-6]',c['combination']) or len(set(c['combination'].split('-')))!=3 or not math.isfinite(c['probability']) or not 0<c['probability']<=1 or not math.isfinite(c['expected_return'])) for c in x['candidates'].values()):continue
                rows.append(dict(date=str(d),venue=v,race=r,candidates=x['candidates'],winner=y[0],payout=y[1],history_status=quality));eligible+=1
            except (KeyError,TypeError,ValueError,IndexError):continue
        if not eligible:missing.append(str(d))
        d+=timedelta(days=1)
    return rows,missing
def plan(out,live,day,weekly,clock):
    start=weekly.week_start(day);p=out/'weekly_plans'/(str(start)+'.json')
    if p.exists():
        x=read(p)
        if x.get('policy')!=POLICY or x.get('week_start')!=str(start):raise ValueError('weekly plan identity')
        return x
    rows,missing=ledger(out,live,day,weekly)
    x=weekly.select(rows,day)
    x.update(policy=POLICY,created_at=clock().isoformat(),missing_observation_days=missing,coverage_limited_observations=sum(r['history_status']==PARTIAL for r in rows),history_scope='prospective flexible records only; no retroactive forecasts')
    return immutable(p,x)
def capture(dest,key,cut,now,rec,x,v,report,weekly,core,plan,through,source_sha,state_sha,clock,history_status=FULL,history_missing=None):
    p=dest/'weekly_candidates'/key/(cut.strftime('%H%M')+'.json')
    if p.exists():return read(p)
    if history_status not in (FULL,PARTIAL) or classify(history_missing or [])!=history_status:raise ValueError('history quality mismatch')
    candidates=weekly.candidates(x,v,rec,report)
    expected={weekly.rule_key(*r) for r in weekly.RULES}
    if set(candidates)!=expected:raise ValueError('36-rule coverage')
    chosen=plan['venues'][str(v)];rule=chosen['rule']
    at=clock()
    if not now<=at<cut:return {}
    output=dict(key=key,model='quant-v3.0-weekly-venue',policy=POLICY,cutoff=cut.isoformat(),calculated_at=at.isoformat(),history_through=through,history_status=history_status,history_missing=history_missing or [],source_sha=source_sha,history_state_sha=state_sha,source_slot=rec['slot'],odds_at={k:rec['pages'][k]['fetched_at'] for k in ('odds3f','odds3t')},week_start=plan['week_start'],candidates=candidates,rule=rule,prior_bets=chosen['prior_bets'],prior_score=chosen['prior_score'],status=chosen['status'],research_only=True,virtual_only=True)
    c=candidates.get(rule) if rule else None
    if rule and c:
        trio=c['combination'];orders=[core.KEY(o) for o in core.O if core.KEY(tuple(sorted(o)))==trio];od=rec['pages']['odds3t']['odds'];rank=min(orders,key=lambda k:od[k])
        output.update(status='saved',trio=trio,trifecta=rank,trio_probability=c['probability'],order_kind='conditional_market_reference')
    elif rule:output['status']='rule_not_met'
    return immutable(p,output)
def display(x):
    return {k:v for k,v in x.items() if k!='candidates'}
