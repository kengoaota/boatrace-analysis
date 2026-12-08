"""Retrospective virtual return audit: derive three two-boat pairs from frozen trio predictions."""
import json,sys,sqlite3,re,unicodedata
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
from itertools import combinations,permutations
import numpy as np

dbfile,frozen,live,shadow,out=sys.argv[1:]
live=Path(live);shadow=Path(shadow);out=Path(out)
ORD=np.array(list(permutations(range(1,7),3)));TRIOS=np.array(list(combinations(range(1,7),3)))
GROUP=np.array([next(i for i,t in enumerate(TRIOS) if tuple(t)==tuple(sorted(o))) for o in ORD])
MARKETS=('3連複','2連複','拡連複')
LABELS=('小-中','小-大','中-大','3点合計')
def norm(x):return unicodedata.normalize('NFKC',str(x)).strip()
def combo(x,size):
    a=re.findall('[1-6]',norm(x))
    return tuple(sorted(map(int,a))) if len(a)==len(set(a))==size else None
def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}
def valid_market(m,values):
    return len(values)==(3 if m=='拡連複' else 1) and all(v>0 for v in values.values())
def parse_result(r):
    status=r.get('status');markets={m:{} for m in MARKETS};refund=set();bad=set()
    for table in r.get('tables',[]):
        if not table:continue
        if [norm(x) for x in table[0]]==['返還']:
            refund.update(map(int,re.findall('[1-6]',' '.join(str(c) for row in table[1:] for c in row))))
            continue
        market=''
        for row in table:
            c=list(map(norm,row))
            if not c:continue
            if re.fullmatch(r'[23]連[単複]|拡連複|単勝|複勝',c[0]):market=c.pop(0)
            elif not c[0]:c.pop(0)
            if market not in markets or len(c)<2:continue
            a=combo(c[0],3 if market=='3連複' else 2);yen=re.sub(r'[^0-9]','',c[1])
            if a and yen and int(yen)>0:
                if a in markets[market] and markets[market][a]!=int(yen):bad.add(market)
                markets[market][a]=int(yen)
    return status,markets,refund,bad
def metrics(rows):
    if not rows:return dict(races=0,tickets=0,hits=0,refunds=0,stake=0,paid=0,profit=0,roi=None,hit_pct=None,race_hit_pct=None)
    n=len(rows);tickets=sum(x[0] for x in rows);hits=sum(x[2] for x in rows);paid=sum(x[1] for x in rows)
    return dict(races=n,tickets=tickets,hits=hits,refunds=sum(x[3] for x in rows),stake=tickets*100,paid=paid,profit=paid-100*tickets,roi=paid/tickets,hit_pct=100*hits/tickets,race_hit_pct=100*sum(x[2]>0 for x in rows)/n)
def evaluate(pred,result):
    status,markets,refund,bad=result;out={}
    for m in MARKETS:
        values=markets[m]
        if status!='cancelled' and (status!='confirmed' or m in bad or not valid_market(m,values)):continue
        tickets=[pred] if m=='3連複' else list(combinations(pred,2))
        rows=[]
        for a in tickets:
            ref=int(status=='cancelled' or bool(set(a)&refund));hit=int(not ref and a in values)
            rows.append((1,100 if ref else values.get(a,0),hit,ref))
        if m=='3連複':out[m]={'1点':rows[0]}
        else:out[m]={**dict(zip(LABELS[:3],rows)),LABELS[3]:tuple(map(sum,zip(*rows)))}
    return out
def aggregate(predictions,results):
    totals=defaultdict(lambda:defaultdict(list));venue=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));common=defaultdict(set)
    for key,pred in predictions.items():
        if key not in results:continue
        a=evaluate(pred,results[key])
        for m,rr in a.items():
            common[m].add(key)
            for label,row in rr.items():
                totals[m][label].append(row);venue[str(key[1])][m][label].append(row)
    return dict(prediction_races=len(predictions),market_coverage={m:len(common[m]) for m in MARKETS},metrics={m:{k:metrics(totals[m][k]) for k in (('1点',) if m=='3連複' else LABELS)} for m in MARKETS},venue={v:{m:{k:metrics(x) for k,x in rr.items()} for m,rr in a.items()} for v,a in venue.items()})
# Historical predictions are stored probabilities, not refitted or selected on payouts.
z=np.load(frozen,allow_pickle=False);keys=[(str(d),int(v),int(r)) for d,v,r in z['keys']]
assert len(keys)==len(set(keys))==24078
keyset=set(keys);hist={};bad=defaultdict(set);coverage=Counter()
with sqlite3.connect('file:'+dbfile+'?mode=ro',uri=True) as db:
    market_inventory=dict(db.execute('SELECT market,COUNT(*) FROM payouts GROUP BY market').fetchall())
    for d,v,r,m,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN '2026-07-01' AND '2026-12-06'"):
        k=(d,int(v),int(r));m=norm(m)
        if k not in keyset or m not in MARKETS:continue
        a=combo(c,3 if m=='3連複' else 2)
        if not a or not y or y<=0:continue
        if k not in hist:hist[k]=('confirmed',{m:{} for m in MARKETS},set(),bad[k])
        v=hist[k][1][m]
        if a in v and v[a]!=int(y):bad[k].add(m)
        v[a]=int(y)
for m in MARKETS:coverage[m]=sum(m not in r[3] and valid_market(m,r[1][m]) for r in hist.values())
hpred={}
for name in z.files:
    if name.startswith('f_'):
        q=z[name]
        assert q.shape==(len(keys),20) and np.isfinite(q).all()
        hpred[name[2:]+'_3f_marginal']={k:tuple(t) for k,t in zip(keys,TRIOS[q.argmax(axis=1)])}
# Primary live 14-day model uses sorted modal ordered prediction, not marginal argmax.
hpred['14日型_同出目']={k:tuple(sorted(o)) for k,o in zip(keys,ORD[z['t_A_current14'].argmax(axis=1)])}
periods={'2026-07-01〜2026-12-06':lambda k:True,'2026-10-01〜2026-12-06':lambda k:k[0]>='2026-10-01'}
historical={period:{m:aggregate({k:v for k,v in p.items() if select(k)},hist) for m,p in hpred.items()} for period,select in periods.items()}
# Prospective live records: validate fixed cutoff, actual save time, and result time.
today=live.name;sch=read(live/'schedule.json').get('races',{});actual={};lp=defaultdict(dict)
def key_for(k):
    v,r=map(int,k.split('-'));return today,v,r
def valid(p,cut,raw):
    try:return datetime.fromisoformat(p['cutoff'])==cut and datetime.fromisoformat(p['calculated_at'])<cut<=datetime.fromisoformat(raw['fetched_at'])
    except (KeyError,ValueError,TypeError):return False
for k,r in sch.items():
    try:cut=datetime.fromisoformat(f"{today}T{r['deadline_jst']}:00+09:00")
    except (KeyError,TypeError,ValueError):continue
    rev=cut.strftime('%H%M');raw=read(live/'results'/f'{k}.json');key=key_for(k)
    if raw.get('status') not in ('confirmed','cancelled'):continue
    actual[key]=parse_result(raw)
    p=read(live/'exhibition14_dual'/k/f'{rev}.json')
    if p.get('policy')=='exhibition14-dual-v1' and valid(p,cut,raw):
        a=combo(p.get('trio',''),3)
        if a:lp['14日型'][key]=a
    p=read(live/'comparison_weather_free'/k/f'{rev}.json')
    if p.get('policy')=='three-way-weather-free-v2' and p.get('exact8') and valid(p,cut,raw):
        for m,label in [('current','v0.3固定型'),('previous','旧方式'),('new','新方式_参考')]:
            z0=p.get('methods',{}).get(m,{}) or {};a=combo(z0.get('combination',''),3)
            if a:lp[label][key]=a
    for f in (shadow/'predictions'/k/rev).glob('*.json'):
        p=read(f)
        if p.get('virtual_only') and valid(p,cut,raw):
            a=combo(p.get('trio',''),3)
            if a:lp[p.get('model','unknown')][key]=a
# For comparison, also calculate each on the intersection of models with any settled predictions.
live_summary={m:aggregate(p,actual) for m,p in lp.items()}
report=dict(virtual_only=True,unit_yen=100,pair_definition='Sort the three predicted boat numbers; smaller-middle, smaller-larger, middle-larger; three equal-weight tickets',historical_cohort=24078,historical_market_inventory=market_inventory,historical_market_coverage=dict(coverage),historical=historical,live_date=today,live_result_count=len(actual),live=live_summary,limitations=['Historical sample only Jul-Dec6; Jan-Jun was training period. Historical exhibition availability before cutoff was not independently established.','Historical market without complete payout data is excluded and shown unavailable, never treated as a loss. Historical cohort has no separate refund events; only normal complete winning rows.','Prospective live predictions use stored pre-cutoff records only. Different methods may cover different races.','No wager or production change.'])
out.mkdir(parents=True,exist_ok=True)
(out/'pair_backtest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(dict(historical_market_inventory=market_inventory,historical_market_coverage=dict(coverage),historical={k:{m:{'metrics':v['metrics'],'market_coverage':v['market_coverage']} for m,v in a.items()} for k,a in historical.items()},live={m:{'metrics':v['metrics'],'market_coverage':v['market_coverage']} for m,v in live_summary.items()}),ensure_ascii=False))
