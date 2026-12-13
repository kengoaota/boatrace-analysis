"""Separate virtual comparison, including the original 295-race diagnostic cohort."""
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime,timedelta
import math,json
import high_payout_specialist as model
from x20_position_market import metrics
from x20_context_trial import sha,score,FUTURE
from x20_shadow_choices import position_shadow
T=model.TICKETS
STAMP=datetime.fromisoformat
ORIGINAL={"2026-12-13":"02-01 02-02 02-03 02-04 02-05 02-06 02-07 02-08 02-09 02-10 02-11 02-12 03-01 03-02 03-03 03-05 03-06 03-07 03-08 03-10 03-11 06-03 06-04 06-05 06-06 06-07 06-09 06-10 06-12 08-02 08-03 08-05 08-06 08-07 08-08 08-09 08-10 08-11 08-12 09-01 09-03 09-04 09-05 09-06 09-07 09-08 09-09 11-02 11-05 11-07 11-08 11-09 11-10 11-11 11-12 12-01 12-02 12-03 12-04 12-05 12-06 12-07 12-08 12-09 12-10 12-11 12-12 13-03 13-04 13-05 13-06 13-07 13-08 13-09 13-10 13-11 13-12 15-01 15-02 15-03 15-04 15-05 15-06 15-07 15-08 15-09 15-10 15-11 15-12 16-02 16-03 16-05 16-06 16-07 16-08 16-09 16-10 16-11 16-12 17-02 17-03 17-06 17-07 17-08 17-09 17-10 17-11 17-12 18-05 18-06 18-07 18-08 18-09 18-10 18-12 19-01 19-03 19-04 19-05 19-06 19-07 19-08 19-09 19-10 19-11 19-12 20-01 20-02 20-03 20-04 20-05 20-06 20-07 20-08 20-09 20-10 20-11 20-12 21-05 21-06 21-07 21-08 21-09 21-10 21-12 22-01 22-02 22-03 22-04 22-06 22-07 22-08 22-11 22-12 23-06 23-07 23-08 23-09 23-10 23-12","2026-12-12":"02-01 02-03 02-05 02-06 02-08 02-10 02-11 02-12 05-01 05-02 05-03 05-04 05-05 05-06 05-08 05-09 05-10 05-11 06-01 06-03 06-04 06-05 06-06 06-07 06-08 06-09 06-10 06-12 09-01 09-02 09-03 09-04 09-05 09-06 09-07 09-08 09-09 09-10 09-11 09-12 11-01 11-02 11-04 11-05 11-06 11-07 11-09 11-10 11-11 11-12 12-01 12-02 12-03 12-04 12-05 12-06 12-07 12-08 12-09 12-10 12-11 12-12 13-01 13-02 13-03 13-04 13-06 13-08 13-09 13-10 13-11 13-12 16-01 16-02 16-03 16-04 16-05 16-06 16-07 16-08 16-09 16-10 16-11 16-12 17-01 17-02 17-04 17-05 17-08 17-09 17-10 17-11 17-12 18-04 18-05 18-06 18-07 18-08 18-10 18-11 18-12 19-01 19-02 19-03 19-05 19-06 19-09 19-10 19-11 20-01 20-02 20-03 20-04 20-05 20-06 20-07 20-08 20-09 20-10 20-11 20-12 21-03 21-04 21-05 21-07 21-08 21-11 21-12 23-04 23-05 23-06 23-07 23-08 23-09 23-10"}

def references(q,quotes):
    mass=defaultdict(float)
    total=sum(1/v for v in quotes)
    for t,v in zip(T,quotes):
        for j,l in enumerate(t):mass[j,l]+=(1/v)/total
    weights=[math.sqrt(p*math.prod(mass[j,l] for j,l in enumerate(t))) for p,t in zip(q,T)]
    return [T[i] for i in sorted(range(120),key=lambda i:-weights[i]) if quotes[i]>=100]

def analyze(row,axis,market,earlier,prior):
    quotes=market['quotes']
    standalone=model.rank(row['boats'],quotes,earlier)
    plain=model.rank(row['boats'],quotes) if earlier else standalone
    ranked=references(row['q'],quotes)
    ref=position_shadow({'probabilities':row['q']},quotes)['bands']
    if ranked[:2]!=[v['combination'] for v in ref['100_plus']['tickets']]:raise ValueError('order')
    a=axis['results']
    f,g=a['A_fixed_2']['tickets'],a['E_unrestricted_2']['tickets']
    base=f[:1] if set(f)==set(g) else g if f[0]==g[0] else [f[0],g[0]]
    picks={'x20':base}
    for name,(lo,hi) in model.BANDS.items():
        if len(standalone[name])<2:continue
        picks[name+'_special']=standalone[name][:2]
        picks[name+'_no_move']=plain[name][:2]
        original=[T[i] for i in sorted(range(120),key=lambda i:-row['q'][i]) if lo<=quotes[i]<hi]
        picks[name+'_base']=original[:2]
        if name!='mid':picks[name+'_shadow']=[v['combination'] for v in ref['100_plus' if name=='long' else '50_100']['tickets']]
    for label,order in [('shadow',ranked),('special',standalone['long'])]:
        for n in (2,3,4):
            if len(order)>=n:
                picks[label+str(n)]=list(dict.fromkeys(base+order[:n]))
                picks[label+'_only'+str(n)]=order[:n]
    actual=row['actual']
    scores=score(picks,actual,row['payout'],row['refunded'])
    if scores['shadow2'][:3]!=prior['scores']['plus100'][:3]:raise ValueError('prior mismatch')
    i=T.index(actual)
    b=row['boats'].get(actual[0])
    diag=dict(day=prior['cutoff'][:10],cutoff=prior['cutoff'],scores=scores,features=bool(b),
              moving=earlier is not None,high=row['payout']>=10000,actual=actual,
              earlier=earlier[i] if earlier else None,odds=quotes[i],payout=row['payout'],
              winner_fast=b['ex_rank']<=3 if b else None,winner_A=b['grade'].startswith('A') if b else None)
    if diag['high']:
        diag.update(rank=ranked.index(actual)+1 if actual in ranked else None,
                    specialist_rank=standalone['long'].index(actual)+1 if actual in standalone['long'] else None,
                    order_only=any(set(t)==set(actual) for t in picks['shadow2']))
    return diag

def describe(rows):
    bets=sorted(set.intersection(*(set(r['scores']) for r in rows)))
    out={}
    for m in bets:
        out[m]=dict(metrics([r['scores'][m] for r in rows]),
                    actual_high_hits=sum(bool(r['scores'][m][1]) and r['high'] for r in rows))
    high=[r for r in rows if r['high']]
    missed=[r for r in high if not r['scores']['shadow2'][1]]
    def stats(rs):
        return dict(n=len(rs),no_one=sum('1' not in r['actual'] for r in rs),
                    one_first=sum(r['actual'][0]=='1' for r in rs),
                    features=sum(r['features'] for r in rs),
                    winner_fast=sum(r['winner_fast']==True for r in rs),
                    winner_A=sum(r['winner_A']==True for r in rs),
                    moving=sum(r['moving'] for r in rs),
                    shortened=sum(r['moving'] and r['earlier']>r['odds'] for r in rs),
                    lengthened=sum(r['moving'] and r['earlier']<r['odds'] for r in rs))
    return dict(metrics=out,all=stats(rows),high=stats(high),missed=stats(missed),
                rank_bins=dict(Counter('outside' if not r['rank'] else '3-4' if r['rank']<=4 else
                                       '5-10' if r['rank']<=10 else '11-20' if r['rank']<=20 else '21+' for r in missed)),
                order_only=sum(r['order_only'] for r in missed),
                recovered_by_special=sum(bool(r['scores']['long_special'][1]) for r in missed))

def run(root,live,load_market,write):
    version=sha(Path(__file__).read_bytes()+Path(model.__file__).read_bytes())
    groups=defaultdict(list)
    for path in sorted(root.glob('20??-??-??/x20_expansion_cache_v1.json')):
        folder=path.parent;day=folder.name
        if day<'2026-12-12':continue
        target=folder/'specialist_cache_v1.json'
        old=json.loads(target.read_text()) if target.exists() else {}
        if old.get('version')!=version:old={}
        signature=sha(path.read_bytes())
        if signature!=old.get('signature'):
            data={}
            prior=json.loads(path.read_text())['rows']
            selected={k:v for k,v in prior.items() if v['market']}
            if selected:
                market=json.loads((folder/'independent120_market_cache_v1.json').read_text())['races']
                rows={r['key']:r for r in json.loads((folder/'independent120_rank_source_v1.json').read_text())['races']}
                axes={r['key']:r for r in json.loads((folder/'axis_candidate_replay_v1.json').read_text())['races']}
            for k,v in selected.items():
                cached=old.get('data',{}).get(k,{})
                if cached.get('source')==v['hash']:
                    data[k]=cached
                    continue
                m=market[k]['market']
                cutoff=STAMP(v['cutoff'])
                prev=load_market(live,day,k,cutoff,cutoff-timedelta(minutes=9),
                                 earlier_than=STAMP(m['odds_at'])-timedelta(minutes=2))
                entry=analyze(rows[k],axes[k],m,prev['quotes'] if prev else None,v)
                data[k]=dict(entry,key=k,source=v['hash'],previous_at=prev['odds_at'] if prev else None)
            old=dict(version=version,signature=signature,data=data)
            write(target,old)
        for k,r in old['data'].items():
            groups[day].append(r)
            groups['exploration' if day<FUTURE else 'holdout'].append(r)
            if k in ORIGINAL.get(day,'').split():groups['original295'].append(r)
    result=dict(version=version,research_only=True,retrospective=True,production_eligible=False,
                holdout_start=FUTURE,groups={k:describe(sorted(v,key=lambda r:r['cutoff'])) for k,v in groups.items()})
    target=root/'specialist_trial_v1.json'
    if not target.exists() or json.loads(target.read_text())!=result:write(target,result)
    return result

def selftest():
    quotes=[20,49,50,99]+[100]*116
    a=model.rank({},quotes)
    assert len(a['long'])==116 and set(a['large'])==set(T[2:4]) and set(a['mid'])==set(T[:2])
    assert a==model.rank({},quotes,quotes)
    assert len(set(a['long']))==116
