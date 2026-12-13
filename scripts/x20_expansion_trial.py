"""Paired retrospective audit only. No prediction or production changes."""
from collections import defaultdict,Counter
from pathlib import Path
import json
from x20_context_trial import sha,score,TEST,FUTURE
from x20_position_market import T,metrics
import x20_shadow_choices as shadow

def build(fixed,free,context):
    base=fixed[:1] if set(fixed[:2])==set(free[:2]) else free[:2] if fixed[0]==free[0] else [fixed[0],free[0]]
    order=list(dict.fromkeys(base+free))
    picks={'x20':base}
    for n in (2,4,6,8):
        picks['top'+str(n)]=order[:n]
    picks['conflict4']=order[:4] if context=='conflict1' else base
    return picks

def trial(r,axis,ctx,market):
    a=axis['results']
    picks=build(a['A_fixed_8']['tickets'],a['E_unrestricted_8']['tickets'],ctx['context'])
    available=False
    band=None
    if market and market.get('market') and market['prediction_sha256']==r['prediction_sha256'] and market['cutoff']==ctx['cutoff']:
        from datetime import datetime,timedelta
        t=datetime.fromisoformat
        m=market['market']
        limit=t(ctx['cutoff'])-timedelta(minutes=9)
        if t(m['published_at'])<=t(m['odds_at'])<=limit and t(market['forecast_at'])<=limit and ctx['strict']:
            quotes=m['quotes']
            study=shadow.position_shadow({'probabilities':r['q']},quotes)['bands']
            if '100_plus' in study:
                extra=[v['combination'] for v in study['100_plus']['tickets']]
                picks['plus100']=list(dict.fromkeys(picks['x20']+extra))
                picks['same_count']=picks['top4'][:len(picks['plus100'])]
                available=True
                band=quotes[T.index(r['actual'])]>=100
    scores=score(picks,r['actual'],r['payout'],r['refunded'])
    if scores['x20']!=ctx['scores']['x20']:raise ValueError('base mismatch')
    scores['conflict_vote']=ctx['scores']['ensemble'] if ctx['context']=='conflict1' else scores['x20']
    return dict(scores=scores,cutoff=ctx['cutoff'],strict=ctx['strict'],context=ctx['context'],
                market=available,in_band=band,actual100=r['payout']>=10000)

def cache_day(folder,version,write):
    target=folder/'x20_expansion_cache_v1.json'
    old=json.loads(target.read_text()) if target.exists() else {}
    if old.get('version')!=version:old={}
    context=folder/'x20_context_cache_v1.json'
    mp=folder/'independent120_market_cache_v1.json'
    signature=[sha(f.read_bytes()) for f in (context,mp) if f.exists()]
    if old.get('signature')==signature:return old['rows']
    data=json.loads(context.read_text())['data']
    markets=json.loads(mp.read_text())['races'] if mp.exists() else {}
    axes={r['key']:r for r in json.loads((folder/'axis_candidate_replay_v1.json').read_text())['races']}
    rows={}
    for r in json.loads((folder/'independent120_rank_source_v1.json').read_text())['races']:
        k=r['key']
        if k not in data:continue
        m=markets.get(k)
        fingerprint=sha(json.dumps([data[k]['hash'],data[k]['context'],data[k]['scores']['ensemble'],m],sort_keys=True).encode())
        prior=old.get('rows',{}).get(k,{})
        rows[k]=prior if prior.get('hash')==fingerprint else dict(trial(r,axes[k],data[k],m),hash=fingerprint)
    write(target,dict(version=version,signature=signature,rows=rows))
    return rows

def summary(rows):
    rows=sorted(rows,key=lambda r:r['cutoff'])
    out={}
    for method in sorted(set.intersection(*(set(r['scores']) for r in rows))):
        values=[r['scores'][method] for r in rows]
        out[method]=dict(metrics(values),hit_10000=sum(bool(v[1]) and r['actual100'] for v,r in zip(values,rows)),
                         gained=sum(bool(v[1]) and not r['scores']['x20'][1] for v,r in zip(values,rows)),
                         lost=sum(not v[1] and bool(r['scores']['x20'][1]) for v,r in zip(values,rows)))
    for item in out.values():
        item['delta']={k:item[k]-out['x20'][k] for k in ('stake','paid','profit')}
    return dict(metrics=out,actual_10000=sum(r['actual100'] for r in rows),
                in_band_10000=sum(r['actual100'] and bool(r['in_band']) for r in rows))

def run(root,write):
    version=sha(Path(__file__).read_bytes()+Path(shadow.__file__).read_bytes())
    groups=defaultdict(list)
    for path in sorted(root.glob('20??-??-??/x20_context_cache_v1.json')):
        day=path.parent.name
        phase='development' if day<TEST else 'exploration' if day<FUTURE else 'holdout'
        for r in cache_day(path.parent,version,write).values():
            for group in (day,phase):
                groups[group].append(r)
                if r['market']:groups[group+'/market'].append(r)
                if r['context']=='conflict1':groups[group+'/conflict'].append(r)
                if r['strict']:groups[group+'/strict'].append(r)
    result=dict(virtual_only=True,research_only=True,production_eligible=False,retrospective=True,
                policy='expansion-v1',version=version,holdout=FUTURE,groups={k:summary(v) for k,v in groups.items()})
    target=root/'x20_expansion_trial_v1.json'
    if not target.exists() or json.loads(target.read_text())!=result:write(target,result)
    return result

def selftest():
    for free in [T[:8],T[1:9],T[10:18]]:
        p=build(T[:8],free,'conflict1')
        for n in (2,4,6,8):
            ts=p['top'+str(n)]
            assert len(set(ts))==n and set(p['x20'])<=set(ts)
        assert p['conflict4']==p['top4']
        assert build(T[:8],free,'open')['conflict4']==p['x20']
