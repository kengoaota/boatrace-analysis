"""Match the exact position-shadow-v1 policy to cached replays and actual snapshots."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import x20_shadow_choices as selector
from x20_position_market import START
from x20_paired_risk import summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def align(day, base, shadow, groups):
    coverage = {}
    for band in ('50_100', '100_plus'):
        def official(report):
            return {r['key']: r for r in report['methods'][band]['races'] if r['official']}
        left, right = official(base), official(shadow)
        paired = 0
        for k in sorted(left.keys() & right.keys()):
            a,b = left[k],right[k]
            if any(a[t]!=b[t] for t in ('cutoff','calculated_at','result_sha256','actual','stake')):
                continue
            def vector(r):
                return [r['stake'],r['paid']-r['refund'],r['refund'],set(r['tickets'])!=set(a['tickets'])]
            groups['forward/'+band].append((day,k,a['cutoff'],vector(a),vector(b)))
            paired += 1
        coverage[band]=dict(base=len(left),shadow=len(right),paired=paired)
    return coverage


def replay(folder, write, version):
    source=folder/'x20_position_market_cache_v1.json'
    target=folder/'x20_shadow_replay_cache_v1.json'
    cache=json.loads(target.read_text()) if target.exists() else {}
    if cache.get('version')!=version:
        cache={}
    signature=digest(source)
    if cache.get('input')==signature:
        return cache['records']
    market=json.loads((folder/'independent120_market_cache_v1.json').read_text())['races']
    rows={r['key']:r for r in json.loads((folder/'independent120_rank_source_v1.json').read_text())['races']}
    records={}
    for k,rec in json.loads(source.read_text())['records'].items():
        if 'scores' not in rec:continue
        prior=cache.get('records',{}).get(k,{})
        if prior.get('sha')==rec['sha']:
            records[k]=prior
            continue
        row=rows[k]
        m=market[k]
        if m['prediction_sha256']!=row['prediction_sha256']:continue
        bands=selector.position_shadow({'probabilities':row['q']},m['market']['quotes'])['bands']
        comparisons={}
        for band,pick in bands.items():
            tickets=[t['combination'] for t in pick['tickets']]
            win=row['payout'] if row['actual'] in tickets else 0
            refunded=set(map(str,row['refunded']))
            refund=100*sum(bool(refunded.intersection(t)) for t in tickets)
            scores=rec['scores'][band]
            if band=='100_plus' and [200,win,refund]!=scores['position'][:3]:
                raise ValueError('position replay mismatch '+k)
            from x20_position_market import T
            lo,hi=(50,100) if band=='50_100' else (100,float('inf'))
            pool=[i for i,v in enumerate(m['market']['quotes']) if lo<=v<hi]
            base={T[i] for i in sorted(pool,key=lambda i:-row['q'][i])[:2]}
            comparisons[band]=[scores['base'],[200,win,refund,base!=set(tickets)]]
            if band=='50_100':
                comparisons['50_100_form_spread']=[scores['base'],scores['different_first']]
                comparisons['50_100_form_only']=[scores['base'],scores['form']]
                comparisons['50_100_position_only']=[scores['base'],scores['position']]
        records[k]=dict(sha=rec['sha'],cutoff=rec['cutoff'],comparisons=comparisons)
    write(target,dict(version=version,input=signature,records=records))
    return records


def run(root,write):
    groups=defaultdict(list)
    coverage={}
    version=digest(Path(__file__))+digest(Path(selector.__file__))
    for path in sorted(root.glob('20??-??-??/x20_position_market_cache_v1.json')):
        day=path.parent.name
        phase='exploration' if day<START else 'holdout_replay'
        for k,rec in replay(path.parent,write,version).items():
            for name,(a,b) in rec['comparisons'].items():
                groups[phase+'/'+name].append((day,k,rec['cutoff'],a,b))
    for path in sorted(root.glob('20??-??-??/x20_forward_daily_v1.json')):
        day=path.parent.name
        if day<START:continue
        other=path.parent/'x20_position_forward_v1.json'
        base=json.loads(path.read_text())
        shadow=json.loads(other.read_text()) if other.exists() else None
        if not shadow or shadow.get('policy')!='position-shadow-v1':
            coverage[day]={'missing_shadow':True}
            continue
        if base['date']==shadow['date']==day and base['retrospective'] is shadow['retrospective'] is False:
            coverage[day]=align(day,base,shadow,groups)
    target=root/'x20_shadow_audit_v1.json'
    result=dict(policy='position-shadow-v1',research_only=True,production_eligible=False,
                version=version,start=START,forward_coverage=coverage,
                groups={k:summarize(v) for k,v in groups.items()})
    if not target.exists() or json.loads(target.read_text())!=result:
        write(target,result)
    return result


def selftest():
    row=dict(key='01-01',cutoff='12:00',calculated_at='11:50',official=True,
             result_sha256='a',actual='123',stake=200,paid=500,refund=0,tickets=['123','124'])
    def report(r):
        return dict(methods={b:dict(races=[r]) for b in ('50_100','100_plus')})
    groups=defaultdict(list)
    assert align(START,report(row),report(dict(row,result_sha256='b')),groups)['50_100']['paired']==0
    assert align(START,report(row),report(dict(row,official=False)),groups)['50_100']['paired']==0
    assert align(START,report(row),report(row),groups)['50_100']['paired']==1
    assert groups['forward/50_100'][0][4]==[200,500,0,False]
