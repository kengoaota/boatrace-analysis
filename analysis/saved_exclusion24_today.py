"""Score the saved pre-cutoff X20 forecasts, 24 trifectas and four trios, with official payouts."""
import json,sys,itertools,math,hashlib
from pathlib import Path
from datetime import datetime
runtime,live,forecast=map(Path,sys.argv[1:])
sys.path.insert(0,str(runtime.resolve()))
from scripts.x20_settlement import payout,stamp
day='2026-12-09'
root=live/'live'/day;fr=forecast/day
read=lambda p:json.loads(p.read_text())
schedule=read(root/'schedule.json')
latest=read(fr/'x20_latest.json')
models=read(fr/'latest.json')
bykey={r['key']:r for r in latest['races']}
by_method={r['key']:r.get('methods',{}) for r in models['races']}
order=list(itertools.permutations(range(1,7),3))
rows=[]
for key,r in sorted(schedule['races'].items(),key=lambda t:(t[1]['deadline_jst'],t[0])):
    row={'key':key,'cutoff':r['deadline_jst'],'status':r['status']}
    rows.append(row)
    if r['status']!='result_posted':continue
    try:
        idx=bykey.get(key,{})
        if idx.get('status')!='saved':raise ValueError('saved X20 unavailable')
        cut=stamp(idx['cutoff'])
        if cut.strftime('%H:%M')!=r['deadline_jst']:raise ValueError('cutoff mismatch')
        pp=fr/'x20_predictions'/key/cut.strftime('%H%M')/'X20_60d_venue_frozen.json'
        p=read(pp);raw=read(root/'results'/f'{key}.json')
        if not (p['status']=='saved' and p['key']==key and stamp(p['cutoff'])==cut and stamp(p['calculated_at'])<cut<=stamp(raw['fetched_at'])):raise ValueError('identity or timestamp mismatch')
        if raw['status']!='confirmed':raise ValueError('result not confirmed')
        q=p['probabilities']
        if len(q)!=120 or not all(math.isfinite(v) and v>=0 for v in q) or abs(sum(q)-1)>1e-6:raise ValueError('invalid probability')
        if '-'.join(map(str,order[max(range(120),key=lambda i:q[i])]))!=p['trifecta']:raise ValueError('order mismatch')
        ex=sorted(range(1,7),key=lambda n:-sum(v for a,v in zip(order,q) if n not in a))[:2]
        remain=sorted(set(range(1,7))-set(ex))
        sets=list(itertools.combinations(remain,3))
        a,y,z=payout(raw)
        h=not any(n in a for n in ex)
        assert h==(tuple(sorted(a)) in sets)
        ms=[]
        for name,m in by_method.get(key,{}).items():
            if m.get('status')=='saved' and stamp(m['calculated_at'])<cut:
                s=m.get('trifecta','').replace('-','')
                if len(s)==3 and len(set(s))==3 and set(s)<=set('123456'):ms.append(s)
        ms.append(p['trifecta'].replace('-',''))
        row.update(status='settled',actual=''.join(map(str,a)),prediction=list(dict.fromkeys(ms)),excluded=ex,
            probabilities=[sum(v for a,v in zip(order,q) if n not in a) for n in ex],combinations=[''.join(map(str,s)) for s in sets],
            first_hit=ex[0] not in a,second_hit=ex[1] not in a,hit=h,trifecta_payout=y,trio_payout=z,paid3t=y if h else 0,paid3f=z if h else 0,
            calculated_at=p['calculated_at'],prediction_sha=hashlib.sha256(pp.read_bytes()).hexdigest())
    except (ValueError,KeyError,TypeError,OSError) as e:row.update(status='unavailable',reason=str(e))
def metrics(rows):
    a=[r for r in rows if r['status']=='settled'];n=len(a)
    out=dict(n=n,hits=sum(r['hit'] for r in a),first=sum(r['first_hit'] for r in a),second=sum(r['second_hit'] for r in a))
    for market,stake in [('3t',2400),('3f',400)]:
        paid=sum(r['paid'+market] for r in a);cost=stake*n
        out[market]=dict(stake=cost,paid=paid,profit=paid-cost,roi=100*paid/cost if cost else None)
    return out
out=dict(date=day,scheduled=len(rows),posted=sum(r['status']=='result_posted' for r in schedule['races'].values()),metrics=metrics(rows),venue={v:metrics([r for r in rows if r['key'].startswith(v+'-')]) for v in sorted(set(r['key'][:2] for r in rows))},rows=rows,research_only=True,virtual_only=True)
Path('saved-exclusion24-report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='rows'},ensure_ascii=False))
assert out['metrics']['n']>0
