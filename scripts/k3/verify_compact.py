"""Regression check: recompute 28 Dec tickets in memory only, never publish them."""
from publish_k3 import run, w, model, weights, compact_orders, settle, Counter, Path, json
from x20_replay_cash import summary

day='2026-12-28'
saved=json.loads((Path('published')/day/'x20.json').read_text())['races']
scores={k:[] for k in ('xThirdBase','xCompact','xWide','xFive','xLean','xConsensus','xGuard')}
for r in json.loads(json.dumps(run(day))):
    m=saved[r['k']]['methods']
    assert r['w']==saved[r['k']]['win']
    o=r['windows'][str(m['X20']['m'])]
    X,C=w.make_features(o,[Counter(c) for c in model['venue'][r['v']]])
    fit=w.distribution(X,C,weights)
    picks=compact_orders(m['X20']['p'],m['third']['p'],m['K3']['p'],fit[2],o['od3'] or {},o['t'] or ())
    for key,p in picks.items():
        scores[key].append(settle(r,p))
totals={k:summary(rows)[:6] for k,rows in scores.items()}
print('Regression',totals)
assert totals=={"xGuard":[180,25,13.89,28600,40840,12240],"xLean":[180,23,12.78,28500,50020,21520],"xConsensus":[180,64,35.56,93000,101770,8770],"xThirdBase":[180,54,30,127000,76620,-50380],"xCompact":[180,66,36.67,98700,106650,7950],"xWide":[180,68,37.78,115700,111320,-4380],"xFive":[180,52,28.89,90000,59240,-30760]}
