"""Research-only V3 fixed-rule inference; no collection or wagering.
Input features must be independently verified against archived venue_opt.py.
This module is not a live scheduler or the weekly venue strategy.
"""
import itertools, math, json
from datetime import datetime
from pathlib import Path
C=list(itertools.combinations(range(1,7),3))
O=list(itertools.permutations(range(1,7),3))
KEY=lambda c:'-'.join(map(str,c))
def normalize(a):
    s=sum(a)
    if not s>0: raise ValueError('invalid normalization')
    return [x/s for x in a]
def soft(a):
    m=max(a)
    return normalize([math.exp(x-m) for x in a])
def base_probs(X,W):
    if len(X)!=6 or any(len(x)!=19 for x in X): raise ValueError('expected 6x19 verified features')
    if any(not math.isfinite(x) for row in X for x in row): raise ValueError('nonfinite feature')
    s=[[math.exp(max(-30,min(30,sum(x*w for x,w in zip(row,b))))) for b in W] for row in X]
    totals=[sum(row[k] for row in s) for k in range(3)]
    p={c:0. for c in C}
    for i,j,k in O:
        a,b,c=i-1,j-1,k-1
        p[tuple(sorted((i,j,k)))]+=s[a][0]/totals[0]*s[b][1]/(totals[1]-s[a][1])*s[c][2]/(totals[2]-s[a][2]-s[b][2])
    return [p[c] for c in C]
def infer(X,venue,record,cutoff,asof,feature_at,report,feature_verified=False):
    if not feature_verified: raise ValueError('feature parity not verified')
    if not 1<=venue<=24: raise ValueError('invalid venue')
    cutoff,asof,feature_at=map(datetime.fromisoformat,(cutoff,asof,feature_at))
    if not all(x.tzinfo for x in (cutoff,asof,feature_at)): raise ValueError('timezone required')
    if cutoff.date().isoformat()<='2026-09-17': raise ValueError('historical baseline period')
    if not feature_at<=asof<cutoff: raise ValueError('invalid feature or prediction timestamp')
    pages=record['pages']; f,t=(pages[k] for k in ('odds3f','odds3t'))
    if record.get('publisher_skew_seconds')!=0: raise ValueError('unsynchronized publisher times')
    if f.get('publisher_at')!=t.get('publisher_at') or not f.get('publisher_at'): raise ValueError('publisher time mismatch')
    pub=datetime.fromisoformat(f['publisher_at'])
    for page,keys in ((f,C),(t,O)):
        ts=datetime.fromisoformat(page['fetched_at'])
        gap=(cutoff-ts).total_seconds()
        if page['status']!='saved' or not pub<=ts<=asof or not 540<=gap<=720: raise ValueError('outside verified 9-12 minute input window')
        if set(page['odds'])!={KEY(c) for c in keys}: raise ValueError('incomplete odds')
        if any(not isinstance(z,(int,float)) or isinstance(z,bool) or not math.isfinite(z) or z<=0 for z in page['odds'].values()): raise ValueError('invalid odds')
    if (cutoff-asof).total_seconds()<540: raise ValueError('calculation too late')
    od=[f['odds'][KEY(c)] for c in C]
    market=normalize([1/x for x in od]); agg={c:0. for c in C}
    for c in O: agg[tuple(sorted(c))]+=1/t['odds'][KEY(c)]
    p3=normalize([agg[c] for c in C])
    w=report['weights']; base=base_probs(X,w['base']); local=base_probs(X,w['local_base'][str(venue)])
    q=soft([sum(b*math.log(max(z,1e-12)) for b,z in zip(w['global_blend'],row)) for row in zip(base,local,market,p3)])
    ratio=[max(.35,min(1.5,sum(a*b for a,b in zip(w['payout'],(1,math.log(o),math.log(max(p,1e-12)/max(m,1e-12))))))) for o,p,m in zip(od,p3,market)]
    ev=[p*o*r for p,o,r in zip(q,od,ratio)]
    eligible=[i for i in range(20) if 1.1<=od[i]<=15 and q[i]>=.06]
    j=max(eligible,key=lambda i:ev[i]) if eligible else max(range(20),key=lambda i:q[i])
    return dict(model='quant-v3.0-fixed-rule',research_only=True,quality='research_reference',combination=KEY(C[j]),probability=q[j],observed_odds=od[j],expected_return=ev[j],virtual_rule_pass=bool(eligible and ev[j]>=.9),calculated_at=asof.isoformat(),odds_fetched_at=[f['fetched_at'],t['fetched_at']],probabilities=q)
