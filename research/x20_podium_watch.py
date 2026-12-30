"""Matched three-ticket controls. Exploration ends Dec 29. Skip Dec 30 (already running)."""
from collections import Counter
from hashlib import sha256
import json
from x20_replay_cash import basket,settle,summary

START='2026-12-31'
ARMS={'paired':('paired',-1),'paired1':('paired',1),'paired0':('paired',0),
      'cover':('cover',-1),'cover1':('cover',1),'fit0':('fit',0),'fitPrice':('fitPrice',-1)}

def plans(base,protected,book,prob):
    # Input order is priority order. Always preserve the two trailing tickets.
    picks={name:base for name in ('paired','cover','fit','fitPrice')}
    if len(protected)==1:
        keep=base[1:]
        opts=[p for p in book if p not in keep]
        free=[p for p in opts if p[0] not in {q[0] for q in keep}]
        for name,g in [('cover',free),('fit',opts),('fitPrice',opts)]:
            if g:
                top=min(g,key=lambda p:(-prob[p]/(book[p] if name=='fitPrice' else 1),book[p],p))
                picks[name]=[top]+keep
    out={}
    for label,(kind,i) in ARMS.items():
        q=picks[kind]
        assert len(set(q))==len(q)==3
        out[label]=(q,[]) if i<0 else (q[:i]+q[i+1:],[''.join(sorted(q[i]))])
    return out

def stats(rows):
    a=[(e,b) for e,b in rows if b]
    eligible=[(e,b) for e,b in rows if not b or e.get('trio') is not None]
    tags=Counter(e['day'] for e,b in rows)
    out=dict(n=len(rows),days=len(tags),alerts=len(a),missingTrio=len(rows)-len(eligible))
    def score(cash):
        result=summary(cash)
        prizes=sorted((r[4] for r in cash),reverse=True)
        return dict(score=result,zero10=round(100*(result[4]-sum(prizes[:10]))/result[3],2) if cash else None)
    for label in ARMS:
        whole=[];alert=[];byV=Counter();byD=Counter();delta=[];gained=lost=0
        for e,b in eligible:
            if not b:
                whole.append(settle(e,e['protect']))
                continue
            ref=basket(e,*b['paired'])
            row=basket(e,*b[label])
            assert row[2]==ref[2]==300
            whole.append(row);alert.append(row)
            diff=row[3]-ref[3];delta.append(diff)
            byV[e['v']]+=diff;byD[e['day']]+=diff
            gained+=int(row[4]>0 and not ref[4])
            lost+=int(ref[4]>0 and not row[4])
        out[label]=dict(alert=score(alert),whole=score(whole),vsPaired=[gained,lost,sum(delta)],
           deltaExBest=[sum(delta)-max([0]+list(x)) for x in (delta,byD.values(),byV.values())])
    return out

def report(days,sources,select,emit):
    all_rows=[]
    for d,g in sorted(days.items()):
        if d<START:continue
        rows=[]
        for e,b in g:
            assert e['day']==d and e['minute'] in (8,5)
            obs=sources[d,e['k']]['windows'][str(e['minute'])]
            assert obs['decision']==e['decision']
            if b['status']=='alert':
                base=select(b,e['protect'],obs)['pairedThird']
                q=plans(base,e['protect'],obs['od3'],e['podiumProb'])
            else:q={}
            rows.append((e,q))
        all_rows.extend(rows)
        raw=sorted([[e['k'],e['minute'],e['protect'],q] for e,q in rows])
        emit('podiumHash_'+d,sha256(json.dumps(raw,separators=(',',':'),sort_keys=True).encode()).hexdigest())
        emit('podium_'+d,stats(rows))
    if all_rows:
        emit('podium_since_20261231',stats(all_rows))
        emit('podium_current_since_20261231',stats([x for x in all_rows if x[0]['source']=='third_place_marginal_fallback']))
        # Separate prospective diagnostic. Original plans, hashes and scores are already complete.
        from x20_trio_gate import report as gate_report
        gate_report(all_rows,sources,emit)
