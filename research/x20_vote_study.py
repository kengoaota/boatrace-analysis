"""Frozen 9-29 Dec replay only. No forecast storage; no outcome enters proposals."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import json
from x20_pair_budget import prepare,fit,distribution,arrange,LOCK
from x20_trio_history import records,describe,settle,digest,READ,BEFORE,CURRENT
from x20_trio_check import inputs,TICKET,PAYOUT
from x20_trio_gate import choose
from x20_spread_guard import exchange,score
from x20_stability_watch import compare,robust

def emit(k,v): print('REP',k,json.dumps(v,separators=(',',':'),allow_nan=False),flush=True)

from x20_quote_rules import quotes
from x20_vote_rules import exact,third
from datetime import datetime
def replay():
    data=inputs();prep=prepare(data)
    archive=READ(Path('research/results/x20_stability_20261230.json'))
    meta=READ(Path('podium-fixed/meta.json'))
    assert meta['prediction']==TICKET and meta['settlement']==PAYOUT
    original={(e['day'],e['k']):e for e in records()}
    refunds=READ(Path('research/x20_refund_lanes_20261227.json'))
    allrows=[];mixed=[];pins={};history=[]
    # Fit a cut depth using settled previous days only, with a retained 80% floor.
    for d,group in groupby(prep,key=lambda e:e['day']):
        if d not in LOCK:continue
        g=list(group);w,n=fit(prep,data,d,g[0]['X'].shape)
        checks=[];pred=[];traces=[]
        midnight=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
        settled=[row for at,row in history if at and at<midnight]
        depth='small'
        if len(settled)>=100:
            # Shallow to deep, choose the least costly depth retaining 80% empirically.
            for name in ('sparse','sparse2','sparse3'):
                if sum(e[name][4]>0 for e in settled)*5>=4*len(settled):depth=name
        emit('depth_'+d,[len(settled),depth])
        for p in g:
            prob=distribution(p['X'],w)
            f=arrange(prob,p['market'],p['x'])
            checks.append([p['key'],p['minute'],f]);b=f['mass80']
            e=original.get(p['key']);q=None
            if e:
                if e['alert']:
                    arm=choose(e['t'],e['price'])[0]
                    q=exchange(*e['t'][arm])
                else:q=(*e['t']['protect'],[])
                pred.append([e['k'],e['minute'],e['alert'],q])
            obs=data[p['key']]['windows'][str(p['minute'])]
            assert not e or e['minute']==p['minute']
            pp=exact(b,p['book'],prob,p['market'])
            pp['lagged']=pp[depth]
            mm=third(obs,q) if q else {}
            t,o,pr=quotes(obs)
            traces.append([p['key'],p['minute'],pp,mm,bool(t and o)])
        assert digest(checks)==LOCK[d]
        assert digest(sorted(pred))==archive['daily'][d]['hash']['spread']
        cash=[]
        for p,(_,_,pp,mm,both) in zip(g,traces):
            key=p['key'];e=original.get(key);r=data[key]
            refund=refunds.get('/'.join(key),'') if d<BEFORE else r.get('refund','')
            r=dict(r,refund=refund)
            assert r['pay2'] and r.get('w') and not set(refund).intersection(r['w'])
            common=dict(day=d,v=r['v'],book=p['book'],minute=p['minute'],both=both,refunded=bool(refund))
            row=dict(common,current=p['source']==CURRENT,alert=bool(e and e['alert']),
                cash={k:settle(r,t) for k,t in pp.items()},changed={k:v!=pp['small'] for k,v in pp.items()})
            if p['book']=='neither':history.append((r.get('settled'),row['cash']))
            allrows.append(row)
            cash.append([key,row['cash']])
            if not e:continue
            assert (r['w'],r['pay2'],refund)==(e['w'],e['pay2'],e['refund'])
            a,u,c=mm['spread']
            core=score(e,mm['spread'])
            out=dict(common,current=e['src']==CURRENT,alert=e['alert'],strict=e['dual'],
                     cash={k:score(e,t) for k,t in mm.items()},changed={k:v!=mm['spread'] for k,v in mm.items()},
                     miss=not core[4] and any(t[:2]==e['w'][:2] for t in a),high=e['pay']>=3000)
            cash[-1].append(out['cash'])
            mixed.append(out)
        pins[d]=[n,digest(traces),digest(cash)]
    assert len(mixed)==2868 and len(allrows)==2875
    assert describe([r['cash']['spread'] for r in mixed])[:7]==[2868,416,14.5,420300,618250,197950,147.1]
    assert describe([r['cash']['small'] for r in allrows])[:7]==[2875,2335,81.22,2471900,1990510,-481390,80.53]
    emit('pins',pins)
    return allrows,mixed

def report(g,name):
    if not g:return {}
    base=[e['cash'][name] for e in g]
    out={}
    for m in g[0]['cash']:
        s=[e['cash'][m] for e in g]
        assert all(s)
        out[m]=[describe(s),compare(s,base),sum(r[3]>r[2] for r in s),sum(0<r[4] and r[3]<r[2] for r in s),
                sum(e['changed'][m] for e in g),sum(e.get('miss',False) and e['cash'][m][4]>0 for e in g)]
    return out
def main():
    p,z=replay()
    for base,rows in [('small',p),('spread',z)]:
        for label,g in [('all',rows),('current',[e for e in rows if e['current']]),('alert',[e for e in rows if e['alert']]),
          ('latest',[e for e in rows if e['day']>=BEFORE]),('29',[e for e in rows if e['day']=='2026-12-29']),
          ('before',[e for e in rows if e['day']<'2026-12-24']),('strict',[e for e in rows if e.get('strict')]),
          ('other',[e for e in rows if not e['alert']]),('clean',[e for e in rows if not e['refunded'] and e['minute']==8]),
          ('both',[e for e in rows if e['both']]),('missing',[e for e in rows if e['book']=='neither']),('high',[e for e in rows if e.get('high')])]:
            if g:emit(base+'_'+label,report(g,base))
        for fld in ['day','v']:
            for k in sorted({e[fld] for e in rows}):
                emit(base+'_'+fld+'_'+k,report([e for e in rows if e[fld]==k],base))
        for m in rows[0]['cash']:
            if m==base:continue
            batch=[dict(day=e['day'],v=e['v'],new=e['cash'][m],old=e['cash'][base]) for e in rows]
            emit(base+'_ci_'+m,robust(batch,'old',[]))
    emit('complete',True)
if __name__=='__main__':main()
