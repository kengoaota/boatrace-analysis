"""Exploratory pair recovery. Pre-decision books only; Dec 29+ excluded."""
from pathlib import Path
from collections import Counter
import gzip,hashlib,json
import x20_forward_loop as f
from x20_replay_cash import summary,settle,check_cash
w=f.w
emit=f.emit
day='2026-12-28'
methods='ref K K3 restore restore30 moderate replace restoreAll reverse12 pairedFlip'.split()

def candidate(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('ref'):return
    core=e['K3']
    have={p[:2] for p in core}
    omitted=[p for p in e['ref'] if p[:2] not in have]
    prior=omitted[:1]
    prices=obs['od3'] or {}
    e['restore']=core+prior
    e['restoreAll']=core+omitted
    e['restore30']=core+[p for p in prior if prices.get(p,0)>=30]
    e['moderate']=core+[p for p in prior if 30<=prices.get(p,0)<100]
    # Replace only a non-extra slot, keeping the number of tickets equal to K3.
    e['replace']=prior+core[1:] if prior and core[0] not in e['extra'] else core
    e['reverse12']=core+[p[1]+p[0]+p[2] for p in core if p[1]+p[0] not in have][:1]
    # Identical cost and identical activation as restore, with reversed first pair when feasible.
    back=[p[1]+p[0]+p[2] for p in prior]
    e['pairedFlip']=core+(prior if back and back[0] in core else back)
    assert len(e['pairedFlip'])==len(e['restore'])
    assert len(e['replace'])==len(core)
    for m in methods:assert len(e[m])==len(set(e[m]))>0

def stats(g,m):
    rows=[settle(e,e[m]) for e in g]
    a=summary(rows)
    high=[e for e in g if e['pay']>=3000]
    inc=[settle(e,list(set(e[m])-set(e['K3']))) for e in g]
    lost=[settle(e,list(set(e['K3'])-set(e[m]))) for e in g]
    return dict(score=a,hi=[len(high),sum(any(p[:2]==e['w'][:2] for p in e[m]) for e in high),sum(e['w'] in e[m] for e in high)],
        added=summary(inc),lost=summary(lost),zero10=round(100*(a[4]-sum(sorted((r[4] for r in rows),reverse=True)[:10]))/a[3],2) if rows else None)

def main():
    assert w.checks() and check_cash()
    rows=w.get_rows()
    report=json.loads(Path('research/results/x20_forward_daily_20261228.json').read_text())
    manifest=json.loads(Path('forward-manifest.json').read_text())
    assert list(manifest)==[day]
    data=Path(manifest[day]['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==report['sha']
    rows+=json.loads(gzip.decompress(data))
    assert len(rows)==len({(r['day'],r['k']) for r in rows})==4370
    assert all(r['day']<=day and (not r['settled'] or r['settled']>r['cut']) for r in rows)
    w.choose_challengers=candidate;w.MINUTES=(8,7,5)
    out=w.replay(sorted(rows,key=lambda r:r['cut']))
    z=f.freeze(out,'ref')
    old=json.loads(Path('research/x20_refund_lanes_20261227.json').read_text())
    today={r['k']:r['refund'] for r in rows if r['day']==day}
    for e in z:
        e['refund']=today[e['k']] if e['day']==day else old.get(e['day']+'/'+e['k'],'')
        assert not set(e['w']).intersection(e['refund'])
    assert f.sums(z,['K3'])['K3']==[2652,326,12.29,306300,412150,105850,134.56,119.32,20,3300]
    groups={'all':z,'past':[e for e in z if e['day']<day],'28':[e for e in z if e['day']==day],
        'current':[e for e in z if e['source']==w.FALLBACK],
        'early':[e for e in z if e['day']<'2026-12-21'],'late':[e for e in z if '2026-12-21'<=e['day']<day]}
    assert f.sums(groups['28'],f.WATCH)==report['watch_'+day]
    for tag,g in groups.items():
        emit('pair_'+tag,{m:stats(g,m) for m in methods})
        if tag in ['all','current']:
            f.WATCH=methods
            f.blocked(g,'pair_'+tag)
            f.WATCH=['K3']+[m for m in methods if m!='K3']
            f.blocked(g,'pairAgainstK3_'+tag)
            emit('special_'+tag,dict(
                both=sum(e['w'] in e['ref'] and e['w'] in e['K3'] for e in g if e['pay']>=3000),
                lost=sum(e['w'] in e['ref'] and e['w'] not in e['K3'] for e in g if e['pay']>=3000),
                gain=sum(e['w'] not in e['ref'] and e['w'] in e['K3'] for e in g if e['pay']>=3000)))
    for key in ['day','v']:
        emit('group_'+key,{k:f.sums([e for e in z if e[key]==k],methods) for k in sorted({e[key] for e in z})})
    emit('complete',True)
if __name__=='__main__':main()
