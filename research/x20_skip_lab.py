"""Independent research. Frozen inputs end 2026-12-28. No change to WATCH."""
import json,hashlib
from pathlib import Path
import x20_prefix_lab as lab
from x20_prefix_check import choose
from x20_anchor_rescue import plan
from x20_prefix_lab import emit
import x20_skip_signal as risk

def collect(obs,kind,pred,e):
    choose(obs,kind,pred,e)
    if not e.get('ref'):return
    e['card']=obs.get('entry')
    e['protect']=plan(e['K3'],e['s_unchanged'],e['bucket']=='early',obs['pairs'],obs['t'][0],obs['od3'] or {},pred[2])['protect']

def main():
    lab.candidate=collect
    groups=lab.prepare()
    data={p.stem:json.loads(p.read_bytes()) for p in Path('water').glob('*.json')}
    assert len(data)==20
    emit('waterSHA',hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    z=groups['all']
    for e in z:
        e['risk']=risk.assess(e['card'],data[e['day']].get(e['k'],[]),e['decision']+60*e['minute'],e['minute'])
    for tag,g in groups.items():
        a=risk.report(g)
        if tag=='all':
            assert a['all']['protect'][:7]==[2652,344,12.97,350700,493700,143000,140.78]
        if tag=='current':
            assert a['all']['protect'][:7]==[510,67,13.14,67300,102650,35350,152.53]
        emit('skip_'+tag,a)
        emit('view_'+tag,risk.display(g))
    for f in ('day','v'):
        emit('by_'+f,{s:risk.compact([e for e in z if e[f]==s]) for s in sorted({e[f] for e in z})})
    emit('skipHashes',{d:risk.digest([e for e in z if e['day']==d]) for d in sorted(data)})
    for v in sorted({e['v'] for e in groups['28']}):
        emit('panel_'+v,[risk.panel(e)+[e['pay'],e['w'] in e['protect'],e['w'][:2] in e['pairs']] for e in sorted(groups['28'],key=lambda x:x['k']) if e['v']==v])
    from x20_skip_walk import run
    run(z)
    emit('complete',True)
if __name__=='__main__':main()
