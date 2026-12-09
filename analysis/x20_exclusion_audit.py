"""Research-only X20 position exclusion audit. Same frozen cohort, no wagering."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
p=Path(__file__).with_name('conditional_order_calibration_audit.py')
src=p.read_text();anchor="models={'X18_reference':q}"
assert src.count(anchor)==1
g={'__name__':'__main__','__file__':str(p)}
exec(compile(src.split(anchor)[0],str(p),'exec'),g)
q=g['q'];test=g['test'];cal=g['cal'];dates=g['dates'];days=g['days'];venues=g['venues'];o=g['o'];truth=g['truth'];marg=g['marg'];mapping=g['mapping'];ids=g['ids'];N=len(days)
assert test.sum()==9795
actual=o[truth]
models={'X16_reference':q}
# Replay the same two predeclared 60-day variants from X20, strict prior-day inputs.
for local in (False,True):
    out=q.copy()
    for d in np.unique(dates[test]):
        hist=(dates<d)&(dates>=d-np.timedelta64(60,'D'))&(days>='2026-09-01')
        assert not np.any(hist&(dates>=d))
        g['apply'](out,test&(dates==d),g['fit'](hist,local))
    models['X20_60d_'+('venue' if local else 'global')]=out
def stats(hit,mask):
    n=int(mask.sum())
    return dict(n=n,success=int(hit[mask].sum()),success_pct=float(100*hit[mask].mean()) if n else None)
def describe(hit):
    return {'all':stats(hit,test),'monthly':{m:stats(hit,test&np.char.startswith(days,m)) for m in sorted(set(x[:7] for x in days[test]))},'venue':{str(v+1):stats(hit,test&(venues==v)) for v in sorted(set(venues[test]))}}
refpos=np.stack([q@(o[:,j,None]==np.arange(6)) for j in range(3)],axis=1)
refpick=refpos.argmin(2)
refhit=refpick!=actual
report={'research_only':True,'production_eligible':False,'test_n':int(test.sum()),'date_range':[str(min(days[test])),str(max(days[test]))],
'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'models':{},
'limitations':['Historical cohort reused; not a prospective evaluation','Base unordered probabilities remain unchanged by construction','Only the two previously reported 60-day variants; no selection from test results','No odds or profitability conclusions']}
saved={}
# Unordered exclusion choices are identical by construction. Use the shared
# reference absent-set distribution directly, avoiding floating-point tie drift.
from itertools import combinations
absent=~(actual[:,:,None]==np.arange(6)).any(1)
absent_sets=np.asarray(g['sets'])
report['unordered_exclusion']={}
for k in (1,2,3):
    sets=np.array(list(combinations(range(6),k)))
    event=(absent_sets[:,None,:,None]==sets[None,:,None,:]).any(2).all(2)
    prob=marg@event
    pick=prob.argmax(1)
    hit=absent[ids[:,None],sets[pick]].all(1)
    report['unordered_exclusion'][str(k)]=describe(hit)
for name,p in models.items():
    assert np.allclose(p@mapping,marg,atol=1e-7)
    pos=np.stack([p@(o[:,j,None]==np.arange(6)) for j in range(3)],axis=1)
    pick=pos.argmin(2);hit=pick!=actual
    r={'unordered_max_abs_difference':float(np.max(np.abs(p@mapping-marg))),'positions':{}}
    for j in range(3):
        h=hit[:,j];h0=refhit[:,j];diff=pick[:,j]!=refpick[:,j]
        confidence=1-pos[ids,j,pick[:,j]]
        r['positions'][str(j+1)]={**describe(h),
          'changed_choice_n':int((test&diff).sum()),
          'corrected_vs_X16':int((test&h&~h0).sum()),
          'regressed_vs_X16':int((test&~h&h0).sum()),
          'mean_exclusion_probability_pct':float(100*confidence[test].mean()),
          'brier':float(np.mean((confidence[test]-h[test])**2)),
          'confidence_bins':[{'lo':a,'hi':min(b,1),**stats(h,test&(confidence>=a)&(confidence<b))} for a,b in [(0,.8),(.8,.9),(.9,.95),(.95,.98),(.98,1.000001)]],
          'lane_counts':np.bincount(pick[test,j],minlength=6).tolist()}
    keep=(o[None,:,:]!=pick[:,None,:]).all(2)
    r['all_three_positions']={**describe(hit.all(1)),'mean_remaining_candidates':float(keep[test].sum(1).mean())}
    assert np.array_equal(keep[ids,truth],hit.all(1))
    report['models'][name]=r
    saved[name]=p[test].astype(np.float32)
Path('x20-exclusion-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
def compact(a):return {k:v for k,v in a.items() if k not in ('monthly','venue')}
summary={**report,'unordered_exclusion':{k:compact(a) for k,a in report['unordered_exclusion'].items()},
 'models':{m:{**r,'positions':{j:compact(a) for j,a in r['positions'].items()},'all_three_positions':compact(r['all_three_positions'])} for m,r in report['models'].items()}}
Path('x20-exclusion-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
np.savez_compressed('x20-exclusion-probabilities.npz',keys=g['z']['keys'][test],truth=truth[test],**saved)
print(json.dumps(summary,ensure_ascii=False))
