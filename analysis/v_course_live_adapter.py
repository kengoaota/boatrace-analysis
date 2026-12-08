"""V course-migration adapter: research only; requires the exact T3 probabilities.

No fallback to T1 or production. The caller must verify historical data coverage,
race identity, pre-cutoff timestamps, and upstream artifact identity before use.
"""
import json
import hashlib
import sys
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

VERSION = "V-course-migration-v1"
SOURCE = "214a505ee47ab09bfda40e9bc0392ff3c6fbb99a"
PENS = (.01, .05)

def course_field(registrations, history, today):
    """history[registration] rows: (ordinal, frame, finish, actual_course, ST).
    Only earlier dates, within 90 days; unknown actual course is not a frame.
    """
    if len(registrations) != 6 or len(set(registrations)) != 6:
        raise ValueError("six unique racer registrations required")
    t = today.toordinal() if isinstance(today, date) else int(today)
    x = np.zeros((6, 12), dtype=float)
    def avg(rows, fn):
        return sum(fn(r) for r in rows)/(len(rows)+12)
    for l, reg in enumerate(registrations, 1):
        rows = history.get(str(reg), history.get(reg, []))
        if any(int(r[0]) >= t for r in rows):
            raise ValueError("current/future history supplied")
        h = [r for r in rows if t-90 <= int(r[0]) < t]
        if any(r[1] not in range(1,7) or r[2] not in range(1,7) or
               r[3] not in range(1,7) for r in h):
            raise ValueError("invalid actual course or result")
        hl = [r for r in h if r[1] == l]
        shift = [r[1]-r[3] for r in hl]
        allshift = [r[1]-r[3] for r in h]
        hist30 = [r for r in hl if r[0] >= t-30]
        x[l-1] = [
            sum(shift)/(len(shift)+12), sum(v>0 for v in shift)/(len(shift)+12),
            sum(v<0 for v in shift)/(len(shift)+12), sum(v!=0 for v in shift)/(len(shift)+12),
            sum(allshift)/(len(allshift)+12), np.log1p(len(hl))/5, np.log1p(len(h))/5,
            sum(r[1]!=r[3] for r in hist30)/(len(hist30)+8),
            avg([r for r in h if r[3]==l], lambda r:(3.5-r[2])/3),
            avg([r for r in hl if r[3]!=l], lambda r:(3.5-r[2])/3),
            avg([r for r in hl if r[3]==l], lambda r:(3.5-r[2])/3),
            avg([r for r in hl if r[3]!=l and r[4] is not None],lambda r:(.17-r[4])*10)]
    return np.concatenate([x,x-x.mean(axis=0,keepdims=True),x-x[:1]],axis=1)

def adjust(q, field, orders, params, upstream_version, upstream_verified=False):
    """Exact first-stage residual; leave conditional second/third probabilities intact."""
    if not upstream_verified or upstream_version != params["upstream_version"]:
        raise ValueError("unverified T3 upstream")
    if params["version"] != VERSION or params["source_commit"] != SOURCE:
        raise ValueError("unknown V coefficient provenance")
    q=np.asarray(q,dtype=float); o=np.asarray(orders,dtype=int); f=np.asarray(field,dtype=float)
    scale=np.asarray(params["scale"],dtype=float); w=np.asarray(params["weights"],dtype=float)
    if q.shape!=(120,) or o.shape!=(120,3) or f.shape!=(6,36) or scale.shape!=(36,) or w.shape!=(36,):
        raise ValueError("invalid dimensions")
    if not np.isfinite(q).all() or (q<=0).any() or not np.isclose(q.sum(),1) or not np.isfinite(f).all() or not np.isfinite(scale).all() or not np.isfinite(w).all() or (scale<=0).any():
        raise ValueError("invalid probabilities or coefficients")
    if len(set(map(tuple,o)))!=120 or any(len(set(row))!=3 or min(row)<0 or max(row)>5 for row in o):
        raise ValueError("invalid order enumeration")
    q=q/q.sum(); aa=o[:,0]
    prior=np.array([q[aa==l].sum() for l in range(6)])
    x=np.clip((f-f.mean(axis=0,keepdims=True))/scale,-8,8)
    logits=np.log(prior.clip(1e-15))+x@w
    p=np.exp(logits-logsumexp(logits))
    out=q*p[aa]/prior[aa]
    if not np.isfinite(out).all() or not np.isclose(out.sum(),1):
        raise ValueError("invalid adjusted distribution")
    return out

def export(source, db, exhibition, frozen, prior, output):
    """Reproduce the original audit feature construction and export both V1 strengths.
    Run only with the pinned source and authenticated historical artifacts.
    """
    source=Path(source).resolve(); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(source.parent))
    original=source.read_text()
    anchor="models={'T3_frozen':q}"
    assert original.count(anchor)==1
    prefix=original.split(anchor)[0]
    target="    p=soft(np.log(prior.clip(1e-15))+X@res.x)"
    assert prefix.count(target)==1
    prefix=prefix.replace(target, "    exported.append((scale.copy(),res.x.copy()))\n"+target)
    sys.argv=[str(source),db,exhibition,frozen,prior]
    scope={"__name__":"__main__","exported":[]}
    exec(compile(prefix,str(source),"exec"),scope)
    q=scope["q"]; orders=scope["ORD"]; fam=scope["families"]["course_migration"]
    for pen in PENS:
        expected=scope["fit"](fam,pen)
        scale,w=scope["exported"][-1]
        params=dict(version=VERSION,source_commit=SOURCE,upstream_version="T3_frozen",
                    penalty=pen,scale=scale.tolist(),weights=w.tolist(),
                    training_end="2026-08-31",source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    prior_sha256=hashlib.sha256(Path(prior).read_bytes()).hexdigest())
        # Match the original audit across every row, not just the winning order.
        x=np.clip((fam-fam.mean(axis=1,keepdims=True))/scale,-8,8)
        aa=orders[:,0]; p0=scope["prior"]; logits=np.log(p0.clip(1e-15))+x@w
        p=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        reconstructed=q*p[:,aa]/p0[:,aa]
        assert np.allclose(reconstructed,expected,rtol=1e-10,atol=1e-12)
        for i in np.flatnonzero(scope["test"])[::100]:
            if (q[i]>0).all():
                assert np.allclose(adjust(q[i],fam[i],orders,params,"T3_frozen",True),expected[i],rtol=1e-9,atol=1e-12)
        params["historical_evaluation"]=scope["stats"](expected,scope["test"])
        params["historical_selection"]=scope["stats"](expected,scope["dev"])
        params["status"]="exported_historical_only_requires_exact_live_T3_and_verified_history"
        (output/f"course_migration_{pen}.json").write_text(json.dumps(params,indent=2)+"\n")
    print("V course adapter parameters exported; NOT approved for live inference")

def selftest():
    from itertools import permutations
    orders=np.array(list(permutations(range(6),3)))
    q=np.full(120,1/120)
    f=course_field(list(range(1,7)),{},date(2026,12,8))
    assert f.shape==(6,36) and not f.any()
    p=dict(version=VERSION,source_commit=SOURCE,upstream_version="T3_frozen",scale=[1]*36,weights=[0]*36)
    assert np.allclose(adjust(q,f,orders,p,"T3_frozen",True),q)
    try: adjust(q,f,orders,p,"T1",True)
    except ValueError: pass
    else: raise AssertionError("wrong upstream accepted")
    try: course_field(list(range(1,7)),{"1":[[date(2026,12,8).toordinal(),1,1,1,.12]]},date(2026,12,8))
    except ValueError: pass
    else: raise AssertionError("future leakage accepted")
    print("V adapter offline contract checks passed")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]: selftest()
    else: export(*sys.argv[1:])
