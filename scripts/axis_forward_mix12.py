"""Freeze both virtual 2-ticket sets, no results read. Research 1.2.0."""
from axis_price_window_v1 import *
import subprocess
def sha(dir):
    return subprocess.check_output(['git','-C',dir,'rev-parse','HEAD'],text=True).strip()
def freeze(a):
    now=dt.datetime.now(dt.timezone.utc)
    d=now.astimezone(dt.timezone(dt.timedelta(hours=9))).date().isoformat()
    folder=a.pred/d
    coverage=collections.Counter()
    out={}
    latest=read(folder/"x20_latest.json");assert latest["date"]==d
    for x in latest["races"]:
        if x.get("status")!="saved":continue
        coverage[d+":saved"]+=1;k=x["key"]
        try:
            cut=stamp(x["cutoff"]);at=stamp(x["calculated_at"])
            if not 75<(cut-now).total_seconds()<=540:continue
            p=read(folder/"x20_predictions"/k/cut.strftime("%H%M")/"X20_60d_venue_frozen.json")
            assert cut.date().isoformat()==d and p["key"]==k and p["cutoff"]==x["cutoff"] and stamp(p["calculated_at"])==at<cut and p["status"]=="saved" and p["virtual_only"]
            q=np.asarray(p["probabilities"],float)
            assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6 and T[q.argmax()]==p["trifecta"].replace("-","")
            o=quotes(a.live/'live'/d,k,cut,at)
            if not o or o[0]>now:
                coverage['in_window_missing_quote']+=1
                continue
            pair,ex=JOINT[(q@MASK).argmax()]
            pool=P12[pair,ex]
            def rank(s):
                return [T[i] for i in pool[np.argsort(-s[pool],kind='stable')[:2]]]
            assert k not in out
            out[k]=dict(cutoff=x['cutoff'],calculated_at=x['calculated_at'],quote=o[0].isoformat(),axis=pair,excluded=ex,prob=rank(q),mix=rank(q*np.sqrt([o[2][t] for t in T])))
        except (KeyError,ValueError,TypeError,FileNotFoundError,AssertionError) as e:
            coverage[type(e).__name__]+=1
    return dict(version='1.2.0',virtual_only=True,date=d,at=now.isoformat(),pred=sha(a.pred),live=sha(a.live),program=os.environ['GITHUB_SHA'],tickets=out,coverage=dict(coverage))
if __name__=='__main__':
    a=argparse.Namespace(pred=Path('saved-live'),live=Path('saved-official'))
    report=freeze(a)
    Path('freeze.json').write_text(json.dumps(report,indent=2)+'\n')
    print(len(report['tickets']))
