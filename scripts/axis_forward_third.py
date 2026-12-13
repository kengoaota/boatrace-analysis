"""Third boat prospective snapshot with training confined to Dec 9-10."""
from axis_third_order import sid,SETS,delta,EVENT,PAIRS
from axis_price_window_v1 import *
import subprocess
def train():
    args=argparse.Namespace(pred=Path('training-pred'),live=Path('training-live'))
    rows,_=delta(args,set())
    assert len(rows)==222 and all(r[0][0] in ('2026-12-09','2026-12-10') for r in rows)
    fit=np.ones(len(rows),bool)
    q=np.stack([r[1] for r in rows])
    t=np.array([r[2] for r in rows])
    j=(q@MASK).argmax(1)
    ax=np.array([PAIRS.index(JOINT[z][0]) for z in j])
    ok=EVENT[t,ax].astype(bool)
    setprob=q@np.eye(20)[sid]
    corr=np.ones((15,20))
    for a in range(15):
        m=fit&ok&(ax==a)
        ids=[z for z,s in enumerate(SETS) if set(PAIRS[a])<=set(s)]
        exp=setprob[m][:,ids]
        exp=exp/exp.sum(1,keepdims=True).clip(1e-12)
        corr[a,ids]=(np.bincount(sid[t[m]],minlength=20)[ids]+25)/(exp.sum(0)+25)
    return corr
def sha(dir):
    return subprocess.check_output(['git','-C',dir,'rev-parse','HEAD'],text=True).strip()
def freeze(a):
    corr=train()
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
            if not 90<(cut-now).total_seconds()<=1800:continue
            p=read(folder/"x20_predictions"/k/cut.strftime("%H%M")/"X20_60d_venue_frozen.json")
            assert cut.date().isoformat()==d and p["key"]==k and p["cutoff"]==x["cutoff"] and stamp(p["calculated_at"])==at<cut and p["status"]=="saved" and p["virtual_only"]
            q=np.asarray(p["probabilities"],float)
            assert q.shape==(120,) and np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6 and T[q.argmax()]==p["trifecta"].replace("-","")
            assert at<=now
            pair,ex=JOINT[(q@MASK).argmax()]
            pool=P12[pair,ex]
            def rank(s):
                return [T[i] for i in pool[np.argsort(-s[pool],kind='stable')[:2]]]
            assert k not in out
            out[k]=dict(cutoff=x['cutoff'],calculated_at=x['calculated_at'],axis=pair,excluded=ex,prob=rank(q),third=rank(q*corr[PAIRS.index(pair),sid]))
        except (KeyError,ValueError,TypeError,FileNotFoundError,AssertionError) as e:
            coverage[type(e).__name__]+=1
    return dict(version='1.5.1',virtual_only=True,date=d,at=now.isoformat(),pred=sha(a.pred),training=222,correction=corr.tolist(),program=os.environ['GITHUB_SHA'],tickets=out,coverage=dict(coverage))
if __name__=='__main__':
    a=argparse.Namespace(pred=Path('saved-live'),live=Path('saved-official'))
    report=freeze(a)
    Path('freeze.json').write_text(json.dumps(report,indent=2)+'\n')
    print(len(report['tickets']))
