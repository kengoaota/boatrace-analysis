"""Research 1.4.0. Fixed train Sep-Oct; paired historical evaluation Nov-Dec 5."""
import argparse,json,os,sqlite3
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from axis_rolling_bridge_v1 import archive,P12,P24,MASK,JOINT
from axis_rider_pair_replay import historical_features,PAIRS
from axis_confidence_replay import EVENT,readgz

def main(a):
    rows,scope=archive(a)
    keys=[r[0] for r in rows]
    days=np.array([k[0] for k in keys])
    train=days<'2026-11-01'
    n=len(rows)
    ix=np.arange(n)
    g=np.load(a.independent,allow_pickle=False)
    lookup={(str(d),int(v),int(r)):i for i,(d,v,r) in enumerate(g['keys'])}
    idx=[lookup[k] for k in keys]
    q=np.stack([r[1] for r in rows])
    truth=np.array([r[2] for r in rows])
    yen=np.array([r[3] for r in rows])
    with sqlite3.connect(f'file:{a.db}?mode=ro',uri=True) as db:
        h,coverage=historical_features(db,keys)
        schema={t:[r[1] for r in db.execute('pragma table_info("'+t+'")')] for t, in db.execute("select name from sqlite_master where type='table'") if t.isidentifier() and any(z in t.lower() for z in ('entr','exhib','before','motor'))}
    mass=q@MASK
    columns=np.array([[i for i,z in enumerate(JOINT) if z[0]==p] for p in PAIRS])
    selected=columns[np.arange(15),mass[:,columns].argmax(2)]
    pools=np.stack([P12[z] for z in JOINT])[selected]
    val=q[ix[:,None,None],pools]
    order=(-val).argsort(axis=2,kind='stable')
    ranked=np.take_along_axis(pools,order,axis=2)
    top=ranked[:,:,:2]
    hits=(truth[:,None,None]==top).any(2)
    axes=EVENT[truth].astype(int)
    base=mass[ix[:,None],selected].argmax(1)
    assert axes[ix,base].sum()==7726 and hits[ix,base].sum()==2343
    old=np.array([PAIRS.index(tuple(sorted(r['variants']['full_shrunk']['axis']))) for r in sorted(readgz(a.axes),key=lambda r:(r['day'],int(r['venue']),int(r['race'])))])
    assert axes[ix,old].sum()==7740
    comp=[]
    for m in ('B_skill_course','F_recent_form','E_venue','C_exhibition','D_equipment'):
        p=g['t_'+m][idx].astype(float)
        p/=p.sum(1,keepdims=True)
        comp.append(p@EVENT)
    b,f,v,c,d=comp
    strength=q@EVENT
    best=np.take_along_axis(val,order,axis=2)
    raw=[strength,mass[ix[:,None],selected],best[:,:,0],best[:,:,1],best[:,:,2],b,f,v]
    context=[c,d,(c-b)*(d-b),(c-strength)*(f-strength)]
    core=np.stack(raw,2)
    equipment=np.stack(raw+context,2)
    full=np.concatenate([equipment,h,(h[:,:,20:21]-.2)*(c-b)[:,:,None],h[:,:,12:13]*(d-strength)[:,:,None]],2)
    def fit(x,y):
        xx=np.concatenate([x,x-x.mean(1,keepdims=True)],2).astype(float)
        X=xx[train].reshape(-1,xx.shape[-1])
        scale=StandardScaler().fit(X)
        model=LogisticRegression(C=.003,max_iter=400,tol=1e-6).fit(scale.transform(X),y[train].ravel())
        assert model.n_iter_[0]<400
        return model.predict_proba(scale.transform(xx.reshape(-1,xx.shape[-1])))[:,1].reshape(n,15)
    scores={name:fit(x,axes) for name,x in [('core',core),('plus_C',np.dstack([core,c])),('plus_D',np.dstack([core,d])),('equipment_exhibition',equipment),('rider',np.concatenate([equipment,h[:,:,:20]],2)),('full',full)]}
    exact=fit(full,hits)
    choices={'joint':base,'prior_axis':old,**{k:s.argmax(1) for k,s in scores.items()},'ticket':exact.argmax(1)}
    s=scores['full']
    choices['within_2pp']=np.where(s>=s.max(1,keepdims=True)-.02,exact,-1).argmax(1)
    choices['balanced']=(s+2*exact).argmax(1)
    def stats(j,mask):
        axis=axes[ix,j];win=hits[ix,j];pay=win*yen
        N=int(mask.sum())
        if not N:return None
        return dict(n=N,axis_hits=int(axis[mask].sum()),axis_pct=round(100*axis[mask].mean(),3),hits=int(win[mask].sum()),hit_pct=round(100*win[mask].mean(),3),roi=round(pay[mask].mean()/2,3),profit=int(pay[mask].sum())-N*200,without_max=round((pay[mask].sum()-pay[mask].max())/N/2,3),changed=int(((j!=base)&mask).sum()))
    def paired(j,ref):
        diff=hits[ix,j].astype(int)-hits[ix,ref].astype(int)
        ar=np.stack([np.ones(n),axes[ix,j]-axes[ix,ref],diff,diff*yen],1)
        daily=np.stack([ar[days==day].sum(0) for day in sorted(set(days[~train]))])
        N,A,H,Y=daily[np.random.default_rng(1213).integers(len(daily),size=(3000,len(daily)))].sum(1).T
        return {k:np.quantile(z,[.025,.975]).round(3).tolist() for k,z in [('axis',100*A/N),('hit',100*H/N),('roi',Y/(2*N))]}
    report=dict(version='1.4.0',sha=os.environ['GITHUB_SHA'],scope=scope,coverage=coverage,schema=schema,research_only=True,
        rules='Frozen B/F/E and G pool features. Add C exhibition and D equipment proxies, raw prior-date rider/lane, pair history and interactions. No verified actual entry course or isolated motor effect. All 15 axes with best 12 mass and G top two. Prior reference reuses full_shrunk axis only. Fixed logistic training Sep-Oct, Nov-Dec5 evaluation previously inspected. 100 yen each. Paired daily 95% CIs in percentage points unadjusted for multiple comparisons.',
        evaluation={k:stats(j,~train) for k,j in choices.items()},
        ci={k:{r:paired(j,choices[r]) for r in ('joint','prior_axis')} for k,j in choices.items()},
        monthly={m:{k:stats(j,np.char.startswith(days,m)) for k,j in choices.items()} for m in ('2026-11','2026-12')},
        venues={v:{k:stats(j,(~train)&np.array([x[1]==v for x in keys])) for k,j in choices.items()} for v in range(1,25)})
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('axes','independent','db','out'):parser.add_argument('--'+k,type=Path,required=True)
    main(parser.parse_args())
