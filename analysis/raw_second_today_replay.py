"""Retrospective Dec9 replay using saved pre-cutoff forecasts, not prospective predictions."""
import sys,json,gzip,hashlib,subprocess
from pathlib import Path
from datetime import date,datetime,timedelta
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
assert len(sys.argv)==10
frozen,consensus,dbpath,expath,main_path,live_path,forecast_path,state_path,history_path=sys.argv[1:]
main_path,live_path,forecast_path,state_path,history_path=map(lambda x:Path(x).resolve(),[main_path,live_path,forecast_path,state_path,history_path])
# Build exact historical features of the selected raw+meta conditional model.
sys.argv=[sys.argv[0],frozen,consensus,dbpath,expath]
p=Path(__file__).with_name('raw_second_exclusion_audit.py')
source=p.read_text();anchor='target=actual_lane[ix,candidate].astype(int)'
assert source.count(anchor)==1
exec(compile(source.split(anchor)[0],str(p),'exec'),globals())
today=date.fromisoformat('2026-12-09')
hist=(dates<np.datetime64(today))&(dates>=np.datetime64(today)-np.timedelta64(30,'D'))
first_hit=actual_lane[ids,first].astype(bool)
tr=np.flatnonzero(hist&first_hit)
assert len(tr)>100 and str(dates[tr].max())<'2026-12-09'
target=actual_lane[ix,candidate].astype(int)
fit_model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=20261209)
fit_model.fit(combined[tr].reshape(-1,combined.shape[-1]),target[tr].ravel())
# Runtime imports after historical feature extraction; no network or model fitting on today.
sys.path.insert(0,str(main_path))
from scripts.research_shadow import records,entry,read
from scripts.x20_research_bridge import extend,st,timestamp
from scripts.x20_settlement import payout
from model.preview_policy import select_preview
from x_frozen_feature_adapter import index_history,build,predict,ORDER,MAP
assert np.array_equal(o,ORDER)
state=read(state_path/'x-frozen-research-state.json',{})
parity=read(history_path/'x-adapter-parity-report.json',{})
hp=history_path/'x-history-180d.json.gz'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert parity['history_sha256']==sha(hp) and parity['state_sha256']==sha(state_path/'x-frozen-research-state.json')
history=json.loads(gzip.decompress(hp.read_bytes()))
base=date.fromisoformat(state['history_through'])
history_coverage=extend(history,base,today,live_path)
hidx=index_history(history);root=live_path/str(today);fr=forecast_path/str(today)
schedule=read(root/'schedule.json',{});assert schedule['date']==str(today)
model_names=sorted(k[2:] for k in z.files if k.startswith('t_'))
assert len(model_names)==8
def transform(probs,ps,marginal,raw,ctxs,pairdetail,v):
    lp=marginal@lane_map
    fst=int(lp.argmax());cand=np.delete(np.arange(6),fst)
    pairids=pair_idx[fst,cand];ff=[]
    def add(a):
        arr=np.broadcast_to(a,(5,)).astype(float);ff.append(arr)
    def dist(m):
        m=np.asarray(m,float);m=m/m.sum()
        lp=m@lane_map;pp=m@pair_map;cond=pp[pairids]/max(lp[fst],1e-8)
        for a in (lp[cand],pp[pairids],cond,lp[fst],lp[cand]-lp[cand].max()):add(a)
        return cond
    cond=dist(marginal)
    for name in ('G_reference','X_recent','X_opponents','X_exhibition','X_combined','mean_probability'):dist(ps[name])
    for name in model_names:
        q=probs[name]
        for pos in range(3):
            lp=q@(o[:,pos,None]==np.arange(6))
            add(lp[cand]);add(lp[fst])
    for a in (cand/5,fst/5,np.abs(cand-fst)/5,(v-1)/23):add(a)
    for lane in range(6):add(cand==lane);add(fst==lane)
    for venue in range(24):add(v-1==venue)
    assert len(ff)==len(meta)==123
    for a in (raw,*ctxs):
        for k in range(a.shape[1]):
            x=a[:,k];ca=x[cand];head=x[fst]
            for b in (ca,head,ca-head,ca-x.mean(),(x[:,None]>x[None,:]).sum(1)[cand]/5):add(b)
    for k in range(3):add(pairdetail[cand,fst,k])
    for a in (True,True,True):add(a)
    for a in (cand/5,fst/5,np.abs(cand-fst)/5,(v-1)/23):add(a)
    for lane in range(6):add(cand==lane);add(fst==lane)
    for venue in range(24):add(v-1==venue)
    x=np.stack(ff,axis=1).astype(np.float32)
    assert x.shape==(5,combined.shape[-1]) and np.isfinite(x).all()
    pp=fit_model.predict_proba(x)[:,1]
    return fst,cand,cond,pp
def combinations_for(q,pick,ex):
    remain=[n for n in pick if n not in ex]
    opts=list(combinations(remain,2))
    if not opts:return [],[]
    pair=max(opts,key=lambda p:float(q[(ORDER[:,:,None]==np.array(p)[None,None,:]).any(1).all(1)].sum()))
    sets_out=[tuple(sorted((*pair,k))) for k in range(6) if k not in pair and k not in ex]
    return pair,sets_out
def replay(key,r):
    v,n=map(int,key.split('-'));cut=timestamp(f"{today}T{r['deadline_jst']}:00+09:00")
    rev=cut.strftime('%H%M');probs={};saved={}
    for name in model_names:
        p=read(fr/'predictions'/key/rev/(name+'.json'),{})
        if p.get('status')!='saved' or p.get('key')!=key or p.get('model')!=name:raise ValueError('missing saved '+name)
        if timestamp(p['cutoff'])!=cut or not timestamp(p['entry_fetched_at'])<=timestamp(p['calculated_at'])<cut:raise ValueError('timestamp mismatch '+name)
        if p.get('exhibition_fetched_at') and not timestamp(p['exhibition_fetched_at'])<=timestamp(p['calculated_at']):raise ValueError('exhibition timestamp '+name)
        q=np.asarray(p['probabilities'],float)
        if q.shape!=(120,) or not np.isfinite(q).all() or (q<0).any() or not np.isclose(q.sum(),1):raise ValueError('probability '+name)
        q=q/q.sum()
        if '-'.join(str(i+1) for i in ORDER[q.argmax()])!=p['trifecta']:raise ValueError('order '+name)
        probs[name]=q;saved[name]=p
    gp=saved['G_independent_positions'];et=timestamp(gp['entry_fetched_at']);xt=timestamp(gp['exhibition_fetched_at'])
    rr=records(root,key,rev);b,e=entry(root,key,rr,et);ex=select_preview(rr,cut,xt)
    if not b or timestamp(e['fetched_at'])!=et or not ex or timestamp(ex['fetched_at'])!=xt:raise ValueError('exact G inputs unavailable')
    boats=sorted(ex['preview']['boats'],key=lambda x:int(x['boat']))
    ev=[(float(x['exhibition_time']),st(x.get('exhibition_st_raw'))) for x in boats]
    regs=[b[i][0] for i in range(1,7)];ctxs=build(regs,ev,hidx,today.toordinal())
    ps,out=predict(probs['G_independent_positions'],ctxs,v,state)
    ps['mean_probability']=np.mean([ps[m] for m in ('G_reference','X_recent','X_opponents','X_exhibition','X_combined')],axis=0)
    q=out['order_60d_venue'];marginal=ps['venue_calibrated_mean']
    raw=[]
    for l in range(1,7):
        _,grade,*vals=b[l];vals=np.array(vals,dtype=float);valid=np.isfinite(vals)
        raw.append(np.r_[np.where(valid,vals,0),valid,[grade==g for g in ('A1','A2','B1')]])
    raw=np.asarray(raw,dtype=np.float32)
    pairdetail=np.zeros((6,6,3));t=today.toordinal();phist=hidx[1]
    for i,reg in enumerate(regs):
        for j,other in enumerate(regs):
            if i==j:continue
            h=[x for x in phist.get((reg,other),[]) if t-180<=x[0]<t]
            pairdetail[i,j]=[sum(x[1] for x in h)/(len(h)+6),sum(x[2] for x in h)/(len(h)+6),np.log1p(len(h))/4]
    fst,cand,cond,pp=transform(probs,ps,marginal,raw,ctxs,pairdetail,v)
    sec=int(cand[np.argmax(.5*cond+.5*pp)])
    old=np.argsort(-(marginal@lane_map),kind='stable')[:2]
    pick=ORDER[q.argmax()].tolist()
    pair,combos=combinations_for(q,pick,[fst,sec])
    opair,ocombos=combinations_for(q,pick,old)
    nums=lambda seq:''.join(str(int(x)+1) for x in seq)
    row={'key':key,'cutoff':cut.isoformat(),'status':'replayed','prediction':nums(pick),'excluded':nums([fst,sec]),'fixed':nums(pair),'combinations':[nums(x) for x in combos],
         'baseline_excluded':nums(old),'baseline_fixed':nums(opair),'baseline_combinations':[nums(x) for x in ocombos],
         'latest_input_at':max(p['calculated_at'] for p in saved.values()),'history_status':'coverage_limited_reference',
         'stake3t':600*len(combos),'stake3f':100*len(combos),'baseline_stake3t':600*len(ocombos),'baseline_stake3f':100*len(ocombos)}
    result=read(root/'results'/f'{key}.json',{})
    if not result or result.get('status')!='confirmed':
        row['status']='result_unavailable';return row
    if not cut<=timestamp(result['fetched_at']):raise ValueError('result timestamp')
    a,y,zz=payout(result);actual=tuple(i-1 for i in a);s=tuple(sorted(actual))
    hit=s in combos;ohit=s in ocombos
    row.update(status='settled',actual=''.join(map(str,a)),trifecta_payout=y,trio_payout=zz,
        hit=hit,baseline_hit=ohit,first_hit=fst not in actual,second_hit=sec not in actual,
        both_hit=fst not in actual and sec not in actual,fixed_hit=len(pair)==2 and all(i in actual for i in pair),
        baseline_second_hit=int(old[1]) not in actual,baseline_both_hit=all(i not in actual for i in old),
        paid3t=y if hit else 0,paid3f=zz if hit else 0,baseline_paid3t=y if ohit else 0,baseline_paid3f=zz if ohit else 0)
    return row
rows=[]
for key,r in sorted(schedule['races'].items(),key=lambda x:(x[1]['deadline_jst'],x[0])):
    try:
        if r.get('status')!='result_posted':
            row={'key':key,'cutoff':r['deadline_jst'],'status':'not_result_posted'}
        else:row=replay(key,r)
    except (ValueError,KeyError,TypeError,AssertionError,OSError) as e:row={'key':key,'cutoff':r['deadline_jst'],'status':'unavailable','reason':str(e) or type(e).__name__}
    rows.append(row)
settled=[r for r in rows if r['status']=='settled']
def metrics(prefix=''):
    n=len(settled);out={'n':n,'hits':sum(r[prefix+'hit'] for r in settled)}
    for market in ('3t','3f'):
        stake=sum(r[prefix+'stake'+market] for r in settled);paid=sum(r[prefix+'paid'+market] for r in settled)
        out[market]={'stake':stake,'paid':paid,'profit':paid-stake,'roi_pct':100*paid/stake if stake else None}
    return out
report={'date':str(today),'research_only':True,'retrospective_replay':True,'production_eligible':False,'model':'raw-combined-conditional-30-blend0.5',
    'train_n':len(tr),'training_through':str(dates[tr].max()),'training_from':str(dates[tr].min()),'scheduled':len(rows),
    'result_posted':sum(r.get('status')=='result_posted' for r in schedule['races'].values()),
    'history_coverage':history_coverage,'features':combined.shape[-1],'metrics':metrics(),'baseline_metrics':metrics('baseline_'),
    'accuracy':{k:sum(r[k] for r in settled) for k in ('first_hit','second_hit','both_hit','fixed_hit','baseline_second_hit','baseline_both_hit')},
    'source_commits':{k:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip() for k,p in [('runtime',main_path),('live',live_path.parent),('forecast',forecast_path)]},
    'limitations':['Retrospective replay; new predictions were not published before cutoff','Training archive ends Dec5; Dec6-8 unavailable for retraining; prior-day context extended from saved data with coverage limitations','Only exact saved A-H forecasts and matching entry/exhibition observations; missing races retained as unavailable','Feature historical publication times not proven individually','No real purchases or production changes'],'rows':rows}
Path('raw-second-today-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))
assert settled,'No eligible settled races; inspect report'
