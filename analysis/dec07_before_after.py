"""Frozen retrospective comparison for Dec 7. No new policy or betting actions.
Use verified historical input, rebuild unchanged component fits, and apply
archived conditional/technique coefficients. Settle only for descriptive audit.
"""
import json,sys,sqlite3,runpy,gc
from pathlib import Path
from collections import Counter,defaultdict,deque
from datetime import date
import re,unicodedata,tempfile,hashlib
import numpy as np
from scipy.special import logsumexp
from annual_order_audit import ORD,TRIOS,GROUP
import annual_order_audit
DAY='2026-12-07'
ROOT=Path.cwd()
AN=ROOT/'analysis'
DB=ROOT/'boatrace_master.sqlite'
EX=ROOT/'exhibition.sqlite'
CODE=ROOT/'main-code'
STATE=ROOT/'state'
LIVE=ROOT/'live-snapshot'/'live'/DAY
def read(p):return json.loads(Path(p).read_text())
def section(path,start,end):
    s=Path(path).read_text()
    assert s.count(start)==1 and s.count(end)==1,(str(path),start,end)
    return s[s.index(start):s.index(end)]
def execute(source,path,ns):exec(compile(source,str(path),'exec'),ns)
def equal_prob(a,b,tag):
    assert a.shape==b.shape and np.allclose(a,b,rtol=2e-6,atol=2e-7),(tag,float(np.max(abs(a-b))))
    assert np.array_equal(a.argmax(axis=1),b.argmax(axis=1)),tag+' argmax'
def trio(q):return np.stack([q[:,GROUP==g].sum(axis=1) for g in range(20)],axis=1)
def normalized(q):return q/q.sum(axis=1,keepdims=True)
def progress(stage,**kw):print(json.dumps(dict(stage=stage,**kw),ensure_ascii=False),flush=True)

# Verify historical source provenance from the previous exact run. No raw
# unofficial data committed or uploaded; the local scratch sidecar is discarded.
oldcoverage=read(ROOT/'frozen'/'coverage.json')
newcoverage=read(ROOT/'coverage.json')
changed=[d for d,a in oldcoverage['days'].items() if a.get('sha256')!=newcoverage['days'].get(d,{}).get('sha256')]
progress('historical_sidecar',matched=newcoverage['matched_result_races'],source_hash_changes=len(changed))
assert newcoverage['integrity_check']=='ok'
# Use precisely the former frozen production replay input-selection logic.
sys.argv=[str(AN/'dec07_final_audit.py'),str(LIVE),str(CODE),str(STATE)]
r=runpy.run_path(sys.argv[0],run_name='__main__')
old=read(ROOT/'dec07-frozen'/'dec07-final-audit.json')
assert r['out']['replay']==old['replay']
assert r['out']['missing_model_keys']==old['missing_model_keys']
assert r['rows']==old['rows']
assert old['replay']['n']==129 and old['scheduled']==132
target_keys=[(DAY,int(a['venue']),int(a['race'])) for a in old['rows']]
target_set=set(target_keys)
assert len(target_keys)==len(target_set)==129
rows={ (DAY,a['venue'],a['race']):a for a in r['rows']}
candidates=r['candidates'];raws=r['raws'];state=r['state']
from model.exhibition14_features import base_features,shape_and_raw,past_row,extra,probabilities
from model.trifecta import settle
from model.exhibition14_dual import settle_trio
# Separate immutable historic database from scratch Dec7 projection. New rows
# are only used in temporary local SQL views, with a distinct provenance table.
# Current labels are required for settlement and never fed into feature fits.
with sqlite3.connect(DB) as db:
    db.execute('ALTER TABLE entries RENAME TO archived_entries')
    db.execute('ALTER TABLE payouts RENAME TO archived_payouts')
    db.execute('CREATE TABLE dec07_entries AS SELECT * FROM archived_entries WHERE 0')
    db.execute('CREATE TABLE dec07_payouts AS SELECT * FROM archived_payouts WHERE 0')
    db.execute("CREATE VIEW entries AS SELECT * FROM archived_entries WHERE day<'2026-12-07' UNION ALL SELECT * FROM dec07_entries")
    db.execute("CREATE VIEW payouts AS SELECT * FROM archived_payouts WHERE day<'2026-12-07' UNION ALL SELECT * FROM dec07_payouts")
    with sqlite3.connect(EX) as ex:
        ex.execute('DELETE FROM exhibition WHERE day=?',(DAY,))
        for key in target_keys:
            d,v,n=key;b,p,src=candidates[v,n];row=rows[key]
            times={int(x['boat']):float(x['exhibition_time']) for x in p['boats']}
            assert set(times)==set(b)==set(range(1,7))
            db.executemany('INSERT INTO dec07_entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                [(None,d,v,n,l,b[l][0],None,*b[l][1:]) for l in range(1,7)])
            win=row['result'];winf='-'.join(sorted(win.split('-')))
            assert row['odds3f'] is not None
            db.executemany('INSERT INTO dec07_payouts VALUES(?,?,?,?,?,?,?)',
                [(None,d,v,n,'3連単',win,round(100*row['odds3t'])),(None,d,v,n,'3連複',winf,round(100*row['odds3f']))])
            ex.executemany('INSERT INTO exhibition VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                [(d,v,n,l,b[l][0],times[l],None,None,src,None,None) for l in range(1,7)])
        ex.commit()
    db.commit()
# Use original fit and feature code, extending only the requested day boundary.
# The prior model's fit is repeated because the nonlinear component was not
# serialized. All old probabilities must reproduce before new ones are used.
annual_order_audit.END=DAY
ip=AN/'independent_markets_audit.py'
prefix=ip.read_text().split('# Verify reproduced forecasts against the frozen ledger before comparing markets.')[0]
assert prefix.count("qs['H_ensemble']=")==1
sys.argv=[str(ip),str(DB),str(EX),str(CODE),str(STATE)]
g={'__file__':str(ip),'__name__':'__audit__'}
execute(prefix,ip,g)
oldz=np.load(ROOT/'frozen'/'independent-market-probabilities.npz',allow_pickle=False)
historical=[(d,int(v),int(n)) for d,v,n in oldz['keys']]
allkeys=[k for k,t in zip(g['keys'],g['test']) if t]
assert allkeys==historical+target_keys,(len(allkeys),len(historical),len(target_keys))
assert int(g['train'].sum())==27433
assert np.max(g['dd'])==DAY and len(historical)==24078
N=len(target_keys);H=len(historical)
components=['A_current14','B_skill_course','C_exhibition','D_equipment','F_recent_form','G_independent_positions']
new={}
for name in components:
    a=g['qs'][name].astype(np.float32)
    equal_prob(a[:H],oldz['t_'+name],name)
    new[name]=a[H:].copy()
progress('component_reproduction',historical_races=H,components=len(components),target=N)
# Free large training arrays before the remaining small inference steps.
del g;gc.collect()
# Recreate the actual production A probabilities directly from its saved
# 14-day state. Also retain A from the historical research feature history,
# so any state construction differences are explicit rather than concealed.
w,h,_=state
xp=[]
for d,v,n in target_keys:
    b,p,_=candidates[v,n]
    times=np.array([[float(x['exhibition_time']) for x in sorted(p['boats'],key=lambda x:int(x['boat']))]])
    _,raw=shape_and_raw(times);past=np.zeros((1,6,5))
    for l in range(1,7):
        reg=b[l][0];a,c=h['rider'].get(str(reg),[0,0]);e,f=h['local'].get(f'{reg}:{v}',[0,0])
        past[0,l-1]=past_row(raw[0,l-1],a,c,e,f)
    xp.append(np.concatenate([base_features(b,v)[None,:,:],extra(times,past)],axis=2)[0])
Aprod=probabilities(np.array(xp),np.asarray(w['weights']))
Ares=new['A_current14'].astype(float)
# Reproduce the learned K inference on a fixed prior sample and Dec7.
# All parameters/scales/temperatures are from the earlier artifacts.
kr=read(ROOT/'conditional'/'conditional-order-audit.json')
lr=read(ROOT/'technique'/'winning-technique-audit.json')
ir=read(ROOT/'frozen'/'independent-markets-audit.json')
kz=np.load(ROOT/'conditional'/'conditional-order-probabilities.npz',allow_pickle=False)
lz=np.load(ROOT/'technique'/'winning-technique-probabilities.npz',allow_pickle=False)
for z in (kz,lz):
    for field in ('keys','truth3t','truth3f'):assert np.array_equal(z[field],oldz[field])
assert kr['selected']=={'3t':'pressure_0.01_all','3f':'pressure_0.01_all'}
assert lr['selected']=={'3t':'all_0.01','3f':'all_0.01'}
# Last 128 historical rows are solely for reproduction checks, not tuning.
sidx=np.arange(H-128,H)
checkkeys=[historical[i] for i in sidx]+target_keys
sample=len(sidx);nn=len(checkkeys)
Z={'t_'+m:np.concatenate([oldz['t_'+m][sidx],new[m]]) for m in components}
kp=AN/'conditional_order_audit.py'
pre=section(kp,'def softmax(q):','def fit_stage(stage,family,pen):')
pre=pre.replace("mean=strength[cal].mean(axis=(0,1));std=np.maximum(strength[cal].std(axis=(0,1)),.02)","mean=np.array(fixed_report['strength_mean']);std=np.array(fixed_report['strength_std'])")
pre=pre.replace("y=ORD[truth['3t']]","")
ns=dict(np=np,logsumexp=logsumexp,z=Z,report=ir,fixed_report=kr,n=nn,v=np.array([x[1] for x in checkkeys]),ORD=ORD)
execute(pre,kp,ns)
execute(section(kp,'def infer(ix,prev,family,params):','def build(family,pen,stages):'),kp,ns)
par=[(np.array(x['weights']),np.array(x['scale'])) for x in kr['parameters']['pressure_0.01_all']]
ii=np.arange(nn);i,j,k=ORD.T
infer=ns['infer']
p1=infer(ii,[],'pressure',par[0])
p2=np.zeros((nn,6,6));p3=np.zeros((nn,6,6,6))
for a in range(6):
    pa=[np.full(nn,a)]
    p2[:,a,:]=infer(ii,pa,'pressure',par[1])
    for b in range(6):
        if a!=b:p3[:,a,b,:]=infer(ii,pa+[np.full(nn,b)],'pressure',par[2])
K=p1[:,i]*p2[:,i,j]*p3[:,i,j,k]
assert np.allclose(K.sum(axis=1),1)
equal_prob(K[:sample],kz['q3t'][sidx],'K3t')
equal_prob(trio(K[:sample]),kz['q3f'][sidx],'K3f')
progress('conditional_reproduction',historical_sample=sample,target=N)
# Generate technique features with official archive data through Dec6 only,
# using the original feature code and the new entries view. No current-day
# finish/technique enters this inference.
lp=AN/'winning_technique_audit.py'
source=section(lp,"sys.path.insert(0,str(Path(__file__).resolve().parents[1]))","cond=np.load(conditionalpath,allow_pickle=False)")
source=source.replace("FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-06'","FROM entries WHERE day BETWEEN '2026-01-01' AND '2026-12-07'")
t3=np.array([np.flatnonzero((ORD==np.array([int(x)-1 for x in rows[key]['result'].split('-')])).all(axis=1))[0] for key in target_keys])
ts=np.concatenate([oldz['truth3t'][sidx],t3])
ls=dict(__file__=str(lp),sys=sys,Path=Path,sqlite3=sqlite3,re=re,unicodedata=unicodedata,tempfile=tempfile,hashlib=hashlib,date=date,defaultdict=defaultdict,deque=deque,Counter=Counter,np=np,ORD=ORD,dbpath=str(DB),keys=checkkeys,n=nn,truth={'3t':ts},hold=np.ones(nn,bool))
execute(source,lp,ls)
assert ls['matched'].all()
F=ls['F'];F=F-F.mean(axis=1,keepdims=True)
pr=lr['parameters']['all_0.01']
# Original L consumed serialized float32 K probabilities, then normalized.
qbase=normalized(np.concatenate([kz['q3t'][sidx],K[sample:].astype(np.float32)]).astype(float))
log=np.log(qbase.clip(1e-15))+np.clip(F/np.array(pr['scale']),-8,8)@np.array(pr['weights'])
L=np.exp(log-logsumexp(log,axis=1,keepdims=True))
equal_prob(L[:sample],lz['3t'][sidx],'L3t')
equal_prob(trio(L[:sample]),lz['3f'][sidx],'L3f')
progress('technique_reproduction',historical_sample=sample,target=N,verified_archive_races=ls['counts']['verified_method_races'])
# Settle all 129 identical rows, preserving all payouts and refunds. Only
# existing fixed variants are evaluated; no post-outcome model selection.
def orderstr(a):return '-'.join(str(int(x)+1) for x in a)
def evaluate(name,q,f):
    pred=[]
    for ix,(_,v,n) in enumerate(target_keys):
        raw=raws[v,n];a=orderstr(ORD[q[ix].argmax()]);b=orderstr(TRIOS[int(f[ix])])
        t=settle(a,raw);s=settle_trio(b,raw)
        assert t is not None and s is not None
        pred.append(dict(venue=v,race=n,trifecta=a,trio=b,trifecta_paid=t[0],trio_paid=s[0],trifecta_hit=t[1],trio_hit=s[1],refunds=t[2]+s[2]))
    metrics=r['summary'](pred)
    return dict(metrics=metrics,rows=pred)
models={
    'A_production_same':evaluate('A_production_same',Aprod,GROUP[Aprod.argmax(axis=1)]),
    'A_production_marginal':evaluate('A_production_marginal',Aprod,trio(Aprod).argmax(axis=1)),
    'A_research_marginal':evaluate('A_research_marginal',Ares,trio(Ares).argmax(axis=1)),
    'K_conditional':evaluate('K_conditional',K[sample:],trio(K[sample:]).argmax(axis=1)),
    'L_technique':evaluate('L_technique',L[sample:],trio(L[sample:]).argmax(axis=1))}
assert models['A_production_same']['metrics']==old['replay']
out=dict(day=DAY,scheduled=132,common_n=N,missing=old['missing_model_keys'],historical_reproduction=H,parameter_check_sample=sample,
    source_hash_changes=len(changed),base_state_diff_order_count=int((Aprod.argmax(axis=1)!=Ares.argmax(axis=1)).sum()),
    models=models,limitations=['retrospective research, not actual issued predictions','129 of 132 races; remaining three have no usable exhibition','same 100 yen each market per race; no new policy or selection','historical source timestamps not independently certified','fixed K and L parameters, unchanged earlier training','no production change'])
Path('dec07-before-after.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({**out,'models':{m:a['metrics'] for m,a in models.items()}},ensure_ascii=False),flush=True)
