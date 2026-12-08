"""Connect frozen downstream models to the same current pre-cutoff input as A-H."""
import json,gzip,hashlib
from datetime import date,timedelta,datetime
from pathlib import Path
import numpy as np,joblib
from scripts.research_shadow import field,probabilities,parse_results,read
from model.runtime import JST
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_chain(a,today):
    out={'status':'chain not initialized','course_incomplete':True,'coverage':{}}
    try:
        from context_live_adapter import history,append
        m=read(a.chain/'manifest.json',{})
        def verified(name):
            p=a.chain/name
            if sha(p)!=m['files'][name]:raise ValueError('chain digest mismatch '+name)
            return p
        out.update(k=read(verified('K.json')),n=joblib.load(verified('N.joblib')),o=read(verified('O4.json')),status='K/N/O4 historical parity verified')
        # Separate gate: only the checked context pipeline can activate Q/T/U/V.
        parity=read(a.context_parity/'parity.json',{})
        if parity.get('status')!='exact_replay' or set(parity.get('verified',[]))!={'O4','Q','T3','U'}:
            out['status']+='; context replay pending';return out
        hs=history(json.loads(gzip.decompress(verified('course_history.json.gz').read_bytes())))
        d=date.fromisoformat(m['history_through'])+timedelta(days=1);incomplete=False
        while d<today:
            root=a.live/str(d);doc=read(a.recovered/str(d)/'history.json',{})
            sch=read(root/'schedule.json',{}).get('races',{})
            cov={'scheduled':len(sch),'verified_course':0,'missing_course':0,'nonstandard':0,'missing_results':0}
            if not sch:cov['missing_results']+=1
            if doc.get('date')!=str(d) or not doc.get('retrospective') or not doc.get('source_sha256'):doc={}
            for key,r in sorted(sch.items()):
                raw=read(root/'results'/f'{key}.json',{})
                if raw.get('status')=='cancelled':cov['nonstandard']+=1;continue
                if raw.get('status')!='confirmed':cov['missing_results']+=1;continue
                parsed=parse_results(raw)
                if not parsed:cov['nonstandard']+=1;continue
                rows=doc.get('races',{}).get(key,{}).get('actual_result',[])
                if len(rows)!=6 or any(parsed.get(l)!=(reg,f,st) for l,reg,f,c,st in rows):
                    cov['missing_course']+=1;continue
                v=int(key.split('-')[0]);append(hs,d.toordinal(),v,rows);cov['verified_course']+=1
            out['coverage'][str(d)]=cov
            incomplete|=bool(cov['missing_course'] or cov['missing_results'])
            d+=timedelta(days=1)
        t1m=read(a.t1/'manifest.json',{})
        if t1m.get('version')!='research-shadow-T1-v1' or sha(a.t1/'T1.joblib')!=t1m['files']['T1.joblib']:raise ValueError('T1 digest mismatch')
        vparams=[]
        for line in (a.vstate/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split();p=a.vstate/name
            if sha(p)!=digest:raise ValueError('V digest mismatch')
            vparams.append(read(p))
        # Freeze the choice on the September selection cohort, not October-Dec returns.
        v=min(vparams,key=lambda x:x['historical_selection']['order_logloss'])
        out.update(qp=read(verified('Q.json')),mix=read(verified('mixtures.json')),t1=joblib.load(a.t1/'T1.joblib'),t2=joblib.load(verified('T2.joblib')),history=hs,vparams=v,course_incomplete=incomplete,status='context verified; prior course '+('partial reference' if incomplete else 'complete'))
    except (OSError,ValueError,KeyError,TypeError,ImportError) as e:out['status']=str(e)
    return out
def extend_predictions(chain,full,boats,v,r,times,preview,today):
    from conditional_live_adapter import infer,ORD
    if not all(k in chain for k in ('k','n','o')):return {}
    qs={k:np.asarray(full[k])[None,:] for k in chain['k']['components']}
    out={k:q[0] for k,q in infer(qs,chain['k'],chain['n'],chain['o'],[v],[r]).items()}
    if 'history' not in chain:return out
    from context_live_adapter import fields,Q,t2_field,mixtures
    from v_course_live_adapter import course_field,adjust
    h=chain['history'];t=today.toordinal()
    S,D=fields(boats,v,times,h,t)
    q=Q(out['O4_venue'],S,D,chain['qp'])
    hist={str(reg):[list(x) for x in rows if x[0]<t] for reg,rows in h['H'].items()}
    tf=field(boats,v,preview,hist,t);p1=probabilities(chain['t1'],tf);p2=probabilities(chain['t2'],t2_field(tf,S,D))
    t3,u=mixtures(q,p1,p2,chain['mix'])
    f=course_field([boats[l][0] for l in range(1,7)],hist,today)
    vp=adjust(np.asarray(t3,dtype=np.float32)/np.float32(t3.sum()),f,ORD,chain['vparams'],'T3_frozen',True)
    add={'Q':q,'T1':p1,'T2':p2,'T3':t3,'U':u,'V':vp}
    for name,x in add.items():
        if not np.isfinite(x).all() or not np.isclose(x.sum(),1) or x.shape!=(120,):raise ValueError(name+' invalid distribution')
    return {**out,**add}
