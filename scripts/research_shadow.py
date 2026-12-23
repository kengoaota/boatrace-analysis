"""Separate prospective research recorder; no purchases, no production writes."""
import sys,json,gzip,hashlib,re,unicodedata
from datetime import date,datetime,timedelta
from pathlib import Path
from collections import defaultdict
import numpy as np,joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.runtime import JST,read,boat_data
from model.preview_policy import select_preview
from model.exhibition14_features import ORD
from model.trifecta import settle as settle3t
from model.exhibition14_dual import settle_trio
VERSION='research-shadow-v1'
REGISTRY={'K':'historical-only; executable artifact not exported','Q':'historical-only; executable artifact not exported','T1':'research-shadow-T1-v1','T3':'requires exact Q and T1 adapters','U':'requires exact Q, T1 and T2 adapters','V':'requires exact T3 and course adapter'}
LANES=set(range(1,7));WINDOWS=(14,30,60,90);aa,bb,cc=ORD.T
def norm(s):return unicodedata.normalize('NFKC',str(s)).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def put(path,obj,immutable=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.exists():return
    text=json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if path.exists() and path.read_text()==text:return
    tmp=path.with_suffix('.tmp');tmp.write_text(text);tmp.replace(path)
def parse_results(raw):
    """Normal six-finisher subset; frame and registration checked later."""
    tabs=raw.get('tables',[])
    if raw.get('status')!='confirmed' or not tabs:return None
    finish={};starts={}
    for table in tabs:
        if not table:continue
        head=list(map(norm,table[0]))
        if head[:3]==['着','枠','ボートレーサー']:
            for row in table[1:]:
                if len(row)<3:continue
                a,b,c=map(norm,row[:3]);reg=re.match(r'^(\d{4})\b',c)
                if b not in '123456' or len(b)!=1 or a not in '123456' or len(a)!=1 or not reg:continue
                l=int(b)
                if l in finish:raise ValueError('duplicate finish lane')
                finish[l]=(int(reg[1]),int(a))
        if head==['スタート情報']:
            for row in table[1:]:
                s=' '.join(map(norm,row));m=re.match(r'^([1-6])\s+(\.\d{2,3}|0\.\d{2,3})(?:\s|$)',s)
                if m:
                    l=int(m[1]);v=float(m[2])
                    if l in starts:raise ValueError('duplicate start lane')
                    if 0<=v<=.5:starts[l]=v
    if set(finish)!=LANES or {x[1] for x in finish.values()}!=LANES:return None
    return {l:(reg,f,starts.get(l)) for l,(reg,f) in finish.items()}
def records(root,key,rev):
    # The live collector's protected first-pass exhibition is the 9-minute
    # snapshot.  Keep it in the shared reader so the independent G model can
    # publish as soon as that snapshot arrives instead of waiting for the
    # optional standalone exhibition request or the later 8-minute pass.
    return [read(root/'timed'/key/f'{rev}-{s:02}.json',{}) for s in (20,15,10,9,8)]+[read(root/'exhibition_live'/key/f'{rev}.json',{})]
def entry(root,key,rec,limit):
    choices=[read(root/f/f'{key}.json',{}) for f in ('morning_entries','recovery_entries')]+[x.get('pages',{}).get('racelist',{}) for x in rec]
    for a in choices:
        if a.get('status')!='saved':continue
        try:
            at=datetime.fromisoformat(a['fetched_at'])
            if at.tzinfo is None or at>limit or at.astimezone(JST).date()!=limit.astimezone(JST).date():continue
            b=boat_data(a)
            if set(b)==LANES and len({x[0] for x in b.values()})==6 and np.isfinite([x[2:] for x in b.values()]).all():return b,a
        except (ValueError,KeyError,TypeError):continue
    return {},{}
def advance(history,base,live,today):
    """Only previous-day results. Missing result records block inference."""
    coverage={};d=base+timedelta(days=1)
    while d<today:
        ds=d.isoformat();root=live/ds;sch=read(root/'schedule.json',{}).get('races',{})
        if not sch:raise ValueError('missing prior day schedule: '+ds)
        counts=dict(scheduled=len(sch),normal=0,excluded=0,missing=0,identity_missing=0)
        for key,r in sch.items():
            raw=read(root/'results'/f'{key}.json',{})
            if raw.get('status')=='cancelled' or r.get('status') in ('cancelled','postponed'):counts['excluded']+=1;continue
            if raw.get('status')!='confirmed':counts['missing']+=1;continue
            try:
                rat=datetime.fromisoformat(raw['fetched_at'])
                if rat.tzinfo is None or rat>=datetime.combine(today,datetime.min.time(),JST):raise ValueError('invalid prior result time')
                parsed=parse_results(raw)
                if parsed is None:counts['excluded']+=1;continue
                cut=datetime.fromisoformat(f"{ds}T{r['deadline_jst']}:00+09:00")
                boats,_=entry(root,key,records(root,key,cut.strftime('%H%M')),cut-timedelta(microseconds=1))
                if not boats or any(parsed[l][0]!=boats[l][0] for l in LANES):
                    counts['identity_missing']+=1;continue
                for l,(reg,f,st) in parsed.items():
                    # Actual course is unnecessary for T1; use null, never infer from frame.
                    history.setdefault(str(reg),[]).append([d.toordinal(),l,f,None,st])
                counts['normal']+=1
            except (ValueError,KeyError,TypeError):counts['identity_missing']+=1
        coverage[ds]=counts
        if counts['missing'] or counts['identity_missing'] or not counts['normal']:
            raise ValueError('prior history incomplete: '+json.dumps(coverage,ensure_ascii=False))
        d+=timedelta(days=1)
    earliest=today.toordinal()-90
    return {k:[x for x in h if earliest<=x[0]<today.toordinal()] for k,h in history.items()},coverage
def avg(h,f):return sum(f(x) for x in h)/(len(h)+12)
def field(boats,venue,preview,history,t):
    E=np.zeros((6,5));M=np.zeros((6,4));W={w:np.zeros((6,12),np.float32) for w in WINDOWS}
    et=np.array([float(b['exhibition_time']) for b in sorted(preview['boats'],key=lambda b:int(b['boat']))])
    speed=(et.mean()-et)/.1
    for l in range(1,7):
        reg,g,nat,loc,m,b=boats[l];i=l-1
        M[i]=[(nat-5)/2,(loc-5)/2,(m-35)/20,(b-35)/20]
        E[i]=[speed[i],speed[i]-speed[0],speed[i]-speed[i-1] if i else 0,speed[i]-speed[i+1] if i<5 else 0,(et>et[i]).sum()/5]
        h=history.get(str(reg),[])
        for win in WINDOWS:
            w=[x for x in h if t-win<=x[0]<t];wl=[x for x in w if x[1]==l];ws=[x for x in w if x[4] is not None];wls=[x for x in wl if x[4] is not None]
            W[win][i]=[np.log1p(len(w)),np.log1p(len(wl)),avg(w,lambda x:float(x[2]==1)),avg(w,lambda x:float(x[2]<=3)),avg(w,lambda x:(3.5-x[2])/3),avg(wl,lambda x:float(x[2]==1)),avg(wl,lambda x:float(x[2]<=3)),avg(wl,lambda x:(3.5-x[2])/3),avg(ws,lambda x:(.17-x[4])*10),avg(wls,lambda x:(.17-x[4])*10),avg(ws,lambda x:abs(x[4]-.17)*10),np.log1p(len(ws))]
    blocks=[np.concatenate([M,E,np.eye(6),np.broadcast_to(np.eye(24)[venue-1],(6,24))],axis=1)]
    for w in WINDOWS:
        x=W[w];blocks.extend([x,x-x.mean(axis=0,keepdims=True),x-x[:1]])
    return np.concatenate(blocks,axis=1).astype(np.float32)
def probabilities(models,F):
    def infer(model,prev):
        blocks=[F];valid=np.ones(6,bool)
        for a in prev:
            blocks.extend([F[:,:15]-F[a,:15],((np.arange(6)-a)/5)[:,None]])
            valid[a]=False
        X=np.concatenate(blocks,axis=1).astype(np.float32);p=np.zeros(6)
        with threadpool_limits(limits=1):p[valid]=model.predict_proba(X[valid])[:,1].clip(1e-10)
        return p/p.sum()
    p1=infer(models[0],[]);p2=np.zeros((6,6));p3=np.zeros((6,6,6))
    for a in range(6):
        p2[a]=infer(models[1],[a])
        for b in range(6):
            if a!=b:p3[a,b]=infer(models[2],[a,b])
    q=p1[aa]*p2[aa,bb]*p3[aa,bb,cc]
    if not np.isfinite(q).all() or not np.isclose(q.sum(),1):raise ValueError('probability normalization')
    return q
def summarize(q):
    j=int(q.argmax());order=ORD[j];trio=tuple(sorted(order))
    return dict(trifecta='-'.join(str(x+1) for x in order),trio='-'.join(str(x+1) for x in trio),trifecta_probability=float(q[j]),trio_probability=float(sum(q[i] for i,a in enumerate(ORD) if tuple(sorted(a))==trio)),probabilities=q.tolist())
def admissible(cut,calculated,ex_at,entry_at):
    return all(x.tzinfo is not None for x in (cut,calculated,ex_at,entry_at)) and max(ex_at,entry_at)<=calculated<cut
def run(state,live,out,source_sha):
    today=datetime.now(JST).date();ds=today.isoformat();root=live/ds;dest=out/ds
    sch=read(root/'schedule.json',{}).get('races',{});models=None;error=None;coverage={}
    try:
        manifest=read(state/'manifest.json',{})
        if manifest.get('version')!=REGISTRY['T1'] or manifest.get('research_sha')!='5dbdf1d7d474984597685387bf7071bbacadd12e' or manifest.get('evaluation_hits')!=941:raise ValueError('unverified T1 manifest')
        for name in ('T1.joblib','history.json.gz'):
            if sha(state/name)!=manifest['files'][name]:raise ValueError('artifact digest mismatch')
        hist=json.loads(gzip.decompress((state/'history.json.gz').read_bytes()))
        hist,coverage=advance(hist,date.fromisoformat(manifest['history_through']),live,today)
        models=joblib.load(state/'T1.joblib')
        if len(models)!=3:raise ValueError('invalid stage count')
    except (OSError,ValueError,TypeError,KeyError) as ex:error=str(ex)
    latest=[]
    for key,r in sch.items():
        try:
            cut=datetime.fromisoformat(f"{ds}T{r['deadline_jst']}:00+09:00");venue,rno=map(int,key.split('-'))
        except (KeyError,ValueError,TypeError):continue
        rev=cut.strftime('%H%M');path=dest/'predictions'/key/rev/'T1.json';record=read(path,{})
        now=datetime.now(JST);reason=error
        if not record and r.get('status')=='scheduled' and cut-timedelta(minutes=20)<=now<cut and models is not None:
            rec=records(root,key,rev);b,ent=entry(root,key,rec,now);preview=select_preview(rec,cut,now)
            if b and preview:
                try:
                    q=probabilities(models,field(b,venue,preview['preview'],hist,today.toordinal()))
                    at=datetime.now(JST);eat=datetime.fromisoformat(ent['fetched_at']);pat=datetime.fromisoformat(preview['fetched_at'])
                    if admissible(cut,at,pat,eat):
                        record=dict(key=key,model='T1',version=REGISTRY['T1'],status='saved',virtual_only=True,cutoff=cut.isoformat(),calculated_at=at.isoformat(),entry_fetched_at=eat.isoformat(),exhibition_fetched_at=pat.isoformat(),history_through=(today-timedelta(days=1)).isoformat(),state_digest=digest(manifest),source_sha=source_sha,input_digest=digest({'entry':ent,'exhibition':preview}),**summarize(q))
                        put(path,record,immutable=True)
                    else:reason='cutoff passed'
                except (ValueError,KeyError,TypeError) as ex:reason=str(ex)
            else:reason='predeadline entry/exhibition unavailable'
        latest.append({k:v for k,v in record.items() if k!='probabilities'} if record else dict(key=key,model='T1',cutoff=cut.isoformat(),status='pending' if now<cut else 'unavailable',reason=reason or 'waiting for observation window'))
    put(dest/'latest.json',dict(date=ds,version=VERSION,virtual_only=True,registry=REGISTRY,history_coverage=coverage,blocked_reason=error,source_sha=source_sha,races=sorted(latest,key=lambda x:(x['cutoff'],x['key']))))
    print(json.dumps(dict(date=ds,scheduled=len(sch),saved=sum(x['status']=='saved' for x in latest),blocked_reason=error,history_coverage=coverage),ensure_ascii=False))
    # Only score actual frozen forecasts, never recreate forecasts after cutoff.
    for daypath in (out/(today-timedelta(days=1)).isoformat(),dest):
        score(daypath,live/daypath.name)
def score(dest,root):
    if not dest.exists():return
    rows=[]
    sch=read(root/'schedule.json',{}).get('races',{})
    for path in dest.glob('predictions/*/*/*.json'):
        p=read(path,{});key=p.get('key');r=sch.get(key,{});raw=read(root/'results'/f'{key}.json',{})
        try:
            cut=datetime.fromisoformat(p['cutoff']);at=datetime.fromisoformat(p['calculated_at'])
            if not admissible(cut,at,datetime.fromisoformat(p['exhibition_fetched_at']),datetime.fromisoformat(p['entry_fetched_at'])):continue
            if cut!=datetime.fromisoformat(f"{root.name}T{r['deadline_jst']}:00+09:00") or datetime.fromisoformat(raw['fetched_at'])<cut:continue
            a=settle3t(p['trifecta'],raw);b=settle_trio(p['trio'],raw)
            if a is None or b is None:continue
            rows.append(dict(key=key,model=p['model'],trifecta=p['trifecta'],trio=p['trio'],trifecta_paid=a[0],trio_paid=b[0],trifecta_hit=a[1],trio_hit=b[1]))
        except (KeyError,ValueError,TypeError):continue
    def metrics(rr):
        n=len(rr);a=sum(x['trifecta_paid'] for x in rr);b=sum(x['trio_paid'] for x in rr)
        return dict(n=n,virtual_stake=200*n,paid=a+b,profit=a+b-200*n,trifecta_hits=sum(x['trifecta_hit'] for x in rr),trio_hits=sum(x['trio_hit'] for x in rr),roi=(a+b)/(2*n) if n else None)
    put(dest/'score.json',dict(date=dest.name,virtual_only=True,models={m:metrics([r for r in rows if r['model']==m]) for m in sorted({r['model'] for r in rows})},races=sorted(rows,key=lambda x:(x['key'],x['model']))))
if __name__=='__main__':
    s,l,o,source=sys.argv[1:];run(Path(s),Path(l),Path(o),source)
