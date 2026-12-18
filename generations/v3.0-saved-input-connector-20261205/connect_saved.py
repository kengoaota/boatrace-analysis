"""Research V3.0 fixed-rule connector for already saved B/K and timed odds."""
import argparse, hashlib, json, math, sys
from collections import defaultdict, deque, Counter
from datetime import date, datetime, timedelta
from itertools import combinations, permutations
from pathlib import Path
import numpy as np

C=list(combinations(range(1,7),3)); O=list(permutations(range(1,7),3))
KEY=lambda c:'-'.join(map(str,c))
I,J,K=np.array(O).T-1
G=np.eye(20)[[C.index(tuple(sorted(c))) for c in O]]
REPORT_SHA='7d4272aa337730fd835091763c87071d61915ca1a5e31d3f8bfaa8e4a1d8dcbf'
PARSER_SHA='fd28eb9677d066c3505701c2287289034558d3530821a5502187547f9b5df8c0'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def features(boats,venue,hist):
    if set(boats)!=set(range(1,7)): raise ValueError('six boats required')
    x=[]
    for a in range(1,7):
        rid,_,grade,n,l,m,h=boats[a]; hh=hist[venue,rid]; ln=len(hh); lane=(a-3.5)/2.5
        ss=[s for s,_ in hh if s is not None and 0<=s<=.6]
        x.append([*np.eye(6)[a-1],n-5,np.clip((l or n)-n,-3,3),(m-35)/15 if m else 0,(h-35)/15 if h else 0,(sum(ss)-len(ss)*.17)/(8+len(ss))*10,sum((2.1,3.1,3.25,3.5,4.0,4.55)[aa-1]-fin for _,(aa,fin) in hh)/(8+ln),grade=='A1',grade=='A2',grade=='B1',lane*(n-5),lane*((m-35)/15 if m else 0),(sum(fin<=3 for _,(_,fin) in hh)-.5*ln)/(8+ln),ln/20])
    return np.asarray(x,float)
def probs(x,w):
    s=np.exp(np.clip(x@np.asarray(w).T,-30,30)); p=s[:,0]/s[:,0].sum()
    return (p[I]*s[J,1]/(s[:,1].sum()-s[I,1])*s[K,2]/(s[:,2].sum()-s[I,2]-s[J,2]))@G
def history(raw,day,parser,check=None):
    hist=defaultdict(lambda:deque(maxlen=20)); d=date(2026,5,1); count=0
    while d<day:
        b,k=(raw/(p+d.strftime('%y%m%d')+'.lzh') for p in 'BK')
        if not b.is_file() or not k.is_file(): raise ValueError('missing prior B/K '+str(d))
        pp=parser.program(parser.text(b)); res=parser.results(parser.text(k)); pending=[]
        if not pp or not res: raise ValueError('empty prior B/K '+str(d))
        for (v,r),(lanes,pay,_) in sorted(res.items()):
            boats=pp.get((v,r),{})
            if parser.validate(boats,lanes,pay)!='分析対象': continue
            if check is not None and (d.strftime('%Y%m%d'),v,r) in check:
                np.testing.assert_allclose(features(boats,v,hist),check[d.strftime('%Y%m%d'),v,r],rtol=0,atol=1e-12); count+=1
            for a in range(1,7): pending.append(((v,boats[a][0]),(lanes[a][3],(a,lanes[a][1]))))
        for key,val in pending: hist[key].append(val)
        d+=timedelta(days=1)
    return hist,count
def infer(x,v,record,entry,report,now,replay):
    cut=datetime.fromisoformat(record['deadline']); f,t=(record['pages'][k] for k in ('odds3f','odds3t'))
    ts=[datetime.fromisoformat(p['fetched_at']) for p in (f,t)]
    et=datetime.fromisoformat(entry['fetched_at']); asof=max(ts+[et]) if replay else now
    try:
        source_slot=int(record.get('slot',record.get('timed_slot',10)))
    except (TypeError,ValueError):
        source_slot=10
    lower,upper=((420,540) if source_slot==8 else (540,720) if source_slot==10 else (0,0))
    # The input snapshot keeps the strict 7-9/9-12-minute window;
    # calculation itself may finish later as long as it is pre-cutoff.
    if not lower or not et<=asof<cut: raise ValueError('late entry/calculation')
    if record.get('publisher_skew_seconds')!=0 or not f.get('publisher_at') or f['publisher_at']!=t.get('publisher_at'): raise ValueError('unsynchronized odds')
    pub=datetime.fromisoformat(f['publisher_at'])
    for p,t0,keys in zip((f,t),ts,(C,O)):
        if p.get('status')!='saved' or not pub<=t0<=asof or not lower<=(cut-t0).total_seconds()<=upper: raise ValueError('outside source window')
        if set(p['odds'])!={KEY(c) for c in keys} or any(not isinstance(z,(int,float)) or isinstance(z,bool) or not math.isfinite(z) or z<=0 for z in p['odds'].values()): raise ValueError('incomplete odds')
    od=np.array([f['odds'][KEY(c)] for c in C]); market=1/od; market/=market.sum()
    p3=np.array([1/t['odds'][KEY(c)] for c in O])@G; p3/=p3.sum()
    w=report['weights']; base=probs(x,w['base']); local=probs(x,w['local_base'][str(v)])
    z=np.log(np.maximum(np.stack([base,local,market,p3],1),1e-12))@w['global_blend']; q=np.exp(z-z.max()); q/=q.sum()
    ratio=np.clip(np.stack([np.ones(20),np.log(od),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],1)@w['payout'],.35,1.5)
    ev=q*od*ratio; valid=(od>=1.1)&(od<=15)&(q>=.06); j=int(np.argmax(np.where(valid,ev,-1))) if valid.any() else int(q.argmax())
    return dict(model='quant-v3.0-fixed-rule',quality='replay_reference' if replay else 'research_reference',research_only=True,combination=KEY(C[j]),probability=float(q[j]),observed_odds=float(od[j]),expected_return=float(ev[j]),virtual_rule_pass=bool(valid[j] and ev[j]>=.9),input_available_at=asof.isoformat(),calculated_at=now.isoformat(),odds_fetched_at=[t0.isoformat() for t0 in ts],publisher_at=f['publisher_at'],cutoff=cut.isoformat())
def main():
    p=argparse.ArgumentParser(); p.add_argument('--raw',type=Path,required=True); p.add_argument('--live',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--parser',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--parity',type=Path); p.add_argument('--replay',action='store_true'); a=p.parse_args()
    if digest(a.report)!=REPORT_SHA or digest(a.parser)!=PARSER_SHA: raise ValueError('baseline hash mismatch')
    sys.path.insert(0,str(a.parser.parent)); import archives as parser
    if Path(parser.__file__).resolve()!=a.parser.resolve(): raise ValueError('wrong archive parser')
    day=date.fromisoformat(a.live.name); report=json.loads(a.report.read_text()); check=None
    if day<=date(2026,9,17): raise ValueError('within baseline evaluation')
    if a.parity:
        if digest(a.parity)!='4c71ab9374b1d5bc24417b083cbcef1bd77bda420e2bd300a73e2f5c8e035f28': raise ValueError('parity data hash mismatch')
        z=np.load(a.parity); check={(d,int(v),int(r)):x for d,v,r,x in zip(z['d'],z['v'],z['r'],z['X'])}
    hist,count=history(a.raw,day,parser,check)
    b=a.raw/('B'+day.strftime('%y%m%d')+'.lzh'); pp=parser.program(parser.text(b)); rows=[]; failures=Counter()
    for path in sorted((a.live/'timed').glob('*/*-10.json')):
        key=path.parent.name; v,r=map(int,key.split('-')); now=datetime.now().astimezone()
        try:
            rec=json.loads(path.read_text()); entry=json.loads((a.live/'archive_entries'/(key+'.json')).read_text()); boats=pp.get((v,r),{})
            if entry.get('status')!='saved' or entry.get('source_kind')!='official_B_program' or {str(i):[z[0],*z[2:]] for i,z in boats.items()}!=entry.get('archive_boats'): raise ValueError('entry mismatch')
            if not a.replay and entry.get('sha256')!=digest(b): raise ValueError('live B archive hash mismatch')
            row=infer(features(boats,v,hist),v,rec,entry,report,now,a.replay); rows.append(dict(key=key,**row))
        except (ValueError,KeyError,TypeError,FileNotFoundError) as e: failures[str(e)]+=1
    payload=dict(date=str(day),replay=a.replay,model='quant-v3.0-fixed-rule',feature_parity_rows=count,predictions=rows,excluded=dict(failures),production_eligible=False)
    with a.output.open('x') as f: json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in payload.items() if k!='predictions'}|{'predictions':len(rows),'virtual_rule_pass':sum(x['virtual_rule_pass'] for x in rows)},ensure_ascii=False))
if __name__=='__main__': main()
