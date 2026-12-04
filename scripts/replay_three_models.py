"""Three-model replay, research only. V1 preserved, V3 weights fixed.
V3 requires both full markets with same observation time; missing data is not filled.
V0.3 actual stored formal records are reported separately.
"""
import argparse,csv,json,gzip,math
from collections import defaultdict,deque,Counter
from datetime import date,datetime,timedelta
from pathlib import Path
import numpy as np
from model.archives import program,results,text,validate
from model.venue_research import Research,COMBOS
from model.adaptive_portfolio import Config,Selector,candidates
from model.runtime import features,probabilities,KEYS,ORDERS,GROUP,boat_data,winning
from scripts.replay_adaptive_portfolio import quotes
START=date(2026,1,1); END=date(2026,12,4)
V3START=date(2026,8,18); EVAL=date(2026,10,1)
TKEYS=['-'.join(map(str,x)) for x in ORDERS]
def read(p):return json.loads(p.read_text())
def complete(d,keys):
    if set(d)!=set(keys):return None
    try:a=np.array([float(d[k]) for k in keys])
    except (ValueError,TypeError):return None
    return a if np.isfinite(a).all() and (a>0).all() else None
def qfrom(a,b):
    market=1/a;market/=market.sum()
    p3=(1/b)@GROUP;p3/=p3.sum()
    return market,p3
def archive_pair(root,d,cutoffs):
    """Exact paired timestamps in independent source. Enforce official scheduled cutoff."""
    data={}
    for typ,pre,keys in [('od1','3連複_',KEYS),('od3','3連単_',TKEYS)]:
        path=root/typ/str(d.year)/f'{d.month:02}'/f'{d.day:02}.csv'
        if not path.is_file():continue
        with path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                try:
                    v=int(row['レース場']);r=int(row['レース回'].rstrip('R'));t=datetime.fromisoformat(row['取得日時']);c=datetime.fromisoformat(str(d)+'T'+row['締切時刻']+':00+09:00')
                    if row['レースコード']!=d.strftime('%Y%m%d')+f'{v:02}{r:02}' or row['レース日']!=str(d) or cutoffs.get((v,r))!=row['締切時刻']:continue
                    gap=(c-t).total_seconds()
                    if not 540<=gap<=720:continue
                    a=complete({k[len(pre):].replace('=','-'):x for k,x in row.items() if k.startswith(pre)},keys)
                    if a is None:continue
                except (ValueError,TypeError,KeyError):continue
                data.setdefault((v,r,t),{})[typ]=(a,gap)
    out={}
    for (v,r,t),z in data.items():
        if set(z)!={'od1','od3'}:continue
        a,g=z['od1'];b,_=z['od3'];k=v,r
        if k not in out or abs(g-600)<abs(out[k][2]-600):out[k]=(a,b,g,t)
    return out
def cutoff_map(src):
    import re
    from model.archives import DIGITS
    v=0;out={}
    for line in src.splitlines():
        m=re.match(r'^(\d{2})BBGN',line)
        if m:v=int(m[1]);continue
        m=re.match(r'^(\d{1,2})R\b.*締切予定(\d\d:\d\d)',line.translate(DIGITS).strip())
        if m:out[v,int(m[1])]=m[2]
    return out
def live_inputs(root,d):
    folder=root/str(d)
    f=folder/'predictions_latest.json'
    if not f.exists():return {},{},{}
    sched={(x['venue'],x['race']):x for x in read(f)['races']}
    out={}; old={}; entries={}
    for path in sorted((folder/'archive_entries').glob('*.json')):
        v,r=map(int,path.stem.split('-'));s=sched.get((v,r),{})
        if not s.get('deadline_jst'):continue
        c=datetime.fromisoformat(str(d)+'T'+s['deadline_jst']+':00+09:00')
        e=read(path);boats=boat_data(e)
        if not boats or datetime.fromisoformat(e['fetched_at'])>=c:continue
        entries[v,r]=boats
        for p in sorted((folder/'timed'/path.stem).glob('*.json')):
            z=read(p);slot=z.get('slot')
            if slot not in (10,15,20):continue
            if datetime.fromisoformat(z['deadline'])!=c:continue
            f=z.get('pages',{}).get('odds3f',{});t=z.get('pages',{}).get('odds3t',{})
            if f.get('status')!='saved':continue
            ft=datetime.fromisoformat(f['fetched_at']);g=(c-ft).total_seconds()
            lo,hi={10:(540,720),15:(780,1020),20:(1080,1320)}[slot]
            a=complete(f.get('odds',{}),KEYS)
            if a is None or not lo<=g<=hi or datetime.fromisoformat(e['fetched_at'])>ft:continue
            old.setdefault((v,r),{})['odds'+str(slot)]=a
            if slot!=10 or t.get('status')!='saved':continue
            tt=datetime.fromisoformat(t['fetched_at']);b=complete(t.get('odds',{}),TKEYS)
            if b is None or not lo<=(c-tt).total_seconds()<=hi or f.get('publisher_at')!=t.get('publisher_at') or not f.get('publisher_at'):continue
            if datetime.fromisoformat(f['publisher_at'])>min(ft,tt):continue
            out[v,r]=(a,b,g,max(ft,tt))
    return entries,out,old
def v3_candidates(boats,v,h,pair,w):
    x=features(boats,v,h)[0]
    base=probabilities(x,np.array(w['base']));local=probabilities(x,np.array(w['local_base'][str(v)]))
    a,b,_,_=pair;market,p3=qfrom(a,b)
    f=np.log(np.maximum(np.stack([base,local,market,p3],1),1e-12))
    def soft(z):
        z=np.exp(z-z.max());return z/z.sum()
    qs={'base':base,'global':soft(f@np.array(w['global_blend'])),'venue_shrink':soft(f@np.array(w['local_blends'][str(v)]))}
    ratio=np.clip(np.stack([np.ones(20),np.log(a),np.log(np.maximum(p3,1e-12)/np.maximum(market,1e-12))],1)@np.array(w['payout']),.35,1.5)
    picks={}
    for name,q in qs.items():
        for cap in (8,15,30):
            for ev in (.9,1.,1.1,1.2):
                z=np.where((a>=1.1)&(a<=cap)&(q>=.06),q*a*ratio,-1)
                j=int(z.argmax())
                picks[f'{name}:{cap}:{ev}']=j if z[j]>=ev else -1
    return picks
def calc(rows):
    n=len(rows);stake=sum(x[0] for x in rows);paid=sum(x[1] for x in rows);hits=sum(x[2] for x in rows)
    return {'races':n,'hits':hits,'stake_units':stake,'return_units':paid,'roi':paid/stake if stake else None,'hit_rate':hits/n if n else None,'profit_units':paid-stake}
def run(raw,odds,public,live,weights):
    state=Research();selector=Selector(Config());hist=defaultdict(lambda:deque(maxlen=20));qh=defaultdict(list);chosen={};score=defaultdict(list);cov=Counter();missing=[]
    for i in range((END-START).days+1):
        d=START+timedelta(days=i);bp=raw/str(d)/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
        lb,lp,lo=live_inputs(live,d)
        if bp.exists() and kp.exists():
            src=text(bp);pp=program(src);outcomes=results(text(kp));entries={(v,r):{k:(x[0],*x[2:]) for k,x in b.items()} for (v,r),b in pp.items() if set(b)==set(range(1,7))}
            proxy=quotes(odds,d,src);pairs=archive_pair(public,d,cutoff_map(src))
            if lp:pairs.update(lp)
            if lo:
                for k,o in lo.items():proxy.setdefault(k,{}).update(o)
        elif d==END and lb:
            entries=lb;outcomes={};proxy=lo;pairs=lp
        else:
            missing.append(str(d));continue
        plan=selector.begin(d)
        if d>=V3START and (d-V3START).days%7==0:
            chosen={}
            for v in range(1,25):
                opts=[]
                # Q history is (day, all candidate payouts). Only prior days.
                past=[x for dd,x in qh[v] if max(date(2026,8,8),d-timedelta(days=28))<=dd<d]
                keys=set(k for x in past for k in x)
                for k in keys:
                    ret=[x[k] for x in past if k in x]
                    if len(ret)>=25:
                        s=(100*(sum(ret)-max(ret))+75*35)/(len(ret)+35)
                        if s>=100:opts.append((s,k,len(ret)))
                if opts:chosen[v]=max(opts)[1]
        ee=[(v,r,b) for (v,r),b in sorted(entries.items())]
        if not ee:selector.settle(d,[]);continue
        forecast=state.predict(ee,d,details=True);Q=forecast[2];rows=[];pending=[];hp=[]
        for i,(v,r,b) in enumerate(ee):
            # All probabilities and rules computed before reading this race's result.
            o=proxy.get((v,r),{});picks=candidates(base=Q[i,0],venue=Q[i,1],recent=Q[i,3],**o)
            pair=pairs.get((v,r));qp=v3_candidates(b,v,hist,pair,weights) if pair is not None and d>=date(2026,8,8) else {}
            if qp:cov['paired_quote_races_'+('dec04' if d==END else 'history')]+=1
            lanes,pay,_=outcomes.get((v,r),({}, {},''))
            p=pay.get('３連複',{})
            normal=(set(lanes)==set(b) and all(lanes[t][0]==b[t][0] for t in b) and {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7)) and len(p)==1 and next(iter(p)) in COMBOS and next(iter(p.values()))>=70)
            if normal:y=COMBOS.index(next(iter(p)));payment=next(iter(p.values()))/100
            elif d==END:
                f=live/str(d)/'results'/f'{v:02}-{r:02}.json'
                if not f.exists():continue
                z=read(f);match=winning(z)
                if z.get('status')!='confirmed' or not match or match[0] not in KEYS or match[1]<70:continue
                # Explicit refund or non-normal finish is excluded rather than assumed.
                finish=next((t for t in z.get('tables',[]) if t and t[0][:2]==['着','枠']),[])
                if len(finish)!=7 or {str(x[0]).translate(str.maketrans('１２３４５６','123456')) for x in finish[1:]}!=set('123456'):continue
                if any(t and t[0]==['返還'] and any(str(c).strip() for row in t[1:] for c in row) for t in z.get('tables',[])):continue
                y=KEYS.index(match[0]);payment=match[1]/100
            else:continue
            rows.append((v,r,picks,y,payment))
            period='dec04' if d==END else 'oct_dec03' if d>=EVAL else 'aug_sep' if V3START<=d<=date(2026,9,17) else None
            if period:
                if v in plan:
                    m,w=plan[v]
                    if m in picks and w>0:
                        hit=int(picks[m]==y);item=(w/12,w/12*payment*hit,hit)
                        for k in ('all',str(v)):score[period,'V1',k].append(item)
                        if pair is not None:
                            for k in ('all',str(v)):score[period,'V1_paired_quote',k].append((1.,payment*hit,hit))
                if qp and v in chosen and qp.get(chosen[v],-1)>=0:
                    hit=int(qp[chosen[v]]==y)
                    for k in ('all',str(v)):score[period,'V3',k].append((1.,payment*hit,hit))
                if qp:
                    cov['settled_paired_'+period]+=1
            if qp:pending.append((v,{k:payment*(j==y) for k,j in qp.items() if j>=0}))
            if normal and d>=date(2026,5,1):
                # V3 original history only includes all-seven-market verified races.
                from model.archives import MARKETS
                bb={k:(x[0],'',*x[1:]) for k,x in b.items()}
                if validate(bb,lanes,pay)=='分析対象':
                    for t in b:hp.append(((v,b[t][0]),(t,lanes[t][1],lanes[t][2],lanes[t][3])))
        selector.settle(d,rows)
        if outcomes:state.learn(d,ee,forecast,outcomes)
        for v,x in pending:qh[v].append((d,x))
        for k,x in hp:hist[k].append(x)
        if d==END:dec04={'v1_active':{str(k):list(x) for k,x in plan.items()},'v3_active':chosen,'normal_or_confirmed':len(rows),'live_pairs':len(lp),'live_entries':len(lb)}
    result={}
    for period in ('aug_sep','oct_dec03','dec04'):
        result[period]={m:{k:calc(score[period,m,k]) for k in ['all']+[str(v) for v in range(1,25)]} for m in ('V1','V1_paired_quote','V3')}
    return {'results':result,'coverage':dict(cov),'missing_days':missing,'dec04':dec04,'notes':['V1 native hypothetical weighted units; V3 flat unit','V3 frozen V3.0 weights and original seven-day review rule; exact paired quote subset, no filled missing values','V1 uses archived proxy 20/15/10 and live exact observations when present','v0.3 formal 8-minute scored separately from 10-minute research','Historical replay is retrospective, not proof of live predictions or future profitability']}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','odds','public','live','weights','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();j=run(a.raw,a.odds,a.public,a.live,read(a.weights)['weights'])
    a.output.write_text(json.dumps(j,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'coverage':j['coverage'],'dec04':j['dec04'],'totals':{p:{m:x['all'] for m,x in v.items()} for p,v in j['results'].items()}},ensure_ascii=False))
