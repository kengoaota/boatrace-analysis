"""Three-model replay, research only. V1 preserved, V3 weights fixed.
V3 requires both full markets with same observation time; missing data is not filled.
V0.3 actual stored formal records are reported separately.
"""
import argparse,csv,json,gzip,math,html,io,zipfile
from collections import defaultdict,deque,Counter
from datetime import date,datetime,timedelta
from pathlib import Path
import numpy as np
from model.archives import program,results,text,validate,VENUES
from model.venue_research import Research,COMBOS
from model.adaptive_portfolio import Config,Selector,candidates
from model.runtime import features,probabilities,KEYS,ORDERS,GROUP,boat_data,winning,assets,normalization,choose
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
def v3_candidates(boats,v,h,pair,w,details=None):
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
                rule=f'{name}:{cap}:{ev}'
                picks[rule]=j if z[j]>=ev else -1
                if details is not None:
                    valid=(a>=1.1)&(a<=cap)&(q>=.06)
                    ref=j if valid.any() else int(q.argmax())
                    details[rule]=dict(combination=KEYS[ref],
                        probability=float(q[ref]),observed_odds=float(a[ref]),
                        expected_return=float(q[ref]*a[ref]*ratio[ref]),
                        eligible=bool(valid[ref]),passed=bool(picks[rule]>=0),
                        reference_only=bool(picks[rule]<0))
    return picks
def calc(rows):
    n=len(rows);stake=sum(x[0] for x in rows);paid=sum(x[1] for x in rows);hits=sum(x[2] for x in rows)
    return {'races':n,'hits':hits,'stake_units':stake,'return_units':paid,'roi':paid/stake if stake else None,'hit_rate':hits/n if n else None,'profit_units':paid-stake}
def format_model(candidate,decision,y,payment,stake=None):
    candidate=KEYS[candidate] if isinstance(candidate,(int,np.integer)) and candidate>=0 else candidate if isinstance(candidate,str) else ''
    if decision=='対象' and y is not None and candidate:
        paid=round(payment*100) if candidate==y else 0
        return [candidate,decision,'○' if candidate==y else '×',100,paid,paid]
    return [candidate,decision,'対象外',0,0,None] if decision=='見送り' else [candidate,decision,'未評価',None,None,None]
def old_ticket(boats,v,h,pair):
    w,co,rules,_=assets();rule=rules.get(v,{}).get('mixed')
    if not rule:return None,'見送り'
    if pair is None:return None,'オッズ不足'
    if rule['type']!='base':return None,'展示・気象不足'
    a,b,g,_=pair;market,p3=qfrom(a,b)
    original=probabilities(features(boats,v,h)[0],w['odds_base_global'])
    beta=co['global_weights']['base'] if rule['kind']=='global' else co['venue'][str(v)]['base']
    q=normalization(np.log(np.maximum(np.column_stack((original,market,p3)),1e-12))@np.array(beta))
    x=np.column_stack([np.ones(20),np.log(a),np.full(20,g/600),np.log(market/p3)])
    ratio=np.clip(x@np.array(co['global_payout'] if rule['adj']=='global' else co['venue'][str(v)]['payout']),.25,1.5)
    z=choose(q,a,ratio,rule)
    return z.get('combination'), {'buy':'対象','skip':'見送り','hold':'保留'}[z['decision']]
def run(raw,odds,public,live,weights,candidate_ledger=None):
    state=Research();selector=Selector(Config());hist=defaultdict(lambda:deque(maxlen=20));qh=defaultdict(list);chosen={};score=defaultdict(list);cov=Counter();missing=[];ledger=[]; formal={}
    formal_file=live/str(END)/'backtest_day.json'
    if formal_file.exists():formal={(x['venue'],x['race']):x['experts']['fixed'] for x in read(formal_file)['races'] if x['slot']==8 and x['feature_policy']=='v0.3-direction-neutral-v1'}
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
        day_seen=set()
        for i,(v,r,b) in enumerate(ee):
            # All probabilities and rules computed before reading this race's result.
            o=proxy.get((v,r),{});picks=candidates(base=Q[i,0],venue=Q[i,1],recent=Q[i,3],**o)
            pair=pairs.get((v,r))
            detail={} if candidate_ledger is not None else None
            qp=v3_candidates(b,v,hist,pair,weights,detail) if pair is not None and d>=date(2026,8,8) else {}
            record=None
            if candidate_ledger is not None:
                status="computed" if qp else "weights_not_available_as_of_date" if d<date(2026,8,8) else "paired_pre_cutoff_odds_missing"
                record=dict(date=str(d),venue=v,race=r,market="3f",
                    model="quant-v3.0-weekly-venue",provenance="retrospective_archive_replay",
                    evaluation_phase="pre_fit_or_calibration" if d<date(2026,8,8) else "selection" if d<V3START else "historical_evaluation",
                    status=status,odds_observed_at=pair[3].isoformat() if pair else None,
                    seconds_before_cutoff=float(pair[2]) if pair else None,
                    odds_source=("saved_live_pair" if (v,r) in lp else "archived_paired_timestamp") if pair else None,
                    candidates=detail,settlement="unavailable",winner=None,payout=None,
                    weekly_selected_rule=chosen.get(v))
                candidate_ledger.append(record)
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
            day_seen.add((v,r));result_key=KEYS[y]
            if record is not None:
                record.update(settlement="settled",winner=result_key,payout=round(payment*100))
                for rule,item in record["candidates"].items():
                    item.update(hit=int(item["combination"]==result_key),
                        virtual_stake=100 if item["passed"] else 0,
                        virtual_paid=round(payment*100) if item["passed"] and item["combination"]==result_key else 0)
                    assert (item["combination"]==KEYS[qp[rule]]) if item["passed"] else qp[rule]==-1
            if d==END:
                ff=formal.get((v,r))
                if ff:
                    prev=format_model(ff.get('combination'),{'buy':'対象','skip':'見送り','hold':'保留'}.get(ff['decision'],'保留'),result_key,payment)
                    if ff['decision']=='buy':
                        prev[2:]=['○' if ff['hit'] else '×',ff['stake'],ff['return'],100*ff['return']/ff['stake']]
                else:prev=format_model(None,'正式予測未記録',result_key,payment)
                provenance='事前保存8分'
            elif d<V3START:
                prev=format_model(None,'学習期間・評価外',result_key,payment);provenance='評価外'
            else:
                k,dec=old_ticket(b,v,hist,pair)
                prev=format_model(k,dec,result_key,payment);provenance='10分前参考再現・baseのみ'
            m,w=plan.get(v,(None,0))
            v1=format_model(picks.get(m) if m else picks.get('BASE'),'対象' if m in picks and w>0 else '保留' if m else '見送り',result_key,payment)
            if d<V3START:q3=format_model(None,'学習期間・評価外',result_key,payment)
            elif not qp:q3=format_model(None,'オッズ不足',result_key,payment)
            elif v not in chosen:q3=format_model(qp.get('global:15:0.9'),'見送り',result_key,payment)
            else:
                j=qp.get(chosen[v],-1)
                q3=format_model(j,'対象' if j>=0 else '見送り',result_key,payment)
            ledger.append([str(d),v,r,result_key,provenance,prev,v1,q3])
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
        extra=set(entries)|set(outcomes)
        if d==END:
            extra|={(int(p.stem.split('-')[0]),int(p.stem.split('-')[1])) for p in (live/str(d)/'results').glob('*.json')}
        for v,r in sorted(extra-day_seen):
            payout=outcomes.get((v,r),({}, {},''))[1].get('３連複',{})
            res=' / '.join('-'.join(map(str,k)) for k in sorted(payout))
            if d==END:
                f=live/str(d)/'results'/f'{v:02}-{r:02}.json'
                if f.exists():
                    match=winning(read(f));res=match[0] if match else res
            z=format_model(None,'例外・照合不足',None,0)
            ledger.append([str(d),v,r,res,'評価対象外',z,z.copy(),z.copy()])
        selector.settle(d,rows)
        if outcomes:state.learn(d,ee,forecast,outcomes)
        for v,x in pending:qh[v].append((d,x))
        for k,x in hp:hist[k].append(x)
        if d==END:dec04={'v1_active':{str(k):list(x) for k,x in plan.items()},'v3_active':chosen,'normal_or_confirmed':len(rows),'live_pairs':len(lp),'live_entries':len(lb)}
    result={}
    for period in ('aug_sep','oct_dec03','dec04'):
        result[period]={m:{k:calc(score[period,m,k]) for k in ['all']+[str(v) for v in range(1,25)]} for m in ('V1','V1_paired_quote','V3')}
    return {'ledger':ledger,'results':result,'coverage':dict(cov),'missing_days':missing,'dec04':dec04,'notes':['V1 native hypothetical weighted units; V3 flat unit','V3 frozen V3.0 weights and original seven-day review rule; exact paired quote subset, no filled missing values','V1 uses archived proxy 20/15/10 and live exact observations when present','v0.3 formal 8-minute scored separately from 10-minute research','Historical replay is retrospective, not proof of live predictions or future profitability']}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','odds','public','live','weights','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--candidate-ledger',type=Path)
    a=p.parse_args()
    records=[] if a.candidate_ledger else None
    j=run(a.raw,a.odds,a.public,a.live,read(a.weights)['weights'],records)
    if records is not None:
        import hashlib
        expected={f'{name}:{cap}:{ev}' for name in ('base','global','venue_shrink') for cap in (8,15,30) for ev in (.9,1.,1.1,1.2)}
        assert len(records)==len({(r["date"],r["venue"],r["race"]) for r in records})
        for r in records:
            assert set(r["candidates"])==(expected if r["status"]=="computed" else set())
            for x in r["candidates"].values():
                assert x["combination"] in KEYS
                assert x["reference_only"] != x["passed"]
        with a.candidate_ledger.open("wb") as dest:
            with gzip.GzipFile(filename="",fileobj=dest,mode="wb",mtime=0) as gz:
                with io.TextIOWrapper(gz,encoding="utf-8",newline="\n") as out:
                    for r in records:out.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
        counts=Counter(r["status"] for r in records)
        report=dict(research_only=True,model="quant-v3.0-weekly-venue",market="3f",
            first=str(START),last=str(END),rows=len(records),rules_per_computed_race=36,
            coverage=dict(counts),candidate_count=sum(len(r["candidates"]) for r in records),
            settled_computed=sum(r["status"]=="computed" and r["settlement"]=="settled" for r in records),
            phase_coverage=dict(Counter(r["evaluation_phase"] for r in records if r["status"]=="computed")),
            weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            ledger_sha256=hashlib.sha256(a.candidate_ledger.read_bytes()).hexdigest(),
            limitations=["Retrospective frozen V3 weights, not prospective saved forecasts.",
                "Before 2026-08-08 no valid frozen weights; no backdated candidates.",
                "Only complete paired pre-cutoff odds and complete entries are scored; missingness remains explicit.",
                "Reference-only choices are not eligible selections. Selection-period results are not independent validation.",
                "No change to live models or weekly adoption policy."])
        a.candidate_ledger.with_name("annual_weekly_candidate_coverage.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(json.dumps(report,ensure_ascii=False))
    ledger=sorted(j.pop('ledger'),key=lambda x:x[:3])
    assert len(ledger)==len({tuple(x[:3]) for x in ledger})
    labels=['v0.3','V1.0','クオンツV3.0']
    def agg(rows):
        result={}
        for i,name in enumerate(labels):
            xs=[r[5+i] for r in rows];bets=[x for x in xs if x[3] is not None and x[3]>0]
            stake=sum(x[3] for x in bets);paid=sum(x[4] for x in bets)
            result[name]={'bets':len(bets),'hits':sum(x[2]=='○' for x in bets),'stake':stake,'return':paid,'profit':paid-stake,'roi_percent':100*paid/stake if stake else None,'skips':sum(x[1]=='見送り' for x in xs),'unavailable':sum(x[3] is None for x in xs)}
        return result
    j['annual_flat']={'rows':len(ledger),'all':agg(ledger),'monthly':{mo:agg([r for r in ledger if r[0][:7]==mo]) for mo in sorted({r[0][:7] for r in ledger})},'venue':{VENUES[v-1]:agg([r for r in ledger if r[1]==v]) for v in range(1,25)},'dec04':agg([r for r in ledger if r[0]==str(END)])}
    j['annual_flat']['warning']='v0.3 historical base-family reference at 10 minutes only, actual formal 8-minute records on Dec 4; full-family and pretraining unavailable. V1 flat stakes replace native weighting for presentation only. V3 frozen trained coefficients, not pre-Aug18 forecast. No common coverage claim.'
    headers=['営業日','会場・R','結果出目']+[n+'予測・判定' for n in labels]+[n+f for n in labels for f in ('投資額','回収額','回収率(%)')]+['v0.3出典']
    def cells(row):
        day,v,r,y,src,*xs=row
        return [day,VENUES[v-1]+str(r)+'R',y or '未確認']+[' '.join(str(t) for t in x[:3] if t) for x in xs]+[t if t is not None else '—' for x in xs for t in x[3:]]+[src]
    buf=io.StringIO(newline='');wr=csv.writer(buf);wr.writerow(headers);wr.writerows(map(cells,ledger))
    out=a.output.parent
    (out/'annual_race_ledger.csv.gz').write_bytes(gzip.compress(buf.getvalue().encode('utf-8-sig'),mtime=0))
    with zipfile.ZipFile(out/'annual_race_report.zip','w',compression=zipfile.ZIP_DEFLATED) as zip:
        zip.writestr('annual_race_ledger.csv',buf.getvalue().encode('utf-8-sig'))
        for mo in sorted({r[0][:7] for r in ledger}):
            h=['<!doctype html><meta charset="utf-8"><title>'+mo+' バックテスト</title><style>body{font:14px sans-serif;margin:16px}table{border-collapse:collapse;white-space:nowrap}th,td{border:1px solid #ddd;padding:5px}th{position:sticky;top:0;background:#eee}td:nth-child(3){font-weight:bold}td:nth-child(n+7){text-align:right}</style><h1>'+mo+' バックテスト明細</h1><p>1点100円仮想集計。未評価は—。v0.3の歴史再現はbaseのみ、12/4は8分前正式記録。</p><table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>']
            for row in ledger:
                if row[0][:7]==mo:h.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in cells(row))+'</tr>')
            h.append('</tbody></table>')
            zip.writestr(mo+'.html',''.join(h).encode())
        zip.writestr('summary.json',json.dumps(j['annual_flat'],ensure_ascii=False,indent=2).encode())
    a.output.write_text(json.dumps(j,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'coverage':j['coverage'],'dec04':j['dec04'],'totals':{p:{m:x['all'] for m,x in v.items()} for p,v in j['results'].items()}},ensure_ascii=False))
