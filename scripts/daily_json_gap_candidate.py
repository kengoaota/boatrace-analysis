"""Validate the public daily JSON feed against stored official B/K and pre-cutoff data.
Historical supplementation only: never substitute final JSON for live observations.
No official-site requests, no raw feed republishing, no overwrite of existing evidence.
"""
import argparse,collections,datetime,hashlib,json,math,re,sqlite3,time,unicodedata,urllib.request,urllib.error
from pathlib import Path

BASE='https://boatraceopenapi.github.io/api/v1'
STOP=False
def fetch(d):
    global STOP
    if STOP:raise RuntimeError('source access paused')
    url=f'{BASE}/{d[:4]}/{d.replace("-","")}.json'
    try:
        with urllib.request.urlopen(url,timeout=25) as f:
            if f.geturl()!=url:raise ValueError('unexpected redirect')
            raw=f.read(16*1024*1024+1)
        if len(raw)>16*1024*1024:raise ValueError('oversize')
        x=json.loads(raw)
        races={}
        for vs,v in x['programs']['stadiums'].items():
            for rs,r in v['races'].items():
                k=(d,int(vs),int(rs))
                if not (1<=k[1]<=24 and 1<=k[2]<=12 and r.get('date')==d and r.get('stadium_number')==k[1] and r.get('race_number')==k[2]):raise ValueError('race identity mismatch')
                if k in races:raise ValueError('duplicate race')
                races[k]=r
        if not races:raise ValueError('empty day')
        return races,hashlib.sha256(raw).hexdigest(),url,len(raw)
    except urllib.error.HTTPError as e:
        if e.code in (401,403,429):STOP=True
        raise
    finally:time.sleep(.5)
def six(obj):
    if not isinstance(obj,dict) or set(obj)!=set('123456'):raise ValueError('six lanes unavailable')
    rows={int(l):r for l,r in obj.items()}
    if any(not isinstance(r,dict) or r.get('entry_number')!=l for l,r in rows.items()):raise ValueError('lane identity')
    return rows
def number(x,low,high):
    if type(x) not in (int,float) or not math.isfinite(x) or not low<=x<=high:raise ValueError('invalid numeric value')
    return x
def card(r):
    rows=[]
    for l,x in sorted(six(r.get('racers')).items()):
        reg=x.get('number');g=x.get('rank_number_source')
        if type(reg)!=int or not 1000<=reg<=9999 or g not in ('A1','A2','B1','B2'):raise ValueError('entry identity/grade')
        rows.append((l,reg,g,*[number(x.get(k),0,hi) for k,hi in [('national_win_rate',10),('local_win_rate',10),('motor_top_2_percent',100),('boat_top_2_percent',100)]]))
    if len({x[1] for x in rows})!=6:raise ValueError('duplicate registration')
    return rows
def preview(r,ids,k):
    p=r.get('preview') or {}
    if (p.get('date'),p.get('stadium_number'),p.get('race_number'))!=k:raise ValueError('preview identity')
    rows=[]
    for l,x in sorted(six(p.get('racers')).items()):
        c=x.get('course_number')
        if type(c)!=int or not 1<=c<=6:raise ValueError('course unavailable')
        raw=x.get('start_timing_source');st=number(x.get('start_timing'),-.5,1)
        if not isinstance(raw,str) or not raw.strip():raise ValueError('ST source missing')
        rows.append((l,ids[l],number(x.get('exhibition_time'),5,10),c,raw))
    if len({x[3] for x in rows})!=6:raise ValueError('course duplicate')
    return rows
def payouts(r,k):
    q=r.get('result') or {}
    if (q.get('date'),q.get('stadium_number'),q.get('race_number'))!=k:raise ValueError('result identity')
    out={}
    for m,n in [('trifecta','3連単'),('trio','3連複')]:
        rows=q.get('payouts',{}).get(m)
        if not isinstance(rows,list) or len(rows)!=1:raise ValueError('nonstandard payout')
        x=rows[0];c=tuple(map(int,re.findall('[1-6]',str(x.get('combination')))));y=x.get('amount')
        if len(c)!=3 or len(set(c))!=3 or type(y)!=int or y<=0:raise ValueError('payout invalid')
        out[n]=(c if m=='trifecta' else tuple(sorted(c)),y)
    if tuple(sorted(out['3連単'][0]))!=out['3連複'][0]:raise ValueError('payout conflict')
    return out
def uniquely(rows):
    return {l:next(iter(v)) for l,v in rows.items()} if set(rows)==set(range(1,7)) and all(len(v)==1 for v in rows.values()) else {}
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True);side=sqlite3.connect(f'file:{a.side}?mode=ro',uri=True)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok' and side.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    cards=collections.defaultdict(lambda:collections.defaultdict(set));ids=collections.defaultdict(lambda:collections.defaultdict(set));pay=collections.defaultdict(lambda:collections.defaultdict(set));times=collections.defaultdict(list)
    for d,v,r,l,reg,g,n,loc,m,b in db.execute('SELECT DISTINCT day,venue,race,lane,registration,grade,national,local,motor_rate,boat_rate FROM entries'):
        if reg:
            cards[d,v,r][l].add((reg,g,n,loc,m,b));ids[d,v,r][l].add(reg)
    for d,v,r,l,reg in db.execute('SELECT DISTINCT day,venue,race,lane,registration FROM finishes'):
        if reg:ids[d,v,r][l].add(reg)
    for d,v,r,l,reg in side.execute('SELECT day,venue,race,lane,registration FROM identity'):
        if reg:ids[d,v,r][l].add(reg)
    for d,v,r,m,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE market IN ('3連単','３連単','3連複','３連複') AND yen>0"):
        m=unicodedata.normalize('NFKC',m)
        cs=tuple(map(int,re.findall('[1-6]',unicodedata.normalize('NFKC',str(c)))))
        if len(cs)==3 and len(set(cs))==3:pay[d,v,r][m].add((cs if m=='3連単' else tuple(sorted(cs)),y))
    for d,v,r,l,reg,t,c,st,src in side.execute('SELECT day,venue,race,lane,registration,time,course,st,source FROM preview'):
        # The side archive may share an upstream provider. Count live parity separately.
        times[d,v,r].append((l,reg,t,c,st,src))
    racekeys={tuple(x) for x in db.execute("SELECT day,venue,race FROM races WHERE day BETWEEN '2026-01-01' AND '2026-12-09'")}
    for d,v,r in side.execute('SELECT DISTINCT day,venue,race FROM identity'):racekeys.add((d,v,r))
    def full(k):
        x=uniquely(cards[k])
        return bool(x and all(z[1] in ('A1','A2','B1','B2') and all(type(t) in (int,float) and math.isfinite(t) for t in z[2:]) for z in x.values()))
    entry_targets={k for k in racekeys if not full(k)}
    preview_targets={tuple(x) for x in side.execute("SELECT day,venue,race FROM unresolved WHERE kind='preview'")}
    payout_targets={tuple(x[:3]) for x in json.loads(a.prior.read_text())['unresolved']}
    prev={}
    if a.checkpoint.exists():
        raw=a.checkpoint.read_bytes();meta=json.loads(a.checkpoint.with_name('checkpoint.json').read_text())
        assert hashlib.sha256(raw).hexdigest()==meta['sha256']
        for l in raw.splitlines():
            x=json.loads(l);prev[tuple(x['key'])]=x
        assert len(prev)==meta['done']
    entry_targets={k for k in entry_targets if not prev.get(k,{}).get('entry')}
    preview_targets={k for k in preview_targets if not (prev.get(k,{}).get('preview',{}).get('complete') or prev.get(k,{}).get('official_absent_lanes') or prev.get(k,{}).get('cancelled'))}
    payout_targets={k for k in payout_targets if not prev.get(k,{}).get('official_settlement')}
    counters=collections.Counter();errors=collections.Counter();cache={};fetch_count=0;total_bytes=0;start=time.monotonic()
    def load(d):
        nonlocal fetch_count,total_bytes
        if d not in cache:
            fetch_count+=1
            try:
                cache[d]=fetch(d);total_bytes+=cache[d][3]
            except (ValueError,KeyError,TypeError,OSError,RuntimeError) as e:
                errors['fetch:'+type(e).__name__+':'+str(e)[:100]]+=1;cache[d]=None
        return cache[d]
    for d in ('2026-01-15','2026-06-15','2026-10-01','2026-12-08','2026-12-09'):
        data=load(d)
        if not data:continue
        for k,r in data[0].items():
            known=uniquely(cards[k]);ident=uniquely(ids[k])
            if full(k):
                try:
                    row=card(r);expected=[(l,*v) for l,v in sorted(known.items())];counters['entry_compared']+=1
                    if row==expected:counters['entry_equal']+=1
                except (KeyError,TypeError,ValueError):counters['entry_invalid']+=1
            if all(len(pay[k][m])==1 for m in ('3連単','3連複')):
                try:
                    q=payouts(r,k);counters['payout_compared']+=1
                    if all(q[m]==next(iter(pay[k][m])) for m in q):counters['payout_equal']+=1
                except (KeyError,TypeError,ValueError):counters['payout_invalid']+=1
            old=times[k]
            if ident and len(old)==6:
                try:
                    if {l:x.get('number') for l,x in six(r.get('racers')).items()}!=ident:raise ValueError('registration mismatch')
                    q=preview(r,ident,k);counters['preview_compared']+=1
                    pvrows=r['preview']['racers']
                    equal=all(x[:3]==y[:3] and (y[3] is None or x[3]==y[3]) and (y[4] is None or pvrows[str(x[0])]['start_timing']==y[4]) for x,y in zip(q,sorted(old)))
                    if equal:counters['preview_equal']+=1
                    if all(x[-1]=='saved_predeadline_live' for x in old):
                        counters['live_preview_compared']+=1
                        if equal:counters['live_preview_equal']+=1
                except (KeyError,TypeError,ValueError):counters['preview_invalid']+=1
    def gate(k):
        n=counters[k+'_compared'];return n>=30 and counters[k+'_equal']==n
    gates={k:gate(k) for k in ('entry','preview','payout')}
    # Explicitly restricted to historical candidates. No third-party refund record
    # can masquerade as independently verified official settlement evidence.
    days=sorted({k[0] for k in entry_targets|preview_targets|payout_targets})
    recovered=collections.Counter();pending=collections.Counter();used=[]
    out=a.out/'candidate-evidence.jsonl'
    with out.open('w') as f:
        for d in days:
            if STOP:break
            targets={k for k in entry_targets|preview_targets|payout_targets if k[0]==d}
            if not any((gates['entry'] and k in entry_targets) or (gates['preview'] and k in preview_targets) or (gates['payout'] and k in payout_targets) for k in targets):continue
            data=load(d)
            if not data:continue
            rr,sha,url,_=data;used.append({'day':d,'source_sha256':sha})
            for k in sorted(targets):
                if not ((gates['entry'] and k in entry_targets) or (gates['preview'] and k in preview_targets) or (gates['payout'] and k in payout_targets)):continue
                if k not in rr:pending['race_missing']+=1;continue
                r=rr[k];ident=uniquely(ids[k]);row={'key':k,'source':url,'source_sha256':sha,'retrospective':True,'provider':'BoatraceOpenAPI','verified_live':False}
                try:
                    ci={l:x.get('number') for l,x in six(r.get('racers')).items()}
                    if not ident or ci!=ident:raise ValueError('registration identity not independently verified')
                    # Numeric entry differences must never invalidate a separately matched preview.
                    if gates['entry'] and k in entry_targets:
                        try:
                            c=card(r)
                            for lane,*vals in c:
                                for old in cards[k].get(lane,()):
                                    if any(x is not None and x!=y for x,y in zip(old,vals)):raise ValueError('known entry conflict')
                            row['entry_candidate']={'rows':c};recovered['entry']+=1
                        except (ValueError,KeyError,TypeError) as e:pending['entry:'+str(e)]+=1
                    if gates['preview'] and k in preview_targets:
                        try:row['preview_candidate']={'rows':preview(r,ident,k),'complete':True};recovered['preview']+=1
                        except (ValueError,KeyError,TypeError) as e:pending['preview:'+str(e)]+=1
                    if gates['payout'] and k in payout_targets:
                        try:
                            q=payouts(r,k)
                            if not all(len(pay[k][m])==1 and q[m]==next(iter(pay[k][m])) for m in q):raise ValueError('official payout mismatch')
                            result=r['result'];refund=result.get('refunds')
                            if not isinstance(refund,list) or any(type(l)!=int or not 1<=l<=6 for l in refund) or set(refund)&set(q['3連単'][0]):raise ValueError('invalid refund')
                            row['third_party_refund_candidate']={'actual':q['3連単'][0],'payout3t':q['3連単'][1],'payout3f':q['3連複'][1],'refund_lanes':refund};recovered['refund_candidate']+=1
                        except (KeyError,ValueError,TypeError) as e:pending['refund:'+str(e)]+=1
                    if any(x.endswith('_candidate') for x in row):f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                except (ValueError,TypeError,KeyError) as e:pending['identity:'+str(e)]+=1
            f.flush()
            cache.pop(d,None)
    report={'research_only':True,'retrospective':True,'source':BASE,'sample_counts':dict(counters),'category_read_parity_gates':gates,'checkpoint_rows_reused':len(prev),'target_counts':{'entry':len(entry_targets),'preview':len(preview_targets),'refund':len(payout_targets),'days':len(days)},'recovered_candidates':dict(recovered),'unresolved_reasons':dict(pending),'fetch_errors':dict(errors),'daily_requests':fetch_count,'response_bytes':total_bytes,'elapsed_seconds':time.monotonic()-start,'source_access_stopped':STOP,'source_digests':used,'production_cutover':False,'limitations':['Third-party data; not official confirmation. Historical final previews cannot prove pre-cutoff timing.','Refund candidates never feed official settlement without independent corroboration.','No raw JSON redistributed, no existing data overwritten.','Preview parity against archive may share upstream; live comparisons separately counted.','Only complete independently identity-matched missing rows proposed.']}
    (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='source_digests'},ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','side','prior','checkpoint','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
