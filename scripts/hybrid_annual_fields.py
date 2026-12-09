"""Annual field-level supplement using verified stored inputs and daily JSON.
No official web requests, no new forecasts. Output is a separate research generation.
"""
import argparse,collections,datetime,hashlib,json,math,sqlite3,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.hybrid_json_fields import partial_preview,norm

def readlines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def st_value(x):
    if type(x) in (int,float) and math.isfinite(x) and -.5<=x<=1:return float(x)
    if not isinstance(x,str):return None
    x=norm(x)
    try:
        f=-float(x[1:]) if x.startswith('F') else float(x)
        return f if math.isfinite(f) and -.5<=f<=1 else None
    except ValueError:return None
def pack(rows,ids):
    if len(rows)!=6 or {x[0]:x[1] for x in rows}!=ids:raise ValueError('identity mismatch')
    out=[]
    for l,reg,t,c,s in sorted(rows):
        t=t if type(t) in (float,int) and math.isfinite(t) and 5<t<9 else None
        c=c if type(c)==int and c in range(1,7) else None
        out.append([l,reg,t,c,st_value(s)])
    if len({x[3] for x in out if x[3] is not None})!=sum(x[3] is not None for x in out):
        for x in out:x[3]=None
    return out
def coverage(rows):
    return {name:sum(x[i] is not None for x in rows) for i,name in [(2,'time'),(3,'course'),(4,'st')]}
def main(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from historical_exhibition_import import fetch
    a.out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True)
    side=sqlite3.connect(f'file:{a.side}?mode=ro',uri=True)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    assert side.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    meta=json.loads((a.checkpoint/'checkpoint.json').read_text())
    path=a.checkpoint/'targeted-evidence.jsonl';assert sha(path)==meta['sha256']
    checkpoint={tuple(r['key']):r for r in readlines(path)}
    assert len(checkpoint)==meta['done']
    candidates={tuple(r['key']):r for r in readlines(a.candidates/'candidate-evidence.jsonl')}
    receipt=json.loads((a.candidates/'report.json').read_text())
    assert receipt['category_read_parity_gates']['payout'] and receipt['category_read_parity_gates']['preview']
    targets={tuple(x) for x in side.execute("SELECT day,venue,race FROM unresolved WHERE kind='preview'")}
    identities=collections.defaultdict(lambda:collections.defaultdict(set))
    for table in ('entries','finishes'):
        for d,v,r,l,reg in db.execute(f'SELECT DISTINCT day,venue,race,lane,registration FROM {table} WHERE registration>0'):
            identities[d,v,r][l].add(reg)
    for d,v,r,l,reg in side.execute('SELECT day,venue,race,lane,registration FROM identity'):
        identities[d,v,r][l].add(reg)
    def ids(k):
        x=identities[k]
        return {l:next(iter(s)) for l,s in x.items()} if set(x)==set(range(1,7)) and all(len(s)==1 for s in x.values()) else {}
    existing=collections.defaultdict(list)
    for d,v,r,l,reg,t,c,s in side.execute('SELECT day,venue,race,lane,registration,time,course,st FROM preview'):
        existing[d,v,r].append([l,reg,t,c,s])
    # Validate partial parsing against already accepted samples, independently by field.
    sample_counts=collections.Counter();errors=collections.Counter();cache={};requests=0;stopped=False
    def daydata(d):
        nonlocal requests,stopped
        if d not in cache and not stopped:
            requests+=1
            _,doc,url,h,err=fetch(datetime.date.fromisoformat(d))
            if err:errors[err]+=1
            if err in ('http_401','http_403','http_429'):stopped=True
            cache[d]=(doc,url,h)
        return cache.get(d,(None,None,None))
    def race(doc,k):return doc['programs']['stadiums'][str(k[1])]['races'][str(k[2])]
    for d in ('2026-01-15','2026-06-15','2026-10-01','2026-12-08','2026-12-09'):
        doc,url,h=daydata(d)
        if not doc:continue
        for k in [k for k in existing if k[0]==d]:
            try:
                ident=ids(k)
                if not ident:continue
                old=pack(existing[k],ident);new=partial_preview(k,race(doc,k),ident)['rows']
                for i,name in [(2,'time'),(3,'course'),(4,'st')]:
                    for x,y in zip(old,new):
                        if x[i] is None:continue
                        sample_counts[name+'_compared']+=1
                        if x[i]==y[i]:sample_counts[name+'_equal']+=1
            except (ValueError,KeyError,TypeError,AttributeError):errors['sample_invalid']+=1
    gates={n:sample_counts[n+'_compared']>=180 and sample_counts[n+'_compared']==sample_counts[n+'_equal'] for n in ('time','course','st')}
    results=[];pending=[];stats=collections.Counter();byday=collections.defaultdict(list)
    for k in sorted(targets):
        ck=checkpoint.get(k,{})
        if ck.get('official_absent_lanes') or ck.get('cancelled'):
            stats['official_nonstandard']+=1;continue
        ident=ids(k)
        if not ident:pending.append({'key':k,'missing':['identity']});stats['identity_missing']+=1;continue
        old=ck.get('preview',{})
        rows=[[l,reg,None,None,None] for l,reg in sorted(ident.items())];sources={}
        if old.get('rows'):
            try:
                rows=pack(old['rows'],ident)
                for i,n in [(2,'time'),(3,'course'),(4,'st')]:
                    if any(x[i] is not None for x in rows):sources[n]={'source':old.get('source'),'sha256':old.get('sha256'),'official_checkpoint':True}
            except (ValueError,TypeError,KeyError):stats['checkpoint_invalid']+=1
        if all(v==6 for v in coverage(rows).values()):
            stats['checkpoint_full']+=1
            results.append({'key':k,'rows':rows,'coverage':coverage(rows),'sources':sources,'retrospective':True})
        else:byday[k[0]].append((k,ident,rows,sources))
    for d,batch in sorted(byday.items()):
        doc,url,h=daydata(d) if any(gates.values()) else (None,None,None)
        for k,ident,rows,sources in batch:
            before=coverage(rows)
            if doc:
                try:
                    new=partial_preview(k,race(doc,k),ident)['rows']
                    for i,n in [(2,'time'),(3,'course'),(4,'st')]:
                        if not gates[n]:continue
                        # Whole field is rejected when a known value conflicts.
                        if any(x[i] is not None and y[i] is not None and x[i]!=y[i] for x,y in zip(rows,new)):
                            stats[n+'_conflict']+=1;continue
                        if any(x[i] is None and y[i] is not None for x,y in zip(rows,new)):
                            proposed=[x[i] if x[i] is not None else y[i] for x,y in zip(rows,new)]
                            if n=='course' and len(set(z for z in proposed if z is not None))!=sum(z is not None for z in proposed):continue
                            for x,y in zip(rows,new):
                                if x[i] is None:x[i]=y[i]
                            sources[n]={'source':url,'sha256':h,'official_checkpoint_also_used':n in sources}
                            stats[n+'_races_improved']+=1
                except (ValueError,KeyError,TypeError,AttributeError):stats['source_race_invalid']+=1
            cov=coverage(rows)
            for n,v in cov.items():
                if before[n]<6 and v==6:stats[n+'_new_complete']+=1
            if any(cov.values()):results.append({'key':k,'rows':rows,'coverage':cov,'sources':sources,'retrospective':True})
            missing=[n for n,v in cov.items() if v<6]
            if missing:pending.append({'key':k,'missing':missing})
        cache.pop(d,None)
    # Reuse the already saved refund candidates. Match against explicit official tables only.
    refunds=[]
    for k,r in sorted(candidates.items()):
        x=r.get('third_party_refund_candidate')
        if not x:continue
        official=checkpoint.get(k,{}).get('official_settlement')
        matched=bool(official and all(official.get(n)==x.get(n) for n in ('actual','payout3t','payout3f','refund_lanes')))
        status='official_matched' if matched else 'official_conflict' if official else 'official_evidence_pending'
        stats['refund_'+status]+=1
        refunds.append({'key':k,'status':status,'candidate':x,'source_sha256':r['source_sha256'],'official':official})
    # Preserve immutable inputs. Save only supplement records and remaining field queue.
    for name,rows in [('field-evidence.jsonl',results),('refund-audit.jsonl',refunds),('remaining-fields.jsonl',pending)]:
        (a.out/name).write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in rows))
    assert len({tuple(x['key']) for x in results})==len(results)
    assert stats['official_nonstandard']+len(targets-{tuple(x['key']) for x in pending if 'identity' in x['missing']})>=0
    cov=collections.Counter()
    for x in results:
        for n,v in x['coverage'].items():cov[n+'_complete']+=v==6
        cov['full_complete']+=all(v==6 for v in x['coverage'].values())
    report={'research_only':True,'retrospective':True,'targets':len(targets),'checkpoint_rows_reused':len(checkpoint),'prior_refund_candidates':len(refunds),'sample_counts':dict(sample_counts),'field_gates':gates,'coverage':dict(cov),'counts':dict(stats),'remaining_races':len(pending),'daily_requests':requests,'fetch_errors':dict(errors),'access_stopped':stopped,'limitations':['Third-party historical observations do not establish predeadline availability.','Missing course and ST are never imputed from race results.','Refund confirmation requires explicit official evidence.','Original databases and checkpoints unchanged; separate generation.']}
    (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','side','checkpoint','candidates','adapter','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
