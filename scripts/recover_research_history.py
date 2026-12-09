"""Previous-day historical-only exhibition/course recovery. Never populate live snapshots."""
import sys,json,hashlib,math
from pathlib import Path
from datetime import datetime,date,timedelta
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,parse_results,read,put
from model.preview_policy import select_preview
from model.runtime import JST
def recover_day(a,day):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from historical_exhibition_import import fetch,normalize
    today=datetime.now(JST).date();root=a.live/str(day)
    if day>today:raise ValueError('future day')
    sch=read(root/'schedule.json',{}).get('races',{})
    if not sch:raise ValueError('prior day schedule missing')
    if day==today and any(r.get('status') not in ('result_posted','cancelled','postponed') for r in sch.values()):raise ValueError('current day not fully closed')
    previous=read(a.out/str(day)/'history.json',{})
    target={};counts=defaultdict(Counter)
    for key,r in sch.items():
        v,n=map(int,key.split('-'));cut=datetime.fromisoformat(f"{day}T{r['deadline_jst']}:00+09:00")
        rr=records(root,key,cut.strftime('%H%M'));b,_=entry(root,key,rr,cut-timedelta(microseconds=1))
        preview=select_preview(rr,cut,cut-timedelta(microseconds=1));raw=read(root/'results'/f'{key}.json',{})
        counts[v]['scheduled']+=1
        if raw.get('status')=='cancelled':counts[v]['cancelled']+=1;continue
        if preview:counts[v]['live_exhibition']+=1
        if not b:counts[v]['entry_missing']+=1
        target[key]=(v,n,b,preview,raw)
    _,doc,url,sha,err=fetch(day)
    audit={'date':str(day),'source':url,'source_sha256':sha,'source_error':err,'research_only':True,'retrospective':True,'retrieved_at':datetime.now(JST).isoformat()}
    rows={};missing={}
    for key,(v,n,b,preview,raw) in target.items():
        rec={};why=[]
        try:
            if not doc:raise ValueError(err or 'source unavailable')
            race=doc['programs']['stadiums'][str(v)]['races'][str(n)]
            if not b:
                # For historical identity only: corroborate archive entries with independently saved official results.
                parsed=parse_results(raw)
                if not parsed:raise ValueError('entry_missing_and_official_identity_unavailable')
                if (race.get('date'),int(race['stadium_number']),int(race['race_number']))!=(str(day),v,n):raise ValueError('entry_race_identity')
                entries=race['racers']
                if set(entries)!=set('123456'):raise ValueError('entry_six_boats')
                ids={l:int(entries[str(l)]['number']) for l in range(1,7)}
                if any(int(entries[str(l)]['entry_number'])!=l or ids[l]!=parsed[l][0] for l in ids):raise ValueError('entry_registration_mismatch')
                b={l:(reg,) for l,reg in ids.items()}
                rec['historical_entry_identity']=[[l,reg] for l,reg in sorted(ids.items())]
                counts[v]['recovered_entry_identity']+=1
            if not preview:
                try:
                    ex=normalize(str(day),v,n,race)
                    if any(b[l][0]!=reg for l,reg,*_ in ex):raise ValueError('registration_mismatch')
                    rec['exhibition']=[list(x) for x in ex];counts[v]['recovered_exhibition']+=1
                except (KeyError,ValueError,TypeError,AttributeError) as e:why.append('exhibition:'+str(e))
            # Actual course comes only from RESULT section, not preview.
            parsed=parse_results(raw)
            if parsed:
                try:
                    rs=race['result'];assert (rs['date'],int(rs['stadium_number']),int(rs['race_number']))==(str(day),v,n)
                    racers=rs['racers'];assert set(racers)==set('123456')
                    actual=[]
                    for l in range(1,7):
                        x=racers[str(l)];reg=int(x['number']);f=int(x['place_number']);c=int(x['course_number'])
                        st=x.get('start_timing');st=float(st) if st is not None and 0<=float(st)<=.5 else None
                        if int(x['entry_number'])!=l or reg!=b[l][0] or (reg,f,st)!=parsed[l]:raise ValueError('official result mismatch')
                        actual.append([l,reg,f,c,st])
                    if sorted(x[3] for x in actual)!=list(range(1,7)):raise ValueError('actual course not a permutation')
                    rec['actual_result']=actual;counts[v]['verified_actual_course']+=1
                except (AssertionError,KeyError,ValueError,TypeError,AttributeError) as e:why.append('actual_course:'+str(e))
            else:counts[v]['nonstandard_or_missing_result']+=1
        except (KeyError,ValueError,TypeError,AttributeError) as e:why.append('source:'+str(e))
        if rec:rows[key]=rec
        if why:missing[key]=why
    audit.update(venues={str(v):dict(c) for v,c in counts.items()},recovered_exhibition=sum(c['recovered_exhibition'] for c in counts.values()),verified_actual_course=sum(c['verified_actual_course'] for c in counts.values()),missing=missing)
    # Preserve manually verified official absence evidence on reruns.
    confirmed={}
    for key,e in previous.get('verified_nonstandard_exhibition',{}).items():
        if key in target and not target[key][3] and len(rows.get(key,{}).get('exhibition',[]))!=6 and e.get('status')=='official_confirmed_absence' and e.get('retrospective') and e.get('eligible_six_boat_model') is False:
            confirmed[key]=e
            missing.pop(key,None)
    # Retain prior verified evidence when a source is unavailable or a new run is partial.
    for key,old in previous.get('races',{}).items():
        if key not in sch:continue
        current=rows.setdefault(key,{})
        for field,value in old.items():current.setdefault(field,value)
    audit['confirmed_exhibition_exclusions']=len(confirmed)
    audit['unresolved_exhibition_missing']=sum(any(r.startswith('exhibition:') or r.startswith('source:') for r in reasons) for reasons in missing.values())
    complete={key for key,(_,_,_,preview,_) in target.items() if preview or len(rows.get(key,{}).get('exhibition',[]))==6}
    cancelled=sum(c['cancelled'] for c in counts.values())
    confirmed={k:v for k,v in confirmed.items() if k not in complete}
    audit['confirmed_exhibition_exclusions']=len(confirmed)
    audit['exhibition_coverage']={'scheduled':len(sch),'complete_six_boat':len(complete),'official_absence':len(confirmed),'cancelled':cancelled,'unresolved':len(sch)-len(complete)-len(confirmed)-cancelled}
    audit['entry_identity_recovered']=sum('historical_entry_identity' in rec for rec in rows.values())
    audit['verified_actual_course']=sum('actual_result' in rec for rec in rows.values())
    if err and previous.get('source_sha256'):
        audit['retained_source_sha256']=previous['source_sha256']
        audit['source_sha256']=previous['source_sha256']
        audit['source_error']=err
    audit['unresolved_exhibition_missing']=audit['exhibition_coverage']['unresolved']
    put(a.out/str(day)/'history.json',dict(**audit,races=rows,verified_nonstandard_exhibition=confirmed))
    put(a.out/str(day)/'manifest.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='missing'},ensure_ascii=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('adapter','live','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start-date',type=date.fromisoformat)
    p.add_argument('--end-date',type=date.fromisoformat)
    p.add_argument('--recent-days',type=int,default=4)
    a=p.parse_args();today=datetime.now(JST).date()
    start=a.start_date or today-timedelta(days=a.recent_days)
    end=a.end_date or today-timedelta(days=1)
    if not start<=end<=today:raise ValueError('invalid recovery date range')
    day=start;failed=[]
    while day<=end:
        try:recover_day(a,day)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            failed.append({'date':str(day),'error':str(exc)})
        day+=timedelta(days=1)
    print(json.dumps({'failed_days':failed},ensure_ascii=False))
    if len(failed)==(end-start).days+1:raise SystemExit(1)
