"""Previous-day historical-only exhibition/course recovery. Never populate live snapshots."""
import sys,json,hashlib,math
from pathlib import Path
from datetime import datetime,date,timedelta
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,parse_results,read,put
from model.preview_policy import select_preview
from model.runtime import JST
def main(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from historical_exhibition_import import fetch,normalize
    day=a.day
    if day>=datetime.now(JST).date():raise ValueError('recovery requires a completed date')
    root=a.live/str(day)
    sch=read(root/'schedule.json',{}).get('races',{})
    if not sch:raise ValueError('prior day schedule missing')
    target={};counts=defaultdict(Counter)
    for key,r in sch.items():
        v,n=map(int,key.split('-'));cut=datetime.fromisoformat(f"{day}T{r['deadline_jst']}:00+09:00")
        rr=records(root,key,cut.strftime('%H%M'));b,_=entry(root,key,rr,cut-timedelta(microseconds=1))
        preview=select_preview(rr,cut,cut-timedelta(microseconds=1));raw=read(root/'results'/f'{key}.json',{})
        counts[v]['scheduled']+=1
        if raw.get('status')=='cancelled':counts[v]['cancelled']+=1;continue
        if preview:counts[v]['live_exhibition']+=1
        if not b:counts[v]['entry_missing']+=1;continue
        target[key]=(v,n,b,preview,raw)
    _,doc,url,sha,err=fetch(day)
    audit={'date':str(day),'source':url,'source_sha256':sha,'source_error':err,'research_only':True,'retrospective':True,'retrieved_at':datetime.now(JST).isoformat()}
    rows={};missing={}
    for key,(v,n,b,preview,raw) in target.items():
        rec={};why=[]
        try:
            if not doc:raise ValueError(err or 'source unavailable')
            race=doc['programs']['stadiums'][str(v)]['races'][str(n)]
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
    previous=read(a.out/str(day)/'history.json',{})
    confirmed={}
    for key,e in previous.get('verified_nonstandard_exhibition',{}).items():
        if key in missing and e.get('status')=='official_confirmed_absence' and e.get('retrospective') and e.get('eligible_six_boat_model') is False:
            confirmed[key]=e
            missing.pop(key)
    audit['confirmed_exhibition_exclusions']=len(confirmed)
    audit['unresolved_exhibition_missing']=sum(any(r.startswith('exhibition:') or r.startswith('source:') for r in reasons) for reasons in missing.values())
    audit['exhibition_coverage']={'scheduled':len(sch),'complete_six_boat':sum(c['live_exhibition']+c['recovered_exhibition'] for c in counts.values()),'official_absence':len(confirmed),'unresolved':audit['unresolved_exhibition_missing']}
    put(a.out/str(day)/'history.json',dict(**audit,races=rows,verified_nonstandard_exhibition=confirmed))
    put(a.out/str(day)/'manifest.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k!='missing'},ensure_ascii=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('adapter','live','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--day',type=date.fromisoformat,required=True)
    main(p.parse_args())
