"""Deadline-first collector. No model, scoring, archive or Git calls in this process."""
import argparse
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,time
from pathlib import Path
from time import sleep,monotonic
from scheduled_live import JST,clock_at,read,write_json,fetch_page,fetch_exhibition,schedule,save_result_detail,save_closing_page,closing_pages,WINDOW
from collect_live import stamp
from result_queue import is_posted,priority as result_priority,result_delay,unresolved
from race_json import read_json,revision_entry
from race_timetable import fetch_timetable,merge_missing
from early_odds_policy import reference_due,reference_class,choose_reference,choose_timed_quote
from stable_transport import allowed as transport_allowed,snapshot as transport_snapshot, request_budget
from stable_transport import recovery_required, index_verified
from delay_recovery import delayed_record,recovery_due
from collection_timing import critical, maintenance_allowed, protected_window, same_page_busy, timed_priority

# Only prediction-effective timed captures run during live collection.
# 10-minute and 20-minute snapshots remain in the archive but are no longer
# scheduled, so they cannot consume request slots needed by the 15/9-minute
# 2連単・3連単・3連複 captures.
# This schedule is applied by the live restart commit below.
SLOTS={15:('odds3f','odds3t','odds2tf'),
       # This protected first-pass snapshot is deliberately one minute ahead
       # of the display SLO. A 55-second acquisition window still leaves
       # time for inference, next_races assembly and publication by -7 min.
       9:('odds3f','odds3t','beforeinfo','odds2tf'),
       # Keep the established exact-8 market refresh, but it never blocks the
       # -7-minute forecast already derived from the 9-minute observation.
       8:('odds3f','odds3t')}
ODDS_ONLY_PAGE = (
    os.environ.get('BOATRACE_ODDS_PAGE')
    if os.environ.get('BOATRACE_ODDS_ONLY') == '1' else None
)
def slot_pages(slot):
    pages=SLOTS[slot]
    return tuple(p for p in pages if ODDS_ONLY_PAGE is None or p==ODDS_ONLY_PAGE)
OPTIONAL=set()
def optional_page(slot,page):
    return page in OPTIONAL
# Keep a dedicated exhibition lane for the three nearest races.  The old
# two-worker cap could leave the protected 9-minute snapshot waiting behind a
# slow request from another venue; the global admission limit still bounds
# official-site concurrency.
LIMITS={'odds3f':4,'odds3t':4,'two_boat':4,'preview':2,'exhibition':3,'entry':2,'result':1,'closing':1,'schedule':1,'timetable':2,'archive':1,'delayed':1}
def group(page):
    return page if page in ('odds3f','odds3t') else 'two_boat' if page=='odds2tf' else 'entry' if page=='racelist' else 'preview'

def flexible_saved(page,deadline,now):
    from math import isfinite
    try:
        at=datetime.fromisoformat(page['fetched_at'])
        boats=page['preview']['boats']
        return (page['status']=='saved' and at<=now<deadline and at.date()==deadline.date()
                and (not page.get('deadline') or datetime.fromisoformat(page['deadline'])==deadline)
                and sorted(int(b['boat']) for b in boats)==list(range(1,7))
                and all(isfinite(float(b['exhibition_time'])) and 5<float(b['exhibition_time'])<9 for b in boats))
    except (KeyError,ValueError,TypeError,AttributeError):return False

def admission_limit(g,ident,official,recovery_busy,result_due=False,schedule_due=False,borrow=False):
    # Exhibition is checked first. Only a critical timed page may borrow an unused place.
    cap=4-int(recovery_busy)
    if len(official)>=cap:return False
    # When a schedule refresh is overdue, leave one place until it starts.
    if schedule_due and ident[0]!='schedule' and not any(i[0]=='schedule' for i in official) and len(official)>=cap-1:return False
    if ident[0]=='exhibition':return True
    borrow = (borrow and ident[0]=='slot' and critical(ident[3],ident[4])
              and not any(i[0]=='exhibition' for i in official))
    if sum(i[0]!='exhibition' for i in official)>=max(0,cap-1+int(borrow)):return False
    # Reserve one non-exhibition place for a due final result. Do not increase the host cap.
    if result_due and ident[0]!='result' and not any(i[0]=='result' for i in official) and sum(i[0]!='exhibition' for i in official)>=max(0,cap-2):return False
    if ident[0]!='slot' and sum(i[0] not in ('slot','exhibition') for i in official)>=max(0,2-int(recovery_busy)):return False
    return True

def eligible(page,planned,deadline):
    try:
        fetched=datetime.fromisoformat(page['fetched_at'])
        return page.get('status')=='saved' and planned<=fetched<=planned+WINDOW and fetched<deadline
    except (KeyError,ValueError,TypeError): return False

def entry_request(root,key,deadline,now):
    """Wait for the scheduled card first. Recover a changed cutoff only once."""
    if now>=deadline-timedelta(minutes=2):return None
    changed=False
    for folder in ('morning_entries','recovery_entries'):
        saved=read_json(root/folder/f'{key}.json',{})
        if saved.get('status')!='saved':continue
        if not saved.get('deadline') or saved['deadline']==stamp(deadline):return None
        changed=True
    if not changed:return 'normal'
    if now<=deadline-timedelta(minutes=20)+WINDOW:return None
    target=revision_entry(root,key,deadline)
    state=read_json(target,{})
    if not recovery_due(state,state,now,deadline):return None
    for slot in (9,8):
        if now<deadline-timedelta(minutes=slot):continue
        timed=read_json(root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json',{})
        card=timed.get('pages',{}).get('racelist',{})
        if card.get('status')=='saved' and card.get('deadline')==stamp(deadline):
            return None
    return 'revision'

def finish_revision(root,key,deadline,value):
    path=revision_entry(root,key,deadline)
    state=read_json(path,{})
    if state.get('status')=='saved':return True
    try:
        at=datetime.fromisoformat(value['fetched_at'])
        if (value.get('page')=='racelist' and value.get('status')=='saved'
                and value.get('deadline')==stamp(deadline) and at.date()==deadline.date() and at<deadline):
            write_json(path,dict(value,purpose='revised_cutoff_entry'))
            return True
    except (KeyError,TypeError,ValueError):pass
    write_json(path,dict(state,status='missing',reason=value.get('reason','unverified revised entry')))
    return False

def exacta_retry_needed(slot,page,row):
    # The nine-minute exacta snapshot is the deadline-safe live capture. Retry a
    # partial ordered book immediately; otherwise the 2連単 method never
    # becomes eligible even though the page itself was saved.
    return slot in (9,15) and page=='odds2tf' and row.get('exacta',{}).get('status','missing') in ('partial','unavailable','missing')

def attempt_limit(slot,page):
    return 5 if page=='odds2tf' and slot in (9,15) else 5 if slot in (9,15) and page=='odds3t' else 3

def fresh_trifecta(row,planned,deadline):
    try:
        at,pub,cut=(datetime.fromisoformat(row[k]) for k in ('fetched_at','publisher_at','deadline'))
        lower=planned-timedelta(minutes=1 if deadline-planned==timedelta(minutes=8) else 2)
        return (row.get('status')=='saved' and cut==deadline and
                planned<=at<=planned+WINDOW and lower<=pub<=at<deadline)
    except (TypeError,ValueError,KeyError):return False

def ordered_due(slot,page,row,planned,attempts):
    if page=='odds3t':
        if slot not in (8,9,15) or attempts>=attempt_limit(slot,page):return False
        return not fresh_trifecta(row,planned,planned+timedelta(minutes=slot))
    if slot not in (9,15) or page!='odds2tf' or attempts>=attempt_limit(slot,page):return False
    q=row.get('exacta') or {}
    if exacta_retry_needed(slot,page,row):return True
    try:
        pub=datetime.fromisoformat(q['publisher_at'])
        return pub < planned-timedelta(minutes=1 if slot==8 else 2)
    except (TypeError,KeyError,ValueError):
        return True

def exhibition_retry_delay(deadline,now):
    remaining=(deadline-now).total_seconds()
    return 30 if remaining>900 else 20 if remaining>600 else 10

def background_slot_imminent(now, planned_times, lead=timedelta(seconds=55)):
    """Do not start optional long requests before a live observation window."""
    return any(planned-lead <= now <= planned+WINDOW for planned in planned_times)


def choose_exacta_observation(old,new,planned,deadline):
    # Nested ordered market has independent timestamps; preserve legacy unordered observation.
    def quality(q):
        try:
            at,pub,cut=(datetime.fromisoformat(q[k]) for k in ('fetched_at','publisher_at','deadline'))
            if cut!=deadline or not planned<=at<=planned+WINDOW or not pub<=at<deadline or q.get('closing') is not False:return -1
            fresh = pub >= planned-timedelta(minutes=1 if deadline-planned==timedelta(minutes=8) else 2)
            count=int(q.get('valid_quotes',0))
            return count+int(fresh and count==30 and q.get('status')=='saved')
        except (TypeError,ValueError,KeyError):return -1
    return new if quality(new)>quality(old) else old

def record(root,day,key,deadline,slot,pages,attempts):
    planned=deadline-timedelta(minutes=slot)
    required=[p for p in slot_pages(slot) if not optional_page(slot,p)]
    ok=all(eligible(pages.get(p,{}),planned,deadline) for p in required)
    payload={'slot':slot,'deadline':stamp(deadline),'planned_at':stamp(planned),
             'status':'complete' if ok else 'partial' if pages else 'missed',
             'pages':pages,'attempts':attempts,'required_pages':required,
             'optional_pages':[p for p in slot_pages(slot) if optional_page(slot,p)],
             'page_status':{p:pages.get(p,{}).get('status','missing') for p in slot_pages(slot)}}
    pair=[pages.get(p,{}) for p in ('odds3f','odds3t')]
    if all(eligible(p,planned,deadline) and p.get('publisher_at') for p in pair):
        a,b=(datetime.fromisoformat(p['publisher_at']) for p in pair)
        payload['publisher_skew_seconds']=abs((a-b).total_seconds())
    write_json(root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json',payload)

def write_slot_diagnostic(root, ident, diagnostic_id, event, detail=None):
    """Best-effort separate evidence. Never modify a quote or slot snapshot."""
    if ident[0]!='slot' or ident[4]!='odds2tf':
        return
    _,key,deadline,slot,page=ident
    path=root/'slot_diagnostics'/key/f'{deadline:%H%M}-{slot:02}'/f'{diagnostic_id}-{event}.json'
    try:
        write_json(path,{'race':key,'slot':slot,'page':page,
                         'deadline':stamp(deadline),'at':stamp(datetime.now(JST)),
                         'diagnostic_id':diagnostic_id,'event':event,'detail':detail})
    except Exception as exc:
        print(f'slot diagnostic write failed: {type(exc).__name__}',flush=True)

def run(root,minutes,venue=None,recover_days=0,until=None):
    day=datetime.now(JST).date()
    end=min(datetime.now(JST)+timedelta(minutes=minutes),datetime.combine(day+timedelta(days=1),time(0),JST))
    if until is not None:
        end=min(end,until)
    root.mkdir(parents=True,exist_ok=True)
    policy=root/'collection_policy.json'
    policy_version=f'exhibition-first-v5-deadline7:{ODDS_ONLY_PAGE or "full"}'
    if read(policy,{}).get('version')!=policy_version:
        write_json(policy,{'version':policy_version,'slots':{n:slot_pages(n) for n in SLOTS},'required_pages':{n:[p for p in slot_pages(n) if not optional_page(n,p)] for n in SLOTS},'flexible_preview_window_minutes':20,'started_at':stamp(datetime.now(JST))})
    active=read(root/'schedule.json',{}).get('races',{})
    limits=LIMITS.copy()
    # Only dedicated market lanes use the permissioned secondary source; the
    # full collector must not duplicate their external requests.
    external_enabled=ODDS_ONLY_PAGE in ('odds2tf','odds3t','odds3f') and os.environ.get('BOATRACE_BOATMAN_FALLBACK','1')=='1'
    if external_enabled:limits['external']=1
    external_pause_path=root/'external_source_status'/f'{ODDS_ONLY_PAGE}.json'
    def external_paused():
        # A provider denial survives collector restarts. Separate per-market
        # markers avoid cross-runner write conflicts; any denial pauses all lanes.
        for folder in (root,root.parent/(day-timedelta(days=1)).isoformat()):
            for p in (folder/'external_source_status').glob('*.json'):
                try:
                    if datetime.fromisoformat(read_json(p,{})['pause_until'])>datetime.now(JST):return True
                except (KeyError,ValueError,TypeError):pass
        return False
    jobs={}; tasks=set(); attempts=defaultdict(int); retry_at={}; cache={}; errors={}
    from uuid import uuid4
    diagnostic_ids={}
    schedule_at=monotonic(); archive_at=0; status_at=0; last_work=monotonic()
    timetable_checked=set()
    reference_pending=(not ODDS_ONLY_PAGE) and (os.environ.get('BOATRACE_REACQUIRE_ODDS')=='1' or 3<=datetime.now(JST).hour<23)
    reference_seen={}
    if reference_pending:
        limits['reference']=2
    pools={k:ThreadPoolExecutor(max_workers=n) for k,n in limits.items()}
    http_first=os.environ.get('BOATRACE_TRANSPORT')=='http_first'
    result_due=False; schedule_due=False; exhibition_waiting=False
    recovering=False
    metrics=defaultdict(int)
    def submit(g,ident,fn,*args):
        if g=='external' and (not external_enabled or external_paused()):return False
        if http_first and g not in ('archive','external'):
            if not transport_allowed():return False
            if recovering and ident[0]!='schedule':return False
            # Four total official workers, two reserved for timed slots.
            official=[i for i in tasks if i[0]!='archive' and not any(j[0]=='external' and j[1]==i for j in jobs.values())]
            # A running historical recovery worker occupies one shared HTTP place.
            recovery_busy=past_future is not None and not past_future.done()
            if not admission_limit(g,ident,official,recovery_busy,result_due,schedule_due,
                                   borrow=not exhibition_waiting):return False
        if ident in tasks or sum(v[0]==g for v in jobs.values())>=limits[g]:return False
        jobs[pools[g].submit(fn,*args)]=(g,ident);tasks.add(ident)
        metrics['started_'+ident[0]]+=1
        if ident[0]=='slot' and ident[4]=='odds2tf':
            diagnostic_id=uuid4().hex
            diagnostic_ids[ident]=diagnostic_id
            write_slot_diagnostic(root,ident,diagnostic_id,'submitted')
        return True
    def result_backlog():
        if ODDS_ONLY_PAGE:
            return [],[]
        current=datetime.now(JST)
        def due(row):
            if is_posted(row):return True
            if row.get('status')!='scheduled' or not row.get('deadline_jst'):return False
            return current>=clock_at(day,row['deadline_jst'])+timedelta(minutes=5)
        posted=[(key,row) for key,row in active.items() if due(row) and (not venue or row['venue']==venue)]
        missing=[(key,row) for key,row in posted if not (root/'results'/f'{key}.json').is_file()]
        return posted,sorted(missing,key=lambda x:result_priority(x,current,day,clock_at))
    def result_status():
        posted,missing=result_backlog()
        # The detail might already be saved by another path.
        current=unresolved(errors,missing)
        for k in list(errors):
            if k not in current:errors.pop(k,None)
        return {'posted':len(posted),'saved':len(posted)-len(missing),'missing':len(missing),
                'missing_keys':[key for key,_ in missing],
                'active':sum(i[0]=='result' for i in tasks),
                'errors':{k:v for k,v in errors.items() if k.startswith("('result',")}}
    def queue_status():
        return {g:{'active':sum(v[0]==g for v in jobs.values()),'limit':limits[g]} for g in pools}
    def slot_data(key,deadline,slot):
        ident=(key,deadline,slot)
        if ident not in cache:
            old=read(root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json',{})
            log=list(old.get('attempts',[]))
            cache[ident]=(dict(old.get('pages',{})),log,old.get('status'))
            # A new runner inherits the same per-page attempt budget.
            for attempt in log:
                if attempt.get('page') in slot_pages(slot):
                    attempts['slot',key,deadline,slot,attempt['page']]+=1
        return cache[ident]
    def fetch_guard(row,page,deadline,planned):
        remaining=(min(planned+WINDOW,deadline)-datetime.now(JST)).total_seconds()
        if remaining<3:
            return {'page':page,'status':'missing','reason':'request window elapsed'}
        # One slow connection may not occupy the whole 55-second capture window.
        with request_budget(min(30,remaining)):
            return fetch_page(day,row['venue'],row['race'],page,deadline,planned)
    def fetch_external(row,page,deadline,planned=None):
        from boatman_odds import fetch
        return fetch(day,row['venue'],row['race'],page,deadline,planned)
    def delayed_paths(key,deadline,page):
        base=Path(key)/f'{deadline:%H%M}'/f'{page}.json'
        return root/'delayed_odds'/base,root/'delayed_odds_attempts'/base
    def retain_delayed(key,deadline,slot,page,value):
        planned=deadline-timedelta(minutes=slot)
        item=delayed_record(value,planned,deadline,WINDOW,slot)
        if item is None:return
        target,_=delayed_paths(key,deadline,page)
        previous=read(target,{})
        # A full real snapshot is immutable. Keep a better partial as one
        # observation, not a combination of prices from different timestamps.
        if previous.get('status')!='saved' and (not previous or item['valid_quotes']>previous.get('valid_quotes',-1)):
            write_json(target,item)
    def fetch_delayed(row,page,deadline):
        with request_budget(min(25,max(0,(deadline-datetime.now(JST)).total_seconds()))):
            return fetch_page(day,row['venue'],row['race'],page,deadline)
    def poll():
        nonlocal active,schedule_at
        for future,(g,ident) in list(jobs.items()):
            if not future.done():continue
            del jobs[future];tasks.discard(ident)
            diagnostic_id=diagnostic_ids.pop(ident,None)
            phase='future'
            try:
                value=future.result()
                phase='processing'
                if g=='external' and value.get('source_access_denied'):
                    write_json(external_pause_path,{'provider':'boatman-ai','page':ODDS_ONLY_PAGE,
                        'pause_until':stamp(datetime.now(JST)+timedelta(hours=24)),
                        'reason':value.get('reason'),'recorded_at':stamp(datetime.now(JST))})
                if diagnostic_id:
                    write_slot_diagnostic(root,ident,diagnostic_id,'returned',
                                          str(value.get('status','unknown')) if isinstance(value,dict) else 'unexpected_type')
                errors.pop(str(ident),None)
                if ident[0]=='schedule':
                    if recovering:
                        if not value or not any(r.get('status') in ('scheduled','result_posted') for r in value.values()):
                            raise ValueError('empty recovery index')
                        index_verified()
                    active=value
                elif ident[0]=='reference':
                    _,key,page=ident
                    fetched=value.get('fetched_at')
                    phase='morning_observed' if fetched and datetime.fromisoformat(fetched).time()<time(8) else 'later_reacquisition'
                    value.update(quality='reference',purpose='current_odds_reacquisition_not_original_slot',capture_phase=phase)
                    path=root/'current_odds_reference'/key/f'{page}.json'
                    # Save each genuine observation separately; never combine different timestamps.
                    kind,n=reference_class(value)
                    if kind in ('saved','partial','unavailable'):
                        value.update(status=kind,valid_quotes=n)
                        capture=value['fetched_at'].replace(':','-')
                        hist=root/'current_odds_history'/key/page/f'{capture}.json'
                        if not hist.exists():write_json(hist,value)
                    write_json(root/'current_odds_attempts'/key/f'{page}.json',value)
                    previous=read(path,{})
                    chosen=choose_reference(previous,value)
                    if chosen!=previous:write_json(path,chosen)
                elif ident[0]=='timetable':
                    timetable_checked.add(ident[1])
                elif ident[0]=='exhibition':
                    _,key,deadline=ident
                    target=root/'exhibition_live'/key/f'{deadline:%H%M}.json'
                    if flexible_saved(value,deadline,min(datetime.now(JST),deadline-timedelta(microseconds=1))):
                        write_json(target,{'deadline':stamp(deadline),'pages':{'beforeinfo':value}})
                    else:write_json(root/'exhibition_attempts'/key/f'{deadline:%H%M}.json',value)
                elif ident[0]=='delayed':
                    _,key,deadline,slot,page=ident
                    retain_delayed(key,deadline,slot,page,value)
                    _,attempt_path=delayed_paths(key,deadline,page)
                    attempt=read_json(attempt_path,{})
                    write_json(attempt_path,{**attempt,'finished_at':stamp(datetime.now(JST)),
                                                'status':value.get('status'),'reason':value.get('reason')})
                elif ident[0]=='slot':
                    _,key,deadline,slot,page=ident
                    pages,log,old=slot_data(key,deadline,slot)
                    planned=deadline-timedelta(minutes=slot)
                    previous=pages.get(page,{})
                    # A transport completion outside the original time window
                    # is never described as an on-time capture.
                    try:late=datetime.fromisoformat(value['fetched_at'])>planned+WINDOW
                    except (TypeError,ValueError,KeyError):late=False
                    if late:
                        metrics['late_pages']+=1
                        if page.startswith('odds'):retain_delayed(key,deadline,slot,page,value)
                        value={k:v for k,v in value.items() if k not in ('odds','tables','preview','exacta')}
                        value.update(status='missing',reason='arrived after timed window; not a formal observation')
                    if not eligible(previous,planned,deadline):
                        pages[page]=choose_timed_quote(previous,value,planned,deadline,WINDOW) if page.startswith('odds') else value
                    if page=='odds3t' and slot in (8,9,15) and not fresh_trifecta(previous,planned,deadline) and fresh_trifecta(value,planned,deadline):
                        pages[page]=value
                    if page=='odds2tf' and slot in (9,15):
                        nested=choose_exacta_observation(previous.get('exacta',{}),value.get('exacta',{}),planned,deadline)
                        if nested and pages.get(page,{}).get('exacta')!=nested:
                            pages[page]=dict(pages.get(page,{}),exacta=nested)
                    if eligible(value,planned,deadline):metrics[f'on_time_{slot}_{page}']+=1
                    if value.get('source_provider')=='boatman-ai':
                        metrics['external_timed_'+value.get('status','missing')]+=1
                    log.append({k:v for k,v in value.items() if k not in ('odds','tables','preview','exacta')})
                    record(root,day,key,deadline,slot,pages,log)
                elif ident[0]=='result':
                    if value.get('status') not in ('confirmed','cancelled'):raise ValueError('result save not confirmed')
                elif ident[0]=='entry':
                    key=ident[1]
                    if ident[2]=='revision':
                        if not finish_revision(root,key,ident[3],value):
                            errors[str(ident)]=value.get('reason','revised entry not saved')
                    elif value.get('status')=='saved':
                        fetched=datetime.fromisoformat(value['fetched_at'])
                        actual_folder='morning_entries' if fetched.astimezone(JST).time()<time(8) else 'recovery_entries'
                        target=root/actual_folder/f'{key}.json'
                        if not target.exists() or read(target,{}).get('status')!='saved':write_json(target,value)
                    else:errors[str(ident)]=value.get('reason','entry not saved')
                # result/recovery writes are in independent workers.
            except Exception as exc:
                errors[str(ident)]=f'{type(exc).__name__}: {exc}'
                # A failed index refresh should not leave a stale schedule for two minutes.
                if ident[0]=='schedule':schedule_at=min(schedule_at,monotonic()+15)
                if diagnostic_id:
                    write_slot_diagnostic(root,ident,diagnostic_id,
                                          'exception' if phase=='future' else 'processing_exception',
                                          type(exc).__name__)
            if ident[0]=='slot' and ident[3] in (8,9,15) and ident[4] in ('odds2tf','odds3t'):
                retry_at[ident]=monotonic()+5
                continue
            if ident[0]=='result':
                retry_at[ident]=monotonic()+result_delay(active.get(ident[1],{}),errors.get(str(ident)))
                continue
            retry_at[ident]=monotonic()+ (exhibition_retry_delay(ident[2],datetime.now(JST)) if ident[0]=='exhibition' else 2 if ident[0]=='slot' else 60 if ident[0] in ('timetable','closing') else 30)
    def recovery():
        started=datetime.now(JST)
        def permitted():
            return maintenance_allowed(datetime.now(JST),started) and (not http_first or transport_allowed())
        for offset in range(1,recover_days+1):
            if not permitted():break
            d=day-timedelta(days=offset); past=root.parent/d.isoformat()
            try:
                rows=schedule(past,d,read(past/'schedule.json',{}).get('races',{}))
                for v in sorted({r['venue'] for r in rows.values() if not r.get('deadline_jst')}):
                    if not permitted():return
                    try:fetch_timetable(past,d,v)
                    except (OSError,ValueError) as exc:print('past timetable',d,v,exc,flush=True)
                rows=merge_missing(past,d,rows,read,datetime.now(JST))
                for key,row in rows.items():
                    if not permitted():return
                    if row['status']=='result_posted':
                        try:
                            save_result_detail(past,d,key,row)
                            for page in closing_pages(d):
                                if not permitted():return
                                save_closing_page(past,d,key,row,page)
                        except (OSError,ValueError): pass
            except (OSError,ValueError) as exc: print('past recovery',d,exc,flush=True)
    # Past recovery is optional and never shares odds or schedule workers.
    recovery_pool=ThreadPoolExecutor(max_workers=1)
    past_future=recovery_pool.submit(recovery) if recover_days else None
    try:
        while datetime.now(JST)<end:
            poll(); now=datetime.now(JST); tick=monotonic()
            if http_first:
                needs_probe=recovery_required()
                if needs_probe and not recovering:
                    schedule_at=tick
                recovering=needs_probe
            # The timetable worker writes only its own venue file; schedule merges are serialized.
            if ('schedule',) not in tasks:
                active=merge_missing(root,day,active,read,now)
            cutoffs=[clock_at(day,r['deadline_jst']) for r in active.values()
                     if r.get('deadline_jst') and r.get('status')=='scheduled'
                     and (not venue or r.get('venue')==venue)]
            protected=protected_window(now,cutoffs)
            # At continuous minute boundaries there is still a 12-second
            # interval to start the index and result requests. Don't starve them.
            schedule_due=tick>=schedule_at and (recovering or not protected or not active or tick-schedule_at>=45)
            posted,missing=result_backlog()
            result_due=not protected and any(tick>=retry_at.get(('result',key),0) for key,_ in missing)
            exhibition_waiting=False
            # Independent exhibition queue, before schedule refresh, odds and reference jobs.
            for key,row in sorted(active.items(),key=lambda x:x[1].get('deadline_jst') or '99:99'):
                if ODDS_ONLY_PAGE:continue
                if venue and row['venue']!=venue:continue
                if row.get('status')!='scheduled' or not row.get('deadline_jst'):continue
                deadline=clock_at(day,row['deadline_jst'])
                if not deadline-timedelta(minutes=20)<=now<deadline:continue
                ident=('exhibition',key,deadline)
                saved=read_json(root/'exhibition_live'/key/f'{deadline:%H%M}.json',{}).get('pages',{}).get('beforeinfo',{})
                if flexible_saved(saved,deadline,now):continue
                if any(flexible_saved(slot_data(key,deadline,slot)[0].get('beforeinfo',{}),deadline,now) for slot in (9,8)):continue
                if tick<retry_at.get(ident,0) or same_page_busy(tasks,key,'beforeinfo'):continue
                # The strict preview queue can serve both consumers. Avoid a
                # second fetch just before or during the deadline-safe observation.
                seconds=(deadline-now).total_seconds()-540
                if -WINDOW.total_seconds() <= seconds <= 25 and attempts['slot',key,deadline,9,'beforeinfo']<3:continue
                # Leave at least three places for critical pages in the first wave.
                if protected and any(i[0]=='exhibition' for i in tasks):break
                if not submit('exhibition',ident,fetch_exhibition,day,row['venue'],row['race'],deadline):
                    exhibition_waiting=True
            # Refresh the index before a sustained result backlog consumes the non-timed capacity.
            if schedule_due and submit('schedule',('schedule',),schedule,root,day,dict(active)):
                schedule_at=tick+120; schedule_due=False
            # A confirmed result gets the reserved non-exhibition place before odds and entries.
            for key,row in missing:
                if not result_due:break
                ident=('result',key)
                if tick>=retry_at.get(ident,0) and submit('result',ident,save_result_detail,root,day,key,row):break
            venues={r['venue'] for r in active.values() if not r.get('deadline_jst')}
            if now.hour<8:
                venues.update(r['venue'] for r in active.values() if r['venue'] not in timetable_checked and not (root/'venue_timetables'/f"{r['venue']:02}.json").exists())
            if ODDS_ONLY_PAGE:
                venues=set()
            for v in sorted(venues):
                if protected:break
                ident=('timetable',v)
                if tick>=retry_at.get(ident,0):submit('timetable',ident,fetch_timetable,root,day,v)
            # Recover a reference-only morning program independently if the official live index fails.
            if not active and (str(('schedule',)) in errors or (http_first and not transport_allowed())) and not (root/'archive_schedule.json').exists() and tick>=archive_at:
                from morning_archive import ensure_archive_schedule
                if submit('archive',('archive',),ensure_archive_schedule,root,day):
                    archive_at=tick+300
            due=[]; entries=[]; revised=set(); results=[]; imminent=[]; delayed={}
            for key,row in sorted(active.items(),key=lambda x:x[1].get('deadline_jst') or '99:99'):
                if venue and row['venue']!=venue:continue
                cutoff=row.get('deadline_jst'); deadline=clock_at(day,cutoff) if cutoff else None
                if row['status']=='result_posted':
                    if not (root/'results'/f'{key}.json').exists() or any(not (root/'closing'/key/f'{p}.json').exists() for p in closing_pages(day)):
                        results.append((key,row))
                    # Post-race backfill is allowed only after a confirmed result
                    # (or a conservative six-minute fallback). It never feeds a
                    # live prediction and is stored as delayed evidence only.
                    if deadline and ((root/'results'/f'{key}.json').is_file() or now >= deadline+timedelta(minutes=6)):
                        for slot in SLOTS:
                            pages_needed=slot_pages(slot)
                            planned=deadline-timedelta(minutes=slot)
                            if now<=planned+WINDOW:continue
                            pages,log,old=slot_data(key,deadline,slot)
                            for page in ('odds3t','odds3f','odds2tf'):
                                if page not in pages_needed or (eligible(pages.get(page,{}),planned,deadline) and not (page=='odds2tf' and pages.get(page,{}).get('exacta',{}).get('status')!='saved')):continue
                                if any(eligible(slot_data(key,deadline,later)[0].get(page,{}),deadline-timedelta(minutes=later),deadline)
                                       and (page!='odds2tf' or slot_data(key,deadline,later)[0].get(page,{}).get('exacta',{}).get('status')=='saved') for later in SLOTS if later<slot):continue
                                delayed[key,deadline,page]=(slot,row)
                    continue
                if row['status']!='scheduled' or not deadline:continue
                need=None if ODDS_ONLY_PAGE else entry_request(root,key,deadline,now)
                if need:
                    if need=='revision':revised.add(key)
                    entries.append((key,row,deadline))
                for slot in SLOTS:
                    pages_needed=slot_pages(slot)
                    if not pages_needed:continue
                    planned=deadline-timedelta(minutes=slot)
                    if planned-timedelta(seconds=55)<=now<planned:
                        imminent.append(planned)
                    if now<planned:continue
                    pages,log,old=slot_data(key,deadline,slot)
                    if old=='missed' and now<=planned+WINDOW:continue
                    if all(eligible(pages.get(p,{}),planned,deadline) and not ordered_due(slot,p,pages.get(p,{}),planned,0) for p in pages_needed):continue
                    if now>planned+WINDOW:
                        # No fictional late observations; never overwrite an older completed slot.
                        if not pages and not (root/'timed'/key/f'{deadline:%H%M}-{slot:02}.json').exists() and not any(i[:4]==('slot',key,deadline,slot) for i in tasks):
                            record(root,day,key,deadline,slot,{},[])
                            cache[key,deadline,slot]=({},[],'missed')
                        # Latest missed market per race; at most one recovery
                        # request per market at a time, only before cutoff.
                        for page in ('odds3t','odds3f','odds2tf'):
                            if page not in pages_needed or (eligible(pages.get(page,{}),planned,deadline) and not (page=='odds2tf' and pages.get(page,{}).get('exacta',{}).get('status')!='saved')):continue
                            if any(eligible(slot_data(key,deadline,later)[0].get(page,{}),deadline-timedelta(minutes=later),deadline)
                                   and (page!='odds2tf' or slot_data(key,deadline,later)[0].get(page,{}).get('exacta',{}).get('status')=='saved') for later in SLOTS if later<slot):continue
                            delayed[key,deadline,page]=(slot,row)
                        continue
                    if (planned+WINDOW-now).total_seconds()<3:continue
                    for page in pages_needed:
                        ident=('slot',key,deadline,slot,page)
                        exacta_retry=ordered_due(slot,page,pages.get(page,{}),planned,attempts[ident])
                        if page=='odds2tf' and not exacta_retry and attempts[ident] and not eligible(pages.get(page,{}),planned,deadline):
                            # A valid ordered book is already saved. Retrying just the
                            # legacy quinella matrix must not crowd out first captures.
                            if protected or any(i[0]=='slot' for i in tasks):continue
                        if (eligible(pages.get(page,{}),planned,deadline) and not exacta_retry) or attempts[ident]>=attempt_limit(slot,page) or tick<retry_at.get(ident,0):continue
                        if optional_page(slot,page) and attempts[ident] and not exacta_retry:continue
                        if same_page_busy(tasks,key,page):continue
                        due.append((slot not in (8,9),planned,optional_page(slot,page),ident,row,page,deadline))
            for _,planned,_,ident,row,page,deadline in sorted(
                due,
                key=lambda item: (
                    int(item[6] <= now),
                    (item[6]-now).total_seconds() if item[6] > now else abs((item[6]-now).total_seconds()),
                    timed_priority(item,attempts),
                ),
            ):
                pages,log,_=slot_data(ident[1],deadline,ident[3])
                # Try the alternative once, only after official failure or a
                # paused official transport. It has its own bounded worker and
                # cannot consume an official request place. Retain provenance.
                official_unavailable=external_enabled and http_first and (recovering or not transport_allowed())
                alternative_tried=any(a.get('page')==page and a.get('source_provider')=='boatman-ai' for a in log)
                if (external_enabled and page.startswith('odds') and not alternative_tried
                        and (attempts[ident]>0 or official_unavailable)
                        and (planned+WINDOW-datetime.now(JST)).total_seconds()>=12):
                    if submit('external',ident,fetch_external,row,page,deadline,planned):
                        attempts[ident]+=1
                        metrics['external_timed_started']+=1
                        continue
                if submit(group(page),ident,fetch_guard,row,page,deadline,planned):
                    if attempts[ident]:metrics['timed_retries']+=1
                    attempts[ident]+=1
            # Timed requests first; hold optional network work during imminent slots.
            background_blocked=(protected or bool(due) or any(i[0]=='slot' for i in tasks)
                                or background_slot_imminent(now,imminent))
            for key,row,deadline in entries:
                # Missing entry data can block every method. Use a gap for
                # urgent entries even when another slot is less than 55s away.
                if background_blocked and (protected or due or deadline-now>timedelta(minutes=20)):break
                if same_page_busy(tasks,key,'racelist') or (row['race']==1 and ('timetable',row['venue']) in tasks):continue
                if key in revised:
                    ident=('entry',key,'revision',deadline)
                    if tick>=retry_at.get(ident,0) and submit('entry',ident,fetch_delayed,row,'racelist',deadline):
                        target=revision_entry(root,key,deadline)
                        previous=read_json(target,{})
                        write_json(target,dict(status='pending',deadline=stamp(deadline),attempted_at=stamp(now),
                                               attempts=int(previous.get('attempts',0))+1))
                    continue
                folder='morning_entries' if now.time()<time(8) else 'recovery_entries'
                ident=('entry',key,folder)
                if tick>=retry_at.get(ident,0):submit('entry',ident,fetch_page,day,row['venue'],row['race'],'racelist',deadline)
            # A browser request can occupy a place for up to 50 seconds. Leave
            # optional work idle if the next timed observation is imminent.
            # If a live slot was missed, recover genuine current odds in an
            # independent low-priority queue. No extra concurrency or backdating.
            if not background_blocked:
                for (key,deadline,page),(slot,row) in sorted(delayed.items(),key=lambda x:(x[0][1],('odds2tf','odds3t','odds3f').index(x[0][2]))):
                    # Backfill never competes with a live race. A saved result is
                    # the normal release signal; six minutes is only a fallback.
                    if not (root/'results'/f'{key}.json').is_file() and now < deadline+timedelta(minutes=6):continue
                    target,attempt_path=delayed_paths(key,deadline,page)
                    previous,attempt=read(target,{}),read_json(attempt_path,{})
                    if page in ('odds3f','odds3t') and previous.get('status')!='saved':
                        existing=read_json(root/'current_odds_reference'/key/f'{page}.json',{})
                        retain_delayed(key,deadline,slot,page,existing)
                        previous=read(target,{})
                    if not recovery_due(previous,attempt,now,deadline):continue
                    ident=('delayed',key,deadline,slot,page)
                    if same_page_busy(tasks,key,page):continue
                    # External recovery outside the formal window stays in the
                    # delayed-reference ledger, never backdated to that slot.
                    alternate=(external_enabled and not external_paused() and not attempt.get('external_attempted') and
                               (int(attempt.get('attempts',0))>0 or (http_first and (recovering or not transport_allowed()))))
                    started=(submit('external',ident,fetch_external,row,page,deadline) if alternate else
                             submit('delayed',ident,fetch_delayed,row,page,deadline))
                    if started:
                        write_json(attempt_path,{'attempts':int(attempt.get('attempts',0))+1,'attempted_at':stamp(now),'missed_slot':slot,
                                                 'external_attempted':bool(alternate or attempt.get('external_attempted'))})
                        break
            # A bounded independent reference queue uses at most two browser requests.
            # Timed submissions go first; references never write timed records.
            if reference_pending and not (now.time()<time(8) and entries) and not any(i[0] in ('exhibition','entry') for i in tasks) and not background_blocked and not any(i[0]=='delayed' for i in tasks):
                for key,row in sorted(active.items(),key=lambda x:x[1].get('deadline_jst') or '99:99'):
                    if sum(i[0]=='reference' for i in tasks)>=limits['reference']:break
                    if venue and row['venue']!=venue:continue
                    if row.get('status')!='scheduled' or not row.get('deadline_jst'):continue
                    deadline=clock_at(day,row['deadline_jst'])
                    if deadline<=now+timedelta(minutes=1):continue
                    for page in ('odds3f','odds3t'):
                        ident=('reference',key,page)
                        if tick<reference_seen.get(ident,0) or same_page_busy(tasks,key,page):continue
                        previous=read_json(root/'current_odds_reference'/key/f'{page}.json',{})
                        if previous.get('status')=='saved':continue
                        # A complete on-time book can satisfy the reference consumer.
                        # Use the earliest real capture for this exact race and cutoff.
                        candidates=[]
                        for slot in SLOTS:
                            planned=deadline-timedelta(minutes=slot)
                            if now<planned:continue
                            book=slot_data(key,deadline,slot)[0].get(page,{})
                            if eligible(book,planned,deadline):candidates.append(book)
                        delayed_path,_=delayed_paths(key,deadline,page)
                        candidates.append(read_json(delayed_path,{}))
                        usable=[r for r in candidates if r.get('page')==page and r.get('status')=='saved'
                                and r.get('deadline')==stamp(deadline) and reference_class(r)[0]=='saved'
                                and datetime.fromisoformat(r['fetched_at'])<=now]
                        if usable:
                            recovered=min(usable,key=lambda r:datetime.fromisoformat(r['fetched_at']))
                            phase='morning_observed' if datetime.fromisoformat(recovered['fetched_at']).astimezone(JST).time()<time(8) else 'later_reacquisition'
                            chosen=choose_reference(previous,dict(recovered,quality='reference',purpose='current_odds_reacquisition_not_original_slot',capture_phase=phase))
                            if chosen!=previous:write_json(root/'current_odds_reference'/key/f'{page}.json',chosen)
                            metrics['reused_reference']+=1
                            continue
                        last=read_json(root/'current_odds_attempts'/key/f'{page}.json',previous)
                        if not reference_due(last,now):continue
                        if submit('reference',ident,fetch_page,day,row['venue'],row['race'],page,deadline):
                            reference_seen[ident]=tick+3600
                        if sum(i[0]=='reference' for i in tasks)>=limits['reference']:break
            # Optional closing matrices never occupy the dedicated result worker.
            if not ODDS_ONLY_PAGE and not missing and not background_blocked:
                for key,row in results:
                    if not (root/'results'/f'{key}.json').is_file():continue
                    for page in closing_pages(day):
                        if (root/'closing'/key/f'{page}.json').is_file():continue
                        ident=('closing',key,page)
                        if tick>=retry_at.get(ident,0) and submit('closing',ident,save_closing_page,root,day,key,row,page):break
                    if any(i[0]=='closing' for i in tasks):break
            if tick>=status_at:
                if reference_pending:
                    stats={p:{'saved':0,'partial':0,'unavailable':0,'missing':0} for p in ('odds3f','odds3t')}
                    for path in (root/'current_odds_reference').glob('*/*.json'):
                        row=read_json(path,{})
                        p=row.get('page'); status,_=reference_class(row)
                        if row.get('status')=='saved':status='saved'
                        if status=='failed':status='missing'
                        if p in stats:stats[p][status]+=1
                    for p in stats:stats[p]['not_attempted']=max(0,len(active)-sum(stats[p].values()))
                    write_json(root/'current_odds_reference'/'status.json',{'at':stamp(now),'scope':'actual_capture_time_reference_only','total_races':len(active),'by_page':stats,'active_requests':sum(i[0]=='reference' for i in tasks)})
                write_json(root/'collector_status.json',{'policy':'exhibition-first-v5-deadline7','at':stamp(now),'active_requests':len(jobs),'due_pages':len(due),'races':len(active),'issues':errors,'result_coverage':result_status(),'queues':queue_status(),'session_counts':dict(metrics),'session_end':stamp(end),'transport':transport_snapshot() if http_first else {'mode':'legacy'}})
                status_at=tick+45
            if any(row.get('status')=='scheduled' and (not row.get('deadline_jst') or clock_at(day,row['deadline_jst'])>=now-timedelta(minutes=15)) for row in active.values()) or results:
                last_work=tick
            if active and tick-last_work>90 and not jobs:break
            sleep(.5)
    finally:
        for pool in pools.values():pool.shutdown(wait=True)
        poll()
        recovery_pool.shutdown(wait=True)
        write_json(root/'collector_status.json',{'policy':'exhibition-first-v5-deadline7','at':stamp(datetime.now(JST)),'status':'finished','races':len(active),'issues':errors,'result_coverage':result_status(),'queues':queue_status(),'session_counts':dict(metrics),'session_end':stamp(end),'transport':transport_snapshot() if http_first else {'mode':'legacy'}})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--minutes',type=int,default=180);p.add_argument('--venue',type=int);p.add_argument('--recover-days',type=int,default=0)
    p.add_argument('--until',type=datetime.fromisoformat)
    a=p.parse_args();run(a.destination/datetime.now(JST).date().isoformat(),a.minutes,a.venue,a.recover_days,a.until)
