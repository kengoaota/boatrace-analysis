"""Independent inference and settlement worker. No official-site network requests."""
import argparse,os,multiprocessing
from datetime import datetime,timedelta
from pathlib import Path
from race_json import read_json,revision_entry
from time import sleep,monotonic
from collect_live import JST,write_json
from model.runtime import read,boat_data,publish_day,audit
from model.venue_research import publish
from model.score_day import write_day
from race_notify import Notifier
from model.trifecta import QuantRef, tick as trifecta_tick, score_to_file as score_trifecta
from model.flexible_market import score as score_flexible
from model.exacta_reference import tick as exacta_tick, score as exacta_score

from model.exhibition14_dual import StateRef, tick as dual_tick, score as dual_score

def research_loop(root,stop):
    """Historical replay must not block deadline-sensitive inference."""
    status=root/'venue_research_worker_status.json'
    while not stop.exists():
        try:
            races=read(root/'schedule.json',{}).get('races',{}) or read(root/'archive_schedule.json',{}).get('races',{})
            if races:
                write_json(status,{'at':datetime.now(JST).isoformat(),'status':'replaying'})
                publish(root,races,os.environ.get('BOATRACE_RAW'),read,write_json,boat_data,datetime.now(JST),
                        os.environ.get('BOATRACE_HISTORICAL_ODDS'),clock=lambda:datetime.now(JST))
                write_json(status,{'at':datetime.now(JST).isoformat(),'status':'published'})
        except Exception as exc:
            print('venue research error:',type(exc).__name__,str(exc),flush=True)
            write_json(status,{'at':datetime.now(JST).isoformat(),'status':'error','error':str(exc)[:500]})
        for _ in range(15):
            if stop.exists():break
            sleep(1)

def run(root,stop,external_dual=False,external_score=False):
    research=multiprocessing.get_context('spawn').Process(target=research_loop,args=(root,stop),daemon=True)
    research.start()
    try:
        run_core(root,stop,external_dual,external_score)
    finally:
        research.join(timeout=5)
        if research.is_alive():
            research.terminate()
            research.join(timeout=5)

def analysis_priority(item,now):
    deadline=item[0]
    # The protected nine-minute first-display window comes before all other
    # upcoming work; exact-8 remains the later formal refresh.
    deadline_ready=deadline-timedelta(minutes=9)<=now<deadline
    return (not deadline_ready,deadline)

def file_revision(path):
    """Read one file timestamp; files may appear or disappear between scans."""
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def analysis_scan_interval(deadline, now):
    """Bound source polling away from the live window without delaying it."""
    remaining=(deadline-now).total_seconds()
    if remaining<=20*60:
        return 1
    if remaining<=60*60:
        return 2
    return 10


def run_core(root,stop,external_dual=False,external_score=False):
    signatures={}; retry_at={}; last_attempt={}; next_scan_at={}; dirty={}
    summary_at=score_at=status_at=0
    scan_checks=scan_deferred=0
    research_revision=None; research_rows={}
    quant=QuantRef(enabled=True)
    dual=None if external_dual else StateRef();dual_at=0
    notifier=Notifier(root)
    exacta_at=exacta_score_at=0
    while True:
        tick=monotonic(); now=datetime.now(JST)
        races=read_json(root/'schedule.json',{}).get('races',{})
        try:
            if dual is not None and tick>=dual_at:
                try:dual_tick(root,dual)
                except (OSError, ValueError, KeyError, TypeError) as exc:print(f'exhibition14 unavailable: {exc}',flush=True)
                dual_at=monotonic()+5
            # Research can arrive independently of collection. Detect a new
            # source candidate without rereading an unchanged daily summary.
            research_path=root/'research_venue_latest_v2.json'
            current_research_revision=file_revision(research_path)
            if current_research_revision!=research_revision:
                research_rows={r.get('key'):r for r in read_json(research_path,{}).get('races',[])}
                research_revision=current_research_revision
            active_keys=set()
            for key,row in races.items():
                cutoff=row.get('deadline_jst')
                if not cutoff or row.get('status')!='scheduled':continue
                d=datetime.fromisoformat(f'{root.name}T{cutoff}:00+09:00')
                if now>=d:
                    dirty.pop(key,None);next_scan_at.pop(key,None)
                    continue
                active_keys.add(key)
                if tick<next_scan_at.get(key,0):
                    scan_deferred+=1
                    continue
                next_scan_at[key]=tick+analysis_scan_interval(d,now)
                scan_checks+=1
                hhmm=cutoff.replace(':','')
                paths=[root/'timed'/key/f'{hhmm}-{n:02}.json' for n in (20,15,10,9,8)]
                paths.extend(root/f/f'{key}.json' for f in ('morning_entries','recovery_entries'))
                paths.append(revision_entry(root,key,d))
                paths.append(root/'exhibition_live'/key/f'{hhmm}.json')
                source=research_rows.get(key,{})
                sig=tuple(file_revision(p) for p in paths)+(source.get('calculated_at'),source.get('combination'),source.get('probability'),source.get('training_through'))
                in_window=d-timedelta(minutes=8)<=now<d
                pending=False
                if in_window:
                    primary=read_json(root/'comparison_weather_free'/key/f'{hhmm}.json',{})
                    pending=not primary.get('exact8') or any(not primary.get('methods',{}).get(m,{}).get('combination') for m in ('previous','current','new'))
                if signatures.get(key)!=(cutoff,sig) or (pending and tick>=last_attempt.get(key,0)+15):
                    dirty[key]=(d,key,cutoff,sig)
                elif key in dirty:
                    dirty.pop(key,None)
            for key in tuple(dirty):
                if key not in active_keys:
                    dirty.pop(key,None);next_scan_at.pop(key,None);retry_at.pop(key,None)
            if tick>=status_at:
                write_json(root/'analysis_worker_status.json',{
                    'at':now.isoformat(),'status':'running','scheduled':len(races),
                    'input_scan':{'race_checks':scan_checks,'deferred_race_checks':scan_deferred,
                                  'queued_recompute':len(dirty),
                                  'cadence_seconds':{'within_20m':1,'within_60m':2,'beyond_60m':10}}
                })
                status_at=monotonic()+15
            # At startup many future races are dirty. Bound each batch so they
            # cannot starve the narrow exact-8 recording window.
            ready=[item for item in dirty.values() if tick>=retry_at.get(item[1],0)]
            for d,key,cutoff,sig in sorted(ready,key=lambda item:analysis_priority(item,now))[:4]:
                if now<d:
                    try:
                        publish_day(root,only_key=key);signatures[key]=(cutoff,sig)
                        dirty.pop(key,None)
                        retry_at.pop(key,None)
                        last_attempt[key]=monotonic()
                        notifier.consider(key,races[key])
                    except Exception as exc:
                        retry_at[key]=monotonic()+5
                        print(f'{key}: analysis unavailable: {type(exc).__name__}: {exc}',flush=True)
                    if d-timedelta(minutes=8)<=datetime.now(JST)<d:
                        try:trifecta_tick(root,quant)
                        except (OSError,ValueError,KeyError,TypeError) as exc:
                            print(f'trifecta reference unavailable: {exc}',flush=True)
            # Independent exacta shadow recording; never modifies existing forecast or notification policy.
            if not external_dual and (tick>=exacta_at or stop.exists()):
                try:
                    exacta_tick(root)
                    if not external_score and (tick>=exacta_score_at or stop.exists()):
                        exacta_score(root);exacta_score_at=monotonic()+45
                except Exception as exc:
                    print('exacta shadow unavailable:',type(exc).__name__,str(exc),flush=True)
                exacta_at=monotonic()+5
            if tick>=summary_at or stop.exists():
                # Commit deadline-sensitive references before the full-day summary.
                try:
                    trifecta_tick(root,quant)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f'trifecta reference unavailable: {exc}',flush=True)
                publish_day(root,summary_only=True)
                summary_at=monotonic()+10
            if not external_score and (tick>=score_at or stop.exists()):
                write_day(root)
                try:
                    score_trifecta(root)
                    score_flexible(root)
                    if not external_dual:dual_score(root)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f'trifecta scoring unavailable: {exc}',flush=True)
                issues=read_json(root/'collector_status.json',{}).get('issues',{})
                write_json(root/'manifest_timed.json',audit(root,races,issues))
                score_at=monotonic()+45
            if stop.exists():
                for offset in (() if external_score else (1,2,3)):
                    old=root.parent/(datetime.fromisoformat(root.name).date()-timedelta(days=offset)).isoformat()
                    if (old/'schedule.json').exists():
                        write_day(old)
                        try:
                            score_trifecta(old)
                            score_flexible(old)
                            if not external_dual:dual_score(old)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            print(f'trifecta scoring unavailable: {exc}',flush=True)
                        write_json(old/'manifest_timed.json',audit(old,read(old/'schedule.json',{}).get('races',{}),{}))
                notifier.close()
                break
        except Exception as exc:
            print('analysis error:',type(exc).__name__,str(exc),flush=True)
            write_json(root/'analysis_worker_status.json',{'at':datetime.now(JST).isoformat(),'status':'error','error':str(exc)[:500]})
            if stop.exists():raise
            sleep(2)
        sleep(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stop',type=Path);p.add_argument('--external-dual',action='store_true');p.add_argument('--external-score',action='store_true');a=p.parse_args();run(a.root,a.stop,a.external_dual,a.external_score)

