"""Independent inference and settlement worker. No official-site network requests."""
import argparse,os
from datetime import datetime,timedelta
from pathlib import Path
from time import sleep,monotonic
from collect_live import JST,write_json
from model.runtime import read,boat_data,publish_day,audit
from model.venue_research import publish
from model.score_day import write_day
from race_notify import Notifier
from model.trifecta import QuantRef, tick as trifecta_tick, score_to_file as score_trifecta
from model.flexible_market import score as score_flexible

from model.exhibition14_dual import StateRef, tick as dual_tick, score as dual_score

def run(root,stop,external_dual=False,external_score=False):
    signatures={}; research_at=summary_at=score_at=0
    quant=QuantRef(enabled=True)
    dual=None if external_dual else StateRef();dual_at=0
    notifier=Notifier(root)
    while True:
        tick=monotonic(); now=datetime.now(JST)
        races=read(root/'schedule.json',{}).get('races',{})
        try:
            if dual is not None and tick>=dual_at:
                try:dual_tick(root,dual)
                except (OSError, ValueError, KeyError, TypeError) as exc:print(f'exhibition14 unavailable: {exc}',flush=True)
                dual_at=monotonic()+5
            reference_races=races or read(root/'archive_schedule.json',{}).get('races',{})
            if reference_races and tick>=research_at:
                publish(root,reference_races,os.environ.get('BOATRACE_RAW'),read,write_json,boat_data,now,
                        os.environ.get('BOATRACE_HISTORICAL_ODDS'),clock=lambda:datetime.now(JST))
                research_at=monotonic()+15
            changed=[]
            for key,row in races.items():
                cutoff=row.get('deadline_jst')
                if not cutoff or row.get('status')!='scheduled':continue
                d=datetime.fromisoformat(f'{root.name}T{cutoff}:00+09:00')
                if datetime.now(JST)>=d:continue
                hhmm=cutoff.replace(':','')
                paths=[root/'timed'/key/f'{hhmm}-{n:02}.json' for n in (20,15,10,8)]
                paths.extend(root/f/f'{key}.json' for f in ('morning_entries','recovery_entries'))
                paths.append(root/'exhibition_live'/key/f'{hhmm}.json')
                sig=tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)
                if signatures.get(key)!=(cutoff,sig):changed.append((d,key,cutoff,sig))
            for d,key,cutoff,sig in sorted(changed):
                if datetime.now(JST)<d:
                    publish_day(root,only_key=key);signatures[key]=(cutoff,sig)
                    notifier.consider(key,races[key])
            if changed or tick>=summary_at:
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
                issues=read(root/'collector_status.json',{}).get('issues',{})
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
            if stop.exists():raise
            sleep(2)
        sleep(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stop',type=Path);p.add_argument('--external-dual',action='store_true');p.add_argument('--external-score',action='store_true');a=p.parse_args();run(a.root,a.stop,a.external_dual,a.external_score)
