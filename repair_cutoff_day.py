"""Repair historical scheduled cutoff metadata only, never reconstruct live observations."""
import argparse,sys,json
from pathlib import Path
from datetime import date,datetime
from concurrent.futures import ThreadPoolExecutor
from collect_live import JST,write_json
from scheduled_live import read
from race_timetable import fetch_timetable,merge_missing
from model.runtime import audit

def repair(root,strict=False):
    day=date.fromisoformat(root.name)
    if day>=datetime.now(JST).date():raise ValueError('historical repair only')
    old=read(root/'schedule.json',{}).get('races',{})
    if not old:raise ValueError('schedule missing')
    missing={key for key,r in old.items() if not r.get('deadline_jst')}
    errors={}
    venues=sorted({old[k]['venue'] for k in missing})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(fetch_timetable,root,day,v):v for v in venues}
        for future,v in futures.items():
            try:future.result()
            except Exception as exc:errors[str(v)]=str(exc)
    found=merge_missing(root,day,old,read,datetime.now(JST))
    assert set(old)==set(found)
    assert all(old[k]==found[k] for k in old if k not in missing),'known row changed'
    filled={k:found[k]['deadline_jst'] for k in sorted(missing) if found[k].get('deadline_jst')}
    for k in filled:assert found[k]['deadline_status']=='official_timetable_retrospective'
    report={'date':str(day),'races':len(old),'missing_before':len(missing),'filled':filled,
            'missing_after':sum(not r.get('deadline_jst') for r in found.values()),'errors':errors,
            'note':'official scheduled times recovered after race day; not proof of pre-deadline observation'}
    write_json(root/'cutoff_repair.json',report)
    previous=read(root/'manifest_timed.json',{})
    write_json(root/'manifest_timed.json',audit(root,found,previous.get('issues',{})))
    print('CUTOFF_REPAIR '+json.dumps(report,ensure_ascii=False),flush=True)
    if strict and report['missing_after']:raise RuntimeError('unresolved cutoff metadata')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--strict',action='store_true');a=p.parse_args();repair(a.root,a.strict)
