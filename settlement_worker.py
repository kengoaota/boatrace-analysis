"""Read-only inputs, independent historical settlement and coverage audit.
Never fetch official pages or generate new forecasts. Only this worker owns score files
when external-score mode is enabled. Final sweep happens after both recorders exit.
"""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
from time import sleep,monotonic
from collect_live import JST,write_json
from model.runtime import read,audit
from model.score_day import write_day
from model.trifecta import score_to_file as score_trifecta
from model.flexible_market import score as score_flexible
from model.exhibition14_dual import score as score_dual

def score_once(root):
    errors={}
    for name,fn in [('baseline',write_day),('trifecta',score_trifecta),('flexible_market',score_flexible),('dual',score_dual)]:
        try:fn(root)
        except Exception as e:errors[name]=f'{type(e).__name__}: {str(e)[:180]}'
    races=read(root/'schedule.json',{}).get('races',{})
    try:
        issues=read(root/'collector_status.json',{}).get('issues',{})
        write_json(root/'manifest_timed.json',audit(root,races,issues))
    except Exception as e:errors['audit']=f'{type(e).__name__}: {str(e)[:180]}'
    return errors

def run(root,stop):
    root.mkdir(parents=True,exist_ok=True)
    last=None;next_at=0
    while True:
        final=stop.exists()
        # Check result-file revisions cheaply; run periodically even if only a forecast changed.
        signature=tuple(sorted((p.name,p.stat().st_mtime_ns) for p in (root/'results').glob('*.json')))
        if final or signature!=last or monotonic()>=next_at:
            errors=score_once(root);last=signature;next_at=monotonic()+45
            if final:
                for offset in (1,2,3):
                    old=root.parent/(datetime.fromisoformat(root.name).date()-timedelta(days=offset)).isoformat()
                    if (old/'schedule.json').exists():
                        errors.update({f'{old.name}:{k}':v for k,v in score_once(old).items()})
            write_json(root/'settlement_worker_status.json',{'at':datetime.now(JST).isoformat(),'status':'error' if errors else 'finished' if final else 'running','result_files':len(signature),'errors':errors})
            if final:
                if errors:raise RuntimeError('one or more settlement tasks failed')
                return
        sleep(5)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stop',type=Path)
    a=p.parse_args();run(a.root,a.stop)
