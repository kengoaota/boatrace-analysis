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
from model.next_races import publish as publish_next
from model.score_day import write_day
from model.trifecta import score_to_file as score_trifecta
from model.flexible_market import score as score_flexible
from model.exhibition14_dual import score as score_dual
from model.exacta_reference import score as score_exacta
from scripts.monitor_input_signature import local_settlement_signature

def score_once(root,include_scores=True):
    errors={}
    for name,fn in ([('baseline',write_day),('trifecta',score_trifecta),('flexible_market',score_flexible),('dual',score_dual)] if include_scores else []):
        try:fn(root)
        except Exception as e:errors[name]=f'{type(e).__name__}: {str(e)[:180]}'
    # Exacta updates independently of the legacy settlement signature.
    try:score_exacta(root)
    except Exception as e:errors['exacta']=f'{type(e).__name__}: {str(e)[:180]}'
    races=read(root/'schedule.json',{}).get('races',{})
    try:
        issues=read(root/'collector_status.json',{}).get('issues',{})
        write_json(root/'manifest_timed.json',audit(root,races,issues))
    except Exception as e:errors['audit']=f'{type(e).__name__}: {str(e)[:180]}'
    return errors

def run(root,stop):
    root.mkdir(parents=True,exist_ok=True)
    last=None;next_at=0;last_exacta=None
    while True:
        final=stop.exists()
        # Check all real score inputs, including newly recorded forecasts; audit on its own cadence.
        signature=local_settlement_signature(root)
        changed=signature!=last
        try:
            st=(root/'exacta_latest.json').stat()
            exacta_revision=(st.st_mtime_ns,st.st_ino,st.st_size)
        except FileNotFoundError:
            exacta_revision=None
        if final or changed or monotonic()>=next_at:
            errors=score_once(root,include_scores=final or changed)
            if not errors:
                last=signature
                last_exacta=exacta_revision
            next_at=monotonic()+45
            if final:
                for offset in (1,2,3):
                    old=root.parent/(datetime.fromisoformat(root.name).date()-timedelta(days=offset)).isoformat()
                    if (old/'schedule.json').exists():
                        errors.update({f'{old.name}:{k}':v for k,v in score_once(old).items()})
            write_json(root/'settlement_worker_status.json',{'at':datetime.now(JST).isoformat(),'status':'error' if errors else 'finished' if final else 'running','result_files':sum(1 for _ in (root/'results').glob('*.json')),'errors':errors})
            if final:
                # The dual recorder has stopped. Include its final confirmed scores.
                publish_next(root,datetime.now(JST))
                if errors:raise RuntimeError('one or more settlement tasks failed')
                return
        elif exacta_revision!=last_exacta:
            # A new two-boat pick should not trigger every model's settlement.
            try:
                score_exacta(root)
                last_exacta=exacta_revision
            except (OSError,ValueError,KeyError,TypeError) as exc:
                print("Exacta settlement deferred",type(exc).__name__,flush=True)
                last_exacta=exacta_revision  # The normal sweep retries after 45 seconds.
        sleep(5)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stop',type=Path)
    a=p.parse_args();run(a.root,a.stop)
