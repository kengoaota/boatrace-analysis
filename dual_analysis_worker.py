"""Isolated exhibition research forecast recorder; no source-site requests."""
import argparse
from datetime import datetime,timedelta
from pathlib import Path
from time import sleep,monotonic
from model.exhibition14_dual import StateRef,tick,score
from model.runtime import JST,read,write_json
from model.next_races import publish as publish_next
from model.exacta_reference import tick as exacta_tick, score as exacta_score

def run(root,stop,external_score=False):
    ref=StateRef()
    started=datetime.now(JST).isoformat()
    root.mkdir(parents=True,exist_ok=True)
    status=root/'exhibition14_worker_status.json'
    next_score=0
    while True:
        final=stop.exists()
        # Deadline-sensitive exacta references before archive-dependent research.
        try:
            exacta_tick(root)
            if not external_score and (monotonic()>=next_score or final):exacta_score(root)
            write_json(root/'exacta_worker_status.json',dict(at=datetime.now(JST).isoformat(),status='finished' if final else 'running',virtual_only=True))
        except Exception as e:
            write_json(root/'exacta_worker_status.json',dict(at=datetime.now(JST).isoformat(),status='error',error=str(e)[:200],virtual_only=True))
        try:
            tick(root,ref)
            if monotonic()>=next_score or final:
                if not external_score:score(root)
                next_score=monotonic()+45
                write_json(status,dict(started_at=started,at=datetime.now(JST).isoformat(),
                    status='finished' if final else 'running',state_sha=ref.sha,
                    research_only=True))
            if final and not external_score:
                for offset in (1,2,3):
                    old=root.parent/(datetime.fromisoformat(root.name).date()-timedelta(days=offset)).isoformat()
                    if (old/'schedule.json').exists():score(old)
        except Exception as e:
            write_json(status,dict(started_at=started,at=datetime.now(JST).isoformat(),
                status='error',error_type=type(e).__name__,error=str(e)[:200],research_only=True))
            print('exhibition recorder error:',type(e).__name__,str(e),flush=True)
            if final:raise
        try:
            publish_next(root,datetime.now(JST))
        except (OSError,KeyError,TypeError,ValueError,AttributeError) as e:
            print('Compact forecast error:', type(e).__name__,str(e)[:120],flush=True)
        if final:break
        sleep(5)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('stop',type=Path)
    p.add_argument('--external-score',action='store_true')
    a=p.parse_args();run(a.root,a.stop,a.external_score)
