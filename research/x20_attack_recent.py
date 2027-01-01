"""Replay only snapshots reproducible from the exact hashes in live forecasts."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
from collections import Counter
from x20_wall8_engine import Engine
from x20_attack_stream import observe
from x20_scene_source import LIVE,read,outcome,digest
from x20_turn_input import capture
import subprocess

def get():
    d="2027-01-01"
    path=Path('published/wall8-state/current.json.gz')
    reports=read(Path('published')/d/'wall8.json')
    assert sha256(path.read_bytes()).hexdigest()==reports['model']
    model=Engine.read(path)
    assert model.day==d
    def git(*args):
        return subprocess.check_output(['git','-C',str(LIVE),*args],text=True)
    git('fetch','--no-tags','-q','--filter=blob:none','--shallow-since=2026-12-30T00:00:00+09:00','origin','boatrace-live')
    git('sparse-checkout','set','--no-cone',*['/live/'+d+'/'+p for p in ('schedule.json','timed/*/*-15.json','results/','morning_entries/','recovery_entries/','exhibition_live/')])
    times={}
    for line in git("log","--first-parent","--format=@%ct","--name-only","--no-renames","--","live/"+d+"/").splitlines():
        if line.startswith("@"):stamp=int(line[1:])
        elif line:times.setdefault(line,stamp)
    schedule=read(LIVE/'live'/d/'schedule.json')['races']
    rows=[]
    counts=Counter()
    for k,z in reports['races'].items():
        if k in reports['cancelled'] or z.get('route') or 'result' not in z:continue
        counts['prior']+=1
        cut=datetime.fromisoformat(d+'T'+schedule[k]['deadline_jst']+':00+09:00')
        x=capture(d,k,cut,schedule,times)
        if digest(x)!=z['hash']:
            counts['hash_different']+=1
            continue
        before,_,f,dist=observe(model,d,k,x)
        assert before['p']==z['p'] and before['sweep']==z['sweep']
        y=outcome(d,k,cut,times)
        if y.get('w')!=z['win']:
            counts['outcome_different']+=1
            continue
        rows.append([d,k,f,x,z['p'],dist,y])
    print('CHECK','reproduced',len(rows),dict(counts))
    return rows
