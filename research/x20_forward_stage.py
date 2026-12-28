"""Fetch only changed days. Each day has two immutable source commits."""
from datetime import date,timedelta
from pathlib import Path
from x20_forward_audit_v1 import sidecar
import subprocess as sp, sys, hashlib, json, re

pins=json.loads(Path('research/x20_forward_request.json').read_text())
folder=Path('forward-cache')
folder.mkdir(exist_ok=True)
def git(repo,*args):
    sp.run(['git','-C',repo,*args],check=True)
def checkout(repo,ref,since,paths):
    assert re.fullmatch('[0-9a-f]{40}',ref)
    git(repo,'sparse-checkout','set','--no-cone','/README.md')
    git(repo,'fetch','--no-tags','--filter=blob:none','--shallow-since='+since+'T00:00:00Z','origin',ref)
    git(repo,'checkout','--detach',ref)
    git(repo,'sparse-checkout','set','--no-cone',*['/'+p for p in paths])
def log(repo,paths,output):
    with open(output,'w') as f:
        sp.run(['git','-C',repo,'log','--first-parent','--format=@%ct','--name-only','--no-renames','--',*paths],stdout=f,check=True)

print('REP reportNames',json.dumps(sorted(str(p) for p in Path('research/results').glob('*forward*'))))
manifest={}
for day,meta in sorted(pins.items()):
    dt=date.fromisoformat(day)
    assert dt.isoformat()==day and dt>=date(2026,12,28)
    live,ind=meta['live'],meta['ind']
    file=folder/(day+'-'+live+'-'+ind+'.gz')
    stats=Path(str(file)+'.json')
    audit=Path(str(file)+'.audit.json')
    if not (file.is_file() and stats.is_file() and audit.is_file()):
        since=(dt-timedelta(days=2)).isoformat()
        obs=[day+'/'+k+'/' for k in ('predictions','axis_predictions','x20_predictions','exacta_x20_predictions')]
        pages=['live/'+day+'/'+k+'/' for k in ('results','timed','morning_entries','recovery_entries','exhibition_live')]
        refs=['live/'+day+'/exacta_reference/']
        checkout('live-snapshot',live,since,pages+['live/'+day+'/schedule.json']+refs)
        checkout('ind-snapshot',ind,since,obs)
        log('ind-snapshot',obs[:3],'changes.txt')
        log('ind-snapshot',obs[3:],'side.txt')
        log('live-snapshot',pages,'settlements.txt')
        sp.run([sys.executable,'research/x20_forward_inputs.py',day,str(file)],check=True)
        log('live-snapshot',refs,'references.txt')
        audit.write_text(json.dumps(sidecar(day,file),sort_keys=True))
    sha=hashlib.sha256(file.read_bytes()).hexdigest()
    assert not meta.get('sha') or meta['sha']==sha,day
    manifest[day]=dict(path=str(file),sha=sha,stats=json.loads(stats.read_text()))
    print('REP manifest_'+day,json.dumps(manifest[day]))
Path('forward-manifest.json').write_text(json.dumps(manifest))
