"""Bounded independent research monitor. Reads existing GitHub snapshots only."""
import argparse, functools, hashlib, io, json, os, re, shutil, subprocess, tarfile, time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3.0-github-sidecar-20261205'))
import shadow_live as side
import weekly
import autolearn
JST=ZoneInfo('Asia/Tokyo')
def now(): return datetime.now(JST)
def git(*args,cwd=None):
    return subprocess.check_output(['git',*args],cwd=cwd,timeout=45).decode().strip()
def fetch(branch):
    git('fetch','--depth=1','origin',f'+refs/heads/{branch}:refs/remotes/origin/{branch}')
    return git('rev-parse',f'origin/{branch}')
def unpack(sha,path,dest):
    dest.mkdir(parents=True,exist_ok=True)
    data=subprocess.check_output(['git','archive',sha,path],timeout=45)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:t.extractall(dest,filter='data')
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def publish(wt,day):
    git('add','--',f'shadow/{day}',cwd=wt)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=wt).returncode==1:
        git('-c','user.name=github-actions[bot]','-c','user.email=41898282+github-actions[bot]@users.noreply.github.com','commit','-m',f'Save continuous research observations {day}',cwd=wt)
    if git('rev-parse','HEAD',cwd=wt)!=git('rev-parse','origin/quant-shadow-results',cwd=wt):
        git('push','origin','HEAD:refs/heads/quant-shadow-results',cwd=wt)
        git('fetch','--depth=1','origin','+refs/heads/quant-shadow-results:refs/remotes/origin/quant-shadow-results',cwd=wt)
def run(root,minutes):
    day=now().date(); end=min(now()+timedelta(minutes=minutes),datetime.combine(day,datetime.min.time(),JST)+timedelta(hours=23,minutes=20))
    if now()>=end:return
    root.mkdir(parents=True,exist_ok=True); raw=root/'raw';raw.mkdir()
    history_commits={}
    for branch in ('research-archive','boatrace-data'):
        sha=fetch(branch);history_commits[branch]=sha;dest=root/branch
        unpack(sha,'raw',dest)
        for p in (dest/'raw').rglob('*.lzh'):
            target=raw/p.name
            if target.exists() and target.read_bytes()!=p.read_bytes():raise ValueError('conflicting archive '+p.name)
            shutil.copyfile(p,target)
    history_day=side.history_limit(raw,day)
    prev=history_day-timedelta(days=1)
    stale=history_day!=day
    print('HISTORY',str(prev),'stale_reference' if stale else 'complete_BK',flush=True)
    # The raw directory is immutable for this bounded run; build history once.
    side.history=functools.lru_cache(maxsize=1)(side.history)
    sys.path.insert(0,str(HERE.parent/'v3.0-automation-repair-20261205'))
    import archives
    parser=HERE.parent/'v3.0-automation-repair-20261205'/'archives.py'
    report=HERE.parent/'v3.0'/'quant_v3_report.json'
    if side.digest(parser)!=side.PARSER_SHA or side.digest(report)!=side.REPORT_SHA:raise ValueError('baseline hash mismatch')
    side.history(raw,history_day,archives)
    fetch('quant-shadow-results'); wt=root/'results'
    git('worktree','add','--detach',str(wt),'origin/quant-shadow-results')
    base=wt/'shadow'/str(day); base.mkdir(parents=True,exist_ok=True)
    # Freeze the weekly plan on the first run of each seven-day period.
    start=weekly.week_start(day)
    planfile=(base/'weekly-plan-stale.json') if stale else wt/'shadow'/str(start)/'weekly-plan.json'
    if planfile.exists():
        plan=side.read(planfile)
        if plan.get('week_start')!=str(start) or plan.get('model')!='quant-v3.0-weekly-venue':raise ValueError('invalid stored weekly plan')
    else:
        past,missing=weekly.settled(raw,wt,day,archives)
        plan=weekly.select(past,day)
        plan.update(missing_observation_days=missing,created_at=now().isoformat(),history_commits=history_commits,source_result_commit=git('rev-parse','HEAD',cwd=wt))
        atomic(planfile,plan)
        publish(wt,day if stale else start)
    # Freeze one daily learning plan before any prediction. Persist in existing results branch.
    dailyfile=base/('autolearn-plan-stale.json' if stale else 'autolearn-plan.json')
    if dailyfile.exists():
        daily=side.read(dailyfile)
        if daily.get('date')!=str(day) or daily.get('model')!=autolearn.MODEL:
            raise ValueError('invalid daily learning plan')
    else:
        files=sorted(p for p in (wt/'shadow').glob('*/autolearn-plan.json')
                     if p.parent.name<str(day))
        previous=side.read(files[-1]) if files else None
        lo=day-timedelta(days=autolearn.TRAIN+autolearn.HOLDOUT+2)
        if previous:
            for x in previous['venues'].values():
                if x.get('pending'):
                    lo=min(lo,datetime.fromisoformat(x['pending']['start']).date())
        settled,missing=weekly.settled(raw,wt,day,archives,start=day,lo=lo)
        daily=autolearn.build(settled,day,previous)
        daily.update(created_at=now().isoformat(),missing_observation_days=missing,
                     history_commits=history_commits,source_result_commit=git('rev-parse','HEAD',cwd=wt))
        atomic(dailyfile,daily)
        publish(wt,day)
    original_infer=side.infer
    def combined(x,v,record,entry,report,clock,replay):
        result=original_infer(x,v,record,entry,report,clock,replay)
        c=weekly.candidates(x,v,record,report)
        return autolearn.attach(weekly.attach(result,c,plan,v,weekly.candidates(x,v,record,report,reference=True)),c,daily,v)
    side.infer=combined
    last=None; last_scan=0.; last_status=0.; count=0; failures=0; pending={}
    runid=os.environ.get('GITHUB_RUN_ID','local')+'-'+os.environ.get('SHADOW_PART','1')
    status=base/'monitor'/f'{runid}.json'
    def heartbeat(state,**extra):
        atomic(status,dict(state=state,day=str(day),at=now().isoformat(),end=end.isoformat(),history_through=str(prev),history_status='stale_reference' if stale else 'complete_BK',history_commits=history_commits,model='quant-v3.0-fixed-rule',weekly_model='quant-v3.0-weekly-venue',weekly_plan_date=str(start),weekly_selected_venues=sum(x['rule'] is not None for x in plan['venues'].values()),research_only=True,saved=count,failures=failures,**extra))
        publish(wt,day)
    heartbeat('running')
    while now()<end and now().date()==day:
        try:
            ref=git('ls-remote','origin','refs/heads/boatrace-live').split()[0]
            # Re-scan periodically even when the live branch SHA is unchanged:
            # integration may publish a complete timed record after the first
            # partial lane was observed.
            if ref!=last or time.monotonic()-last_scan>=30:
                sha=fetch('boatrace-live');dest=root/'snapshot'
                if dest.exists():shutil.rmtree(dest)
                unpack(sha,f'live/{day}',dest)
                live=dest/'live'/str(day)
                schedule=side.read(live/'schedule.json')['races']
                out=root/'scan.json'
                if out.exists():out.unlink()
                side.run(live,raw,parser,report,HERE.parent/'v3.0-github-sidecar-20261205'/'history_20261204.json',out,sha)
                data=side.read(out)
                for p in data['predictions']:
                    cut=datetime.fromisoformat(p['cutoff'])
                    key=p['key']
                    if not re.fullmatch(r'(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])',key):raise ValueError('invalid race key')
                    f=base/('stale_races' if stale else 'races')/f'{key}-{cut:%H%M}.json'
                    # Never overwrite a record from a previous run or publish after cutoff.
                    if f.exists() or now()>=cut:continue
                    atomic(f,dict(p,history_commits=history_commits,research_only=True,save_attempt_at=now().isoformat()))
                    count+=1
                publish(wt,day)
                last=sha;last_scan=time.monotonic();pending=data['excluded']
            if time.monotonic()-last_status>=60:
                heartbeat('running',input_commit=last,latest_exclusions=pending)
                last_status=time.monotonic()
        except (subprocess.SubprocessError,OSError,ValueError,KeyError,IndexError) as e:
            failures+=1
            print('monitor retry:',type(e).__name__,str(e),flush=True)
            time.sleep(8)
        time.sleep(5)
    heartbeat('window_complete',input_commit=last,latest_exclusions=pending)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--minutes',type=int,default=330);a=p.parse_args()
    if not 1<=a.minutes<=330:raise ValueError('bounded window required')
    run(a.root,a.minutes)
