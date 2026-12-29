"""On-demand research view for races still open. Read-only, no result or voting paths.
Run in a local repo with up-to-date origin/boatrace-live and origin/research-independent-live
and enough local history to check the decision clocks. This command never fetches or writes.
"""
from collections import Counter
from datetime import datetime,timedelta,timezone
from functools import lru_cache
from math import isfinite
import json,os,re,subprocess
from x20_preflight import ORDERS,from_x20
from x20_rough_forward import predict,START
from x20_skip_summary import PLACES

JST=timezone(timedelta(hours=9))
LIVE='refs/remotes/origin/boatrace-live'
IND='refs/remotes/origin/research-independent-live'

def ts(s):
    t=datetime.fromisoformat(s)
    if t.utcoffset() is None:raise ValueError('missing zone')
    return t.timestamp()

def git(*args):
    return subprocess.run(['git',*args],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        env={**os.environ,'GIT_NO_LAZY_FETCH':'1','GIT_OPTIONAL_LOCKS':'0'},text=True,check=True).stdout.strip()

@lru_cache(None)
def revision(head,at):
    h=git('rev-list','--first-parent','-1','--before=@'+str(int(at)),head)
    if not re.fullmatch('[a-f0-9]{40}',h):raise ValueError('history unavailable')
    if int(git('show','-s','--format=%ct',h))>at:raise ValueError('late source')
    return h

def load(head,path):
    try:
        return json.loads(git('show',head+':'+path))
    except (ValueError,subprocess.CalledProcessError):return {}

def ranks(x,g,k,cut,at):
    for obj in [x,g]:
        if not (obj.get('status')=='saved' and obj.get('key')==k and
                obj.get('retrospective') is False and ts(obj['cutoff'])==cut.timestamp()
                and str(obj.get('history_through') or '')<cut.date().isoformat()):
            raise ValueError('unverified input')
        t=ts(obj['calculated_at'])
        if not cut.replace(hour=0,minute=0).timestamp()<=t<=at:raise ValueError('late')
        for field in ('entry_fetched_at','exhibition_fetched_at','g_calculated_at'):
            if obj.get(field) and ts(obj[field])>t:raise ValueError('late input')
    pairs=from_x20(x,k,cut.timestamp(),at,at)
    t=g.get('roi_ranked_boats') or g.get('ranked_boats')
    if not t:
        q=g['probabilities']
        if len(q)!=120 or any(not isfinite(p) or p<0 for p in q) or abs(sum(q)-1)>.000001:
            raise ValueError('bad probabilities')
        mass=Counter()
        for order,v in zip(ORDERS,q):mass[order[2]]+=v
        t=sorted(mass,key=lambda lane:(-mass[lane],lane))
    third=''.join(map(str,t[:2]))
    if not re.fullmatch('[1-6]{2}',third) or len(set(third))!=2:raise ValueError('bad third')
    if not any(third[0] not in p for p in pairs[2:]):raise ValueError('no base')
    return pairs,third

def odds(raw,cut,at):
    page=raw['pages']['odds3t']
    if not (ts(raw['deadline'])==ts(page['deadline'])==cut.timestamp() and
            page.get('status')=='saved' and not page.get('closing')):return None
    fetched,published=ts(page['fetched_at']),ts(page['publisher_at'])
    if not (published<=fetched<=at and 840<=cut.timestamp()-fetched<=960 and
            840<=cut.timestamp()-published<=1020):return None
    if len(page['odds'])!=120:return None
    return {k.replace('-',''):float(v) for k,v in page['odds'].items()}

def active(cut,now):
    return cut.date()==now.date() and 180<(cut-now).total_seconds()<=480

def forecast(key,cut,now,live,ind):
    if not active(cut,now) or cut.date().isoformat()<START:return
    d=cut.date().isoformat();rev=cut.strftime('%H%M')
    for m in (8,5):
        at=cut.timestamp()-m*60
        if now.timestamp()<at:break
        lo=revision(live,at);io=revision(ind,at)
        sched=load(lo,f'live/{d}/schedule.json').get('races',{}).get(key,{})
        if sched.get('deadline_jst')!=cut.strftime('%H:%M'):continue
        x=load(io,f'{d}/x20_predictions/{key}/{rev}/X20_60d_venue_frozen.json')
        g=load(io,f'{d}/predictions/{key}/{rev}/G_independent_positions.json')
        try:pairs,third=ranks(x,g,key,cut,at)
        except (TypeError,KeyError,ValueError,AttributeError):continue
        # A valid base locks the clock, even if the 15-minute book is missing.
        raw=load(lo,f'live/{d}/timed/{key}/{rev}-15.json')
        try:q=odds(raw,cut,at)
        except (TypeError,KeyError,ValueError,AttributeError):q=None
        b=predict(q,pairs,third)
        return dict(day=d,race=key,venue=PLACES[int(key[:2])-1],cut=cut.isoformat(),
            minute=m,live=lo,ind=io,forecast=b)
    return dict(race=key,cut=cut.isoformat(),status='waiting' if now.timestamp()<cut.timestamp()-300 else 'missing_base')

def main():
    now=datetime.now(JST);day=now.date().isoformat()
    live=git('rev-parse','--verify',LIVE);ind=git('rev-parse','--verify',IND)
    races=load(live,f'live/{day}/schedule.json').get('races',{})
    if not races:raise SystemExit('Schedule missing. No forecast issued.')
    forecasts=[]
    for key,s in sorted(races.items()):
        if not re.fullmatch(r'(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])',key):continue
        if s.get('status')!='scheduled' or s.get('result_posted'):continue
        try:cut=datetime.fromisoformat(day+'T'+s['deadline_jst']+':00+09:00')
        except (TypeError,KeyError,ValueError):continue
        try:row=forecast(key,cut,now,live,ind)
        except (ValueError,subprocess.CalledProcessError):row=dict(race=key,cut=cut.isoformat(),status='history_missing')
        if row:forecasts.append(row)
    issued=datetime.now(JST)
    print(json.dumps(dict(issued=issued.isoformat(),research_only=True,
        races=[r for r in forecasts if active(datetime.fromisoformat(r['cut']),issued)]),ensure_ascii=False))
if __name__=='__main__':main()
