"""Track paired live forecasts. No training data or retrospective predictions."""
from pathlib import Path
from datetime import date,timedelta
import json

START='2026-12-29'
IDS=('xLean','xGuard')

def cohort(data):
    rows=[];missing=0;waiting=0
    for k,r in data['races'].items():
        m=r['methods']
        if not all(m.get(t,{}).get('live') and m[t]['at']<r['cut']-120 for t in IDS):
            if r.get('done'):missing+=1
            continue
        if m['xLean']['m']!=m['xGuard']['m']:
            missing+=1
            continue
        if not all('result' in m[t] for t in IDS):
            waiting+=1
            continue
        rows.append((r['cut']-60*m['xGuard']['m'],k,[m[t]['result'] for t in IDS]))
    rows.sort()
    return dict(missing=missing,waiting=waiting,items=[x[2] for x in rows])

def evaluate(history):
    ordered=sorted(history)
    out=dict(start=ordered[0],end=ordered[-1],days=len(ordered),
             missing=sum(history[d]['missing'] for d in ordered),
             waiting=sum(history[d]['waiting'] for d in ordered))
    pairs=[p for d in ordered for p in history[d]['items']]
    out['n']=len(pairs)
    for i,t in enumerate(IDS):
        hits=spent=paid=run=worst=peak=dip=0
        for p in pairs:
            hit,cost,total=p[i]
            hits+=hit;spent+=cost;paid+=total
            run=0 if hit else run+1;worst=max(worst,run)
            peak=max(peak,paid-spent);dip=max(dip,peak-(paid-spent))
        out[t]=dict(hits=hits,stake=spent,paid=paid,longest=worst,dip=dip)
    return out

def track(data,folder):
    day=data['day']
    if day<START:return
    first=max(START,(date.fromisoformat(day)-timedelta(days=29)).isoformat())
    p=Path(folder)/'x20-paired.json'
    old=json.loads(p.read_text()) if p.exists() else {}
    history={d:h for d,h in old.items() if first<=d<day}
    history[day]=cohort(data)
    data['paired']=evaluate(history)
    p.write_text(json.dumps(history,separators=(',',':'),sort_keys=True))
