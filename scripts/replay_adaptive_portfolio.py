"""Chronological archived replay; separate from the live validated prediction feed."""
import argparse
from collections import Counter
from datetime import date,datetime,timedelta
import gzip,hashlib,json,math,re
from pathlib import Path
from model.archives import program,results,text,DIGITS
from model.venue_research import Research,KEYS,COMBOS,minute
from model.adaptive_portfolio import Config,candidates,backtest,selftest

def quotes(path,day,source):
    f=path/(str(day)+'.json.gz'); m=path/(str(day)+'.manifest.json')
    if not f.exists() or not m.exists():return {}
    raw=f.read_bytes(); meta=json.loads(m.read_text())
    if meta.get('date')!=str(day) or hashlib.sha256(raw).hexdigest()!=meta.get('sha256'):raise ValueError('odds hash/date mismatch')
    times={}; v=0
    for line in source.splitlines():
        match=re.match(r'^(\d{2})BBGN',line)
        if match:v=int(match[1]);continue
        match=re.match(r'^(\d{1,2})R\b.*締切予定(\d\d):(\d\d)',line.translate(DIGITS).strip())
        if match:times[v,int(match[1])]=60*int(match[2])+int(match[3])
    out={}
    for r in json.loads(gzip.decompress(raw))['races']:
        key=r['venue'],r['race']; cutoff=times.get(key)
        if r['date']!=str(day) or cutoff is None or minute(r.get('source_race_time'))!=cutoff:continue
        obs={}
        for o in r.get('series',{}).get('trio',{}).get('observations',[]):
            t=minute(o.get('time')); odds=o.get('odds',{})
            if o.get('final') or t is None or set(odds)!=set(KEYS):continue
            if not all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in odds.values()):continue
            obs[cutoff-t]=[odds[k] for k in KEYS]
        for label,lo,hi in [('odds20',18,22),('odds15',13,17),('odds10',9,12)]:
            good=[n for n in obs if lo<=n<=hi]
            if good:out.setdefault(key,{})[label]=obs[min(good)]
    return out

def run(raw,odds,first,last,eval_start):
    state=Research(); days=[]; counts=Counter(); errors=[]
    day=first
    while day<=last:
        d=day; day+=timedelta(days=1)
        bp=raw/str(d)/f'B{d:%y%m%d}.lzh'; kp=bp.with_name('K'+bp.name[1:])
        if not bp.exists() or not kp.exists():
            errors.append({'date':str(d),'reason':'B/K archive absent'});continue
        try:
            source=text(bp); pp=program(source); outcomes=results(text(kp))
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
            if not entries:raise ValueError('no complete entries')
            q=quotes(odds,d,source)
            forecast=state.predict(entries,d,details=True)
            Q=forecast[2]; rows=[]
            for i,(v,r,boats) in enumerate(entries):
                lanes,pay,_=outcomes.get((v,r),({}, {},''))
                p=pay.get('３連複',{})
                normal=(set(lanes)==set(boats) and all(lanes[t][0]==boats[t][0] for t in boats)
                        and {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7))
                        and len(p)==1 and next(iter(p)) in COMBOS and next(iter(p.values()))>=70)
                if not normal:counts['unresolved_or_special']+=1;continue
                o=q.get((v,r),{})
                picks=candidates(base=Q[i,0],venue=Q[i,1],recent=Q[i,3],**o)
                counts.update(picks.keys()); counts['normal_races']+=1
                for k in o:counts[k]+=1
                rows.append((v,r,picks,COMBOS.index(next(iter(p))),next(iter(p.values()))/100))
            # All forecasts are computed before this day's learning. Results enter next day only.
            state.learn(d,entries,forecast,outcomes)
            days.append((d,rows))
        except (ValueError,OSError,KeyError,TypeError,IndexError) as e:
            errors.append({'date':str(d),'reason':str(e)})
    configs={'weekly_equal':Config(portfolio='equal'),'weekly_roi':Config(portfolio='roi'),
             'weekly_risk':Config(portfolio='risk'),'weekly_correlation':Config(),
             '14day_correlation':Config(period=14),'21day_correlation':Config(period=21),
             '28day_correlation':Config(period=28)}
    report=backtest(days,configs,eval_start)
    return {'from':str(first),'through':str(last),'evaluation_from':str(eval_start),
            'calendar_days_loaded':len(days),'missing_or_error_days':errors,'coverage':dict(counts),
            'status':'research only; historical source minute labels are scheduled-cutoff proxies; no exact live equivalence',
            'base':'existing Research global A, fixed architecture; daily prior-outcome learning; not production v0.3 replacement',
            'limitations':['No historical exhibition/weather probability adapter yet; methods remain absent, not imputed',
                           'Historical odds source only; public CSV not merged yet',
                           'No best variant selected from evaluation; report exploratory, future prospective validation required',
                           'Daily virtual allocation, no actual betting or live decisions'],
            **report}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--odds',type=Path,required=True)
    p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,3))
    p.add_argument('--eval-start',type=date.fromisoformat,default=date(2026,10,1));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();selftest()
    report=run(a.raw,a.odds,a.start,a.end,a.eval_start)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
