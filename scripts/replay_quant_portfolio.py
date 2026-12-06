"""Chronological archived replay; separate from the live validated prediction feed."""
import argparse
from collections import Counter
from datetime import date,datetime,timedelta
import gzip,hashlib,json,math,re
from pathlib import Path
from model.archives import program,results,text,DIGITS
from model.venue_research import Research,KEYS,COMBOS,minute
from model.adaptive_portfolio import candidates
from model.quant_portfolio import Quant,compare,selftest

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

def replay_record(d,v,r,picks,qpick,winner,payout,inputs):
    # Keep the unconstrained model output and the observed result separate.
    return dict(date=str(d),venue=v,race=r,market="3f",
                model="quant-v2.0",provenance="chronological_archive_replay",
                combination=KEYS[qpick],result=KEYS[winner],
                result_payout=int(payout),stake=100,paid=int(payout) if qpick==winner else 0,
                hit=int(qpick==winner),odds_inputs=sorted(inputs),
                source_time="scheduled_cutoff_minute_proxy" if inputs else "no_odds",
                candidate_choices={k:KEYS[j] for k,j in picks.items() if isinstance(j,(int,)) or hasattr(j,"__index__") if 0<=j<len(KEYS)})
def run(raw,odds,first,last,eval_start,ledger=None):
    state=Research(); quant=Quant(); days=[]; counts=Counter(); errors=[]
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
            Q=forecast[2]; rows=[]; quant.begin(d)
            for i,(v,r,boats) in enumerate(entries):
                lanes,pay,_=outcomes.get((v,r),({}, {},''))
                p=pay.get('３連複',{})
                normal=(set(lanes)==set(boats) and all(lanes[t][0]==boats[t][0] for t in boats)
                        and {x[1] for x in lanes.values() if isinstance(x[1],int)}==set(range(1,7))
                        and len(p)==1 and next(iter(p)) in COMBOS and next(iter(p.values()))>=70)
                if not normal:counts['unresolved_or_special']+=1;continue
                o=q.get((v,r),{})
                inputs=dict(base=Q[i,0],venue=Q[i,1],recent=Q[i,3],**o)
                picks=candidates(**inputs)
                qpick,factors=quant.forecast(v,**inputs)
                quant.record(v,factors,COMBOS.index(next(iter(p))))
                counts.update(picks.keys()); counts['normal_races']+=1
                for k in o:counts[k]+=1
                rows.append((v,r,picks,qpick,COMBOS.index(next(iter(p))),next(iter(p.values()))/100))
                if ledger is not None:
                    rec=replay_record(d,v,r,picks,qpick,COMBOS.index(next(iter(p))),next(iter(p.values())),o)
                    ledger.write(json.dumps(rec,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
            # All forecasts are computed before this day's learning. Results enter next day only.
            state.learn(d,entries,forecast,outcomes)
            quant.settle(); days.append((d,rows))
        except (ValueError,OSError,KeyError,TypeError,IndexError) as e:
            raise RuntimeError(f'replay failed on {d}') from e
    report=compare(days,eval_start)
    return {'from':str(first),'through':str(last),'evaluation_from':str(eval_start),
            'calendar_days_loaded':len(days),'missing_or_error_days':errors,'coverage':dict(counts),
            'status':'research only; historical source minute labels are scheduled-cutoff proxies; no exact live equivalence',
            'base':'existing Research global A, fixed architecture; daily prior-outcome learning; not production v0.3 replacement',
            'limitations':['No historical exhibition/weather probability adapter yet; methods remain absent, not imputed',
                           'Historical odds source only; public CSV not merged yet',
                           'Quant factors fixed in advance of this replay, but this is an exploratory period already examined for V1; prospective validation required',
                           'Daily virtual allocation, no actual betting or live decisions'],
            **report}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--odds',type=Path,required=True)
    p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,3))
    p.add_argument('--eval-start',type=date.fromisoformat,default=date(2026,10,1));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ledger',type=Path)
    a=p.parse_args();selftest()
    test=replay_record(date(2026,1,1),1,1,{"BASE":0},0,0,250,{})
    assert test["paid"]==250 and test["hit"]==1 and test["combination"]==KEYS[0]
    if a.ledger:
        import io
        with a.ledger.open("wb") as target:
            with gzip.GzipFile(filename="",fileobj=target,mode="wb",mtime=0) as gz:
                with io.TextIOWrapper(gz,encoding="utf-8",newline="\n") as ledger:
                    report=run(a.raw,a.odds,a.start,a.end,a.eval_start,ledger)
        report["ledger_provenance"]="Retrospective model replay, not actual historical forecasts; result is evaluation only; flat original candidate, not portfolio selection."
    else:
        report=run(a.raw,a.odds,a.start,a.end,a.eval_start)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
