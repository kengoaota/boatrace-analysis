"""Independent odds-free reference predictions. Never sends bets or changes production."""
import argparse,json,re
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import numpy as np
from scripts.replay_no_odds_short_meta import ledger,fit,scores,START
from scripts.replay_no_odds_venue import ORDERS,GROUP,NAMES,COMBOS
JST=timezone(timedelta(hours=9))
def now():return datetime.now(JST)
def read(p):return json.loads(p.read_text())
def parse(doc):
    boats={}
    for tab in doc.get('tables',[]):
        for row in tab:
            if len(row)<8:continue
            lane=row[0].translate(str.maketrans('１２３４５６','123456')).strip()
            if lane not in ('1','2','3','4','5','6'):continue
            m=re.match(r'\s*(\d{4})\s*/\s*(A1|A2|B1|B2)',row[2])
            if not m:continue
            try:
                b=(int(m[1]),m[2],float(row[4].split()[0]),float(row[5].split()[0]),float(row[6].split()[1]),float(row[7].split()[1]))
                if not all(np.isfinite(x) for x in b[2:]):continue
                boats[int(lane)]=b
            except (ValueError,IndexError):continue
    return boats
def run(raw,live,day,monthly):
    a,_,_,missing,coverage,state,gc,lc=ledger(raw,START,day-timedelta(days=1),True)
    c=np.concatenate([np.zeros_like(a[:1]),a.cumsum(axis=0)])
    t=len(a);w=t-t%7
    # Reuse the predeclared weekly model; monthly model uses stored December forecasts.
    plans={}
    for k,market in enumerate(('3f','3t')):
        beta=fit(c,w,k)
        weekly=scores(c,w,k,beta) if beta is not None else {}
        mon={int(r['v'])-1:(r['pred'],NAMES.index(r['m'])) for r in monthly['markets'][market]['predictions'] if r['month']==str(day)[:7]}
        plans[k]={'weekly':{v:opts[0] for v,opts in weekly.items() if opts},'monthly':mon}
    saved=read(live/'predictions_latest.json')
    entries=[];info=[]
    for r in saved['races']:
        if r.get('status')=='cancelled':continue
        key=r['key']
        try:
            cut=datetime.fromisoformat(str(day)+'T'+r['deadline_jst']+':00+09:00')
            if cut<=now():continue
            p=live/'recovery_entries'/f'{key}.json'
            if not p.exists():continue
            doc=read(p)
            observed=datetime.fromisoformat(doc['fetched_at'])
            if doc.get('status')!='saved' or observed>=cut or observed>now() or observed.date()!=day:continue
            if f'jcd={r["venue"]:02d}' not in doc.get('source','') or f'rno={r["race"]}' not in doc.get('source',''):continue
            boats=parse(doc)
            if set(boats)!=set(range(1,7)):continue
            entries.append((r['venue'],r['race'],boats));info.append((key,cut,observed))
        except (ValueError,KeyError,TypeError):continue
    out=[]
    if entries:
        forecast=state.predict(entries,day,details=True);Q=forecast[2]
        for i,(v,r,b) in enumerate(entries):
            key,cut,observed=info[i]
            stamp=now()
            if stamp>=cut:continue
            q=[Q[i,0],Q[i,1],Q[i,2],Q[i,3],Q[i].mean(axis=0)]
            cond=lc[v-1]+30*gc/np.bincount(GROUP,weights=gc,minlength=20)[GROUP]
            cond=cond/np.bincount(GROUP,weights=cond,minlength=20)[GROUP]
            preds={}
            for k,market in enumerate(('3f','3t')):
                preds[market]={}
                for typ,plan in plans[k].items():
                    if v-1 not in plan:continue
                    score,m=plan[v-1]
                    prob=q[m] if m<5 else q[2]
                    arr=prob if k==0 else prob[GROUP]*cond
                    combs=COMBOS if k==0 else ORDERS
                    idx=0 if m==5 else int(arr.argmax())
                    combo=(1,2,3) if m==5 else combs[idx]
                    idx=combs.index(combo)
                    preds[market][typ]={'method':NAMES[m],'combination':'-'.join(map(str,combo)),'raw_probability':float(arr[idx]),'venue_score':round(float(score),2),'quality':'research_reference'}
            out.append({'key':key,'venue':v,'race':r,'cutoff':cut.isoformat(),'entry_at':observed.isoformat(),'calculated_at':stamp.isoformat(),'predictions':preds})
    return {'date':str(day),'generated_at':now().isoformat(),'history_requested_through':str(day-timedelta(days=1)),'missing_history':missing,'coverage':coverage,'policy':'Reference only. Monthly scores from frozen retrospective December forecast; weekly scores from completed prior 7-day targets. Per-venue outputs are candidates, not the validated top-one portfolio. No live odds, no formal purchase decision. No results from forecast day used.','races':out}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--live',type=Path,required=True);p.add_argument('--monthly',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();day=now().date()
    j=run(a.raw,a.live,day,read(a.monthly));a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print('research candidates',len(j['races']),'missing history',j['missing_history'])
