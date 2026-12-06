"""Ten-ticket odds-screen replay; research only, no actual wagering."""
import argparse,csv,gzip,json,math,hashlib
from collections import defaultdict,Counter
from datetime import date,timedelta
from pathlib import Path
from functools import lru_cache
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS,KEYS
def valid_odds(o):
    return set(o)==set(KEYS) and all(type(x) in (float,int) and math.isfinite(x) and x>0 for x in o.values())
MASK=np.eye(6)[np.array(COMBOS)-1].sum(1)
TICKETS=[np.flatnonzero(MASK@MASK[i]>=2).tolist() for i in range(20)]
assert all(len(t)==10 for t in TICKETS)
def run(raw,odds,start,end,out):
    S=defaultdict(lambda:[0,0,0,0,0]);coverage=Counter();missing=[];state=Research();rejected=Counter()
    def put(key,hit,pay,stake):
        z=S[key];z[0]+=1;z[1]+=stake;z[2]+=hit;z[3]+=pay;z[4]=max(z[4],pay)
    with gzip.open(out.with_name('ten_ticket_final_odds_grid_details.csv.gz'),'wt',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['date','venue','race','quality','gap_minutes','original','actual','max_odds','count_ge_9','count_ge_10','count_ge_15','rule','stake','paid','hit'])
        for i in range((end-start).days+1):
            d=start+timedelta(days=i);day=str(d);bp=raw/day/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(day);continue
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
            if not entries:continue
            fc=state.predict(entries,d,details=True);actuals=results(text(kp));best={}
            path=odds/(day+'.json.gz');mf=odds/(day+'.manifest.json')
            if path.exists() and mf.exists():
                rawbytes=path.read_bytes();meta=json.loads(mf.read_text())
                if meta.get('date')!=day or hashlib.sha256(rawbytes).hexdigest()!=meta.get('sha256'):raise ValueError('archive hash mismatch '+day)
                races=json.loads(gzip.decompress(rawbytes))['races']
                if len(races)!=meta['saved_races'] or len({(z['venue'],z['race']) for z in races})!=len(races):raise ValueError('race identity '+day)
                for z in races:
                    if z['date']!=day:raise ValueError('race date mismatch')
                    obs=[o['odds'] for o in z.get('series',{}).get('trio',{}).get('observations',[]) if o.get('final') is True and valid_odds(o.get('odds',{}))]
                    if obs and all(o==obs[0] for o in obs):best[z['venue'],z['race']]=obs[0]
                    elif obs:rejected['conflicting_final']+=1
            else:rejected['missing_odds_days']+=1
            for i,(v,r,b) in enumerate(entries):
                lanes,pay,_=actuals.get((v,r),({}, {},''));p=pay.get('３連複',{})
                if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):coverage['excluded']+=1;continue
                actual=tuple(sorted(t for t in lanes if lanes[t][1]<=3))
                if set(p)!={actual} or p[actual]<70:coverage['excluded']+=1;continue
                coverage['normal']+=1;orig=int(fc[2][i,3].argmax());tix=TICKETS[orig];hit=int(COMBOS.index(actual) in tix);paid=p[actual]*hit
                o=best.get((v,r))
                if o is None:continue
                if abs(o['-'.join(map(str,actual))]*100-p[actual])>1.01:
                    rejected['winner_payout_mismatch']+=1;continue
                q='final';coverage[q]+=1;a=[o[KEYS[j]] for j in tix];n9=sum(x>=9 for x in a);n10=sum(x>=10 for x in a);n15=sum(x>=15 for x in a)
                rules={'baseline10':tix,'A_ge10_count5':tix if n10>=5 else [],'B_ge10_count7':tix if n10>=7 else [],'C_all_ge10':tix if n10==10 else [],'D_mean_ge15':tix if sum(a)/10>=15 else [],'E_only_ge9':[j for j in tix if o[KEYS[j]]>=9],'F_only_ge10':[j for j in tix if o[KEYS[j]]>=10]}
                for name,tickets in rules.items():
                    if not tickets:continue
                    stake=100*len(tickets);h=int(COMBOS.index(actual) in tickets);payout=p[actual]*h
                    for scope in ('all',day[:7],'venue:'+str(v),'venue_month:'+str(v)+':'+day[:7],'oct_dec' if d.month>=10 else 'jan_sep'):put((q,scope,name),h,payout,stake)
                    w.writerow([day,v,r,q,'',KEYS[orig],'-'.join(map(str,actual)),max(a),n9,n10,n15,name,stake,payout,h])
            state.learn(d,entries,fc,actuals)
    result={}
    for k,(n,stake,h,p,mx) in S.items():result['|'.join(k)]={'races':n,'hits':h,'hit_rate':round(100*h/n,2),'stake':stake,'paid':p,'profit':p-stake,'roi':round(100*p/stake,2),'roi_without_max':round(100*(p-mx)/stake,2)}
    return {'start':str(start),'end':str(end),'coverage':dict(coverage),'missing':missing,'rejected':dict(rejected),'policy':'Same odds-free recent model original, 10-ticket candidate set with at least two overlaps, 100 yen per selected ticket, fixed and variable counts compared; FINAL odds only, retrospective screen using post-close information, not executable before close; full 20 odds and winning payout agreement required; actual payout for settlement.','results':result}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','odds','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));a=p.parse_args();j=run(a.raw,a.odds,a.start,a.end,a.output);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(j['coverage'])
