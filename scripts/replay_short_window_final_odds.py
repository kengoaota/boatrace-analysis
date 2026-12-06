"""Short-window selection on retrospective final-odds virtual settlements.
No actual wagers. All venue/rule selections locked before the day's results."""
import argparse,csv,gzip,json
from collections import defaultdict,deque
from datetime import date,timedelta
from pathlib import Path
import numpy as np

RULES=('baseline10','A_ge10_count5','B_ge10_count7','C_all_ge10','D_mean_ge15','E_only_ge9','F_only_ge10')
WINDOWS=[('d',n) for n in (3,7,14,21,28)]+[('r',n) for n in (10,20,30,50)]
MODES=('roi90','roi100','robust90','robust100','rising90','reversal90','odds_shift90')
CONFIGS=[(kind,n,mode) for kind,n in WINDOWS for mode in MODES]
def stats(z):
    n,stake,paid,hits,mx=map(int,z)
    return dict(races=n,stake=stake,paid=paid,hits=hits,profit=paid-stake,hit_rate=round(100*hits/n,2) if n else None,roi=round(100*paid/stake,2) if stake else None,roi_without_max=round(100*(paid-mx)/stake,2) if stake else None)
def empty():return [0,0,0,0,0]
def merge(z,rows):
    for stake,paid,hit in rows:
        z[0]+=1;z[1]+=stake;z[2]+=paid;z[3]+=hit;z[4]=max(z[4],paid)
def agg(rows):
    z=empty();merge(z,[(a[1],a[2],a[3]) for a in rows]);return z
def roi(z):return 100*z[2]/z[1] if z[1] else 0
def robust(z):return 100*(z[2]-z[4])/z[1] if z[1] else 0
def windows(h,kind,n,day):
    a=list(h)
    if kind=='r':
        return a[-n:],a[-2*n:-n],n
    low=day-timedelta(days=n);older=day-timedelta(days=2*n)
    return [z for z in a if z[0]>=low],[z for z in a if older<=z[0]<low],max(10,n*2)
def run(path):
    daily=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    distributions=defaultdict(lambda:defaultdict(list))
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            d=date.fromisoformat(row['date']);v=int(row['venue']);r=int(row['race']);rule=row['rule']
            if rule not in RULES:continue
            daily[d][v][rule].append((r,int(row['stake']),int(row['paid']),int(row['hit'])))
            if rule=='baseline10':distributions[d][v].append((r,int(row['count_ge_10'])))
    h=defaultdict(lambda:deque(maxlen=900));od=defaultdict(lambda:deque(maxlen=900))
    totals=defaultdict(empty);selection_count=defaultdict(int);target=[]
    # Maintain all fixed-rule virtual histories, not only previously selected rules.
    for d in sorted(daily):
        for v,rr in sorted(daily[d].items()):
            values={}
            for kind,n in WINDOWS:
                dn,do,m=windows(od[v],kind,n,d)
                odds_new=sum(z[1] for z in dn)/len(dn) if dn else None
                odds_old=sum(z[1] for z in do)/len(do) if do else None
                for rule in RULES:
                    a,b,min_n=windows(h[v,rule],kind,n,d)
                    if len(a)<min_n:continue
                    z=agg(a);old=agg(b);newroi=roi(z);oldroi=roi(old)
                    # All scores are computed from historical settled rows.
                    score=(z[2]+0.75*100*20)/(z[1]+100*20)*100
                    for mode in MODES:
                        ok=False
                        if mode=='roi90':ok=newroi>=90
                        elif mode=='roi100':ok=newroi>=100
                        elif mode=='robust90':ok=robust(z)>=90
                        elif mode=='robust100':ok=robust(z)>=100
                        elif mode=='rising90':ok=len(b)>=min_n and newroi>=90 and newroi>=oldroi+10
                        elif mode=='reversal90':ok=len(b)>=min_n and oldroi<80 and newroi>=90 and newroi>=oldroi+20
                        elif mode=='odds_shift90':ok=len(b)>=min_n and newroi>=90 and len(dn)>=min_n and len(do)>=min_n and odds_new is not None and odds_old is not None and abs(odds_new-odds_old)>=0.5
                        if not ok:continue
                        key=(kind,n,mode)
                        rank=(score,rule)
                        if key not in values or rank>values[key][0]:values[key]=(rank,rule,newroi)
            for (kind,n,mode),(_,rule,prior) in values.items():
                name=f'{kind}{n}_{mode}';selection_count[name]+=1
                current=rr.get(rule,[])
                if not current:continue
                rows=[x[1:] for x in current]
                period='dev' if d.month<10 else 'eval'
                for scope in ('all',period,str(d)[:7],f'v:{v}',f'v:{v}:{period}',f'vm:{v}:{str(d)[:7]}'):merge(totals[name,scope],rows)
                if (v==24 and d.month==12) or (v==16 and d.month==11):
                    target.append(dict(date=str(d),venue=v,config=name,rule=rule,prior_roi=round(prior,2),**stats(agg([(d,*x) for x in rows]))))
            # Only now make this day's actual results available to the next day.
            for rule,rows in rr.items():
                for r,stake,paid,hit in sorted(rows):h[v,rule].append((d,stake,paid,hit))
            for r,x in sorted(distributions[d][v]):od[v].append((d,x))
    result={'|'.join(k):stats(z) for k,z in totals.items()}
    def get(name,scope):return result.get(f'{name}|{scope}',stats(empty()))
    summaries=[]
    for k,n,m in CONFIGS:
        name=f'{k}{n}_{m}';summaries.append(dict(config=name,selected_venue_days=selection_count[name],all=get(name,'all'),development=get(name,'dev'),evaluation=get(name,'eval')))
    eligible=[z for z in summaries if z['development']['races']>=100]
    chosen=max(eligible,key=lambda z:z['development']['roi_without_max']) if eligible else None
    # Per-venue configuration is independently chosen using Jan-Sep only.
    venue_choice={}
    for v in range(1,25):
        opts=[(z['config'],get(z['config'],f'v:{v}:dev')) for z in summaries]
        opts=[(name,z) for name,z in opts if z['races']>=50 and z['roi_without_max']>=100]
        if opts:
            name,z=max(opts,key=lambda x:(x[1]['roi_without_max'],x[0]));venue_choice[str(v)]={'config':name,'development':z,'evaluation':get(name,f'v:{v}:eval')}
    return dict(policy='Retrospective FINAL odds only. Venue and rule locked each day from prior settled dates. Calendar windows minimum max(10,2*days) eligible rows; race windows last N eligible rows. Ranking shrinks ROI toward 75%; thresholds 90 or 100. Robust removes largest payout. Reversal requires previous window below 80 and rise >=20pp. Odds shift uses historical count of odds >=10 only; exploratory association not proof of causality. Jan-Sep development, Oct-Dec evaluation. No same-day results used.',days=len(daily),baseline_races=sum(len(rr.get('baseline10',[])) for vv in daily.values() for rr in vv.values()),summaries=summaries,development_choice=chosen,venue_choices=venue_choice,results=result,target_selections=target)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--details',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    j=run(a.details);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print('baseline',j['baseline_races'],'development choice',j['development_choice'])
