"""Ten-ticket odds-screen replay; research only, no actual wagering."""
import argparse,csv,gzip,json,math
from collections import defaultdict,Counter
from datetime import date,timedelta
from pathlib import Path
from functools import lru_cache
import numpy as np
from model.archives import program,results,text
from model.venue_research import Research,COMBOS,KEYS
from scripts.integrate_annual_coverage import official,csv_rows,proxy_rows,live_rows,valid_odds
MASK=np.eye(6)[np.array(COMBOS)-1].sum(1)
TICKETS=[np.flatnonzero(MASK@MASK[i]>=2).tolist() for i in range(20)]
assert all(len(t)==10 for t in TICKETS)
@lru_cache(maxsize=8)
def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
@lru_cache(maxsize=4)
def read_proxy(path):
    with gzip.open(path,'rt') as f:return {(r['venue'],r['race']):r for r in json.load(f)['races']}
def quote(rec,public,odds,live):
    v,r,s,k,q,gap,source,i=rec
    if q=='minute_proxy':return read_proxy(str(odds/source))[v,r]['series']['trio']['observations'][i]['odds']
    if source.startswith('od1/'):
        row=read_csv(str(public/source))[i-2]
        return {key:float(row['3連複_'+key.replace('-','=')]) if '3連複_'+key.replace('-','=') in row else float(row['3連複_'+key]) for key in KEYS}
    return json.loads((live/source).read_text())['pages']['odds3f']['odds']
def run(raw,odds,public,live,start,end,out):
    S=defaultdict(lambda:[0,0,0,0,0]);coverage=Counter();missing=[];state=Research();rejected=Counter()
    def put(key,hit,pay):
        z=S[key];z[0]+=1;z[1]+=1000;z[2]+=hit;z[3]+=pay;z[4]=max(z[4],pay)
    with gzip.open(out.with_name('ten_ticket_odds_screen_details.csv.gz'),'wt',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['date','venue','race','quality','gap_minutes','original','actual','max_odds','count_ge_9','count_ge_10','count_ge_15','rule','stake','paid','hit'])
        for i in range((end-start).days+1):
            d=start+timedelta(days=i);day=str(d);bp=raw/day/f'B{d:%y%m%d}.lzh';kp=bp.with_name('K'+bp.name[1:])
            if not bp.exists() or not kp.exists():missing.append(day);continue
            entries=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(program(text(bp)).items()) if set(b)==set(range(1,7))]
            if not entries:continue
            fc=state.predict(entries,d,details=True);actuals=results(text(kp));cutoffs,_=official(raw,day)
            records=csv_rows(public,day,cutoffs,rejected)+proxy_rows(odds,day,cutoffs,rejected)+live_rows(live,day,cutoffs,rejected)
            best={}
            for rec in records:
                v,r,s,k,q,gap,source,idx=rec
                if s!=10 or k!='trio':continue
                key=(v,r,q);rank=(abs(gap-10),-gap,source,idx)
                if key not in best or rank<best[key][0]:best[key]=(rank,rec)
            for i,(v,r,b) in enumerate(entries):
                lanes,pay,_=actuals.get((v,r),({}, {},''));p=pay.get('３連複',{})
                if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values()}!=set(range(1,7)):coverage['excluded']+=1;continue
                actual=tuple(sorted(t for t in lanes if lanes[t][1]<=3))
                if set(p)!={actual} or p[actual]<70:coverage['excluded']+=1;continue
                coverage['normal']+=1;orig=int(fc[2][i,3].argmax());tix=TICKETS[orig];hit=int(COMBOS.index(actual) in tix);paid=p[actual]*hit
                for q in ('exact_timestamp','minute_proxy'):
                    obj=best.get((v,r,q))
                    if not obj:continue
                    rec=obj[1]
                    try:o=quote(rec,public,odds,live)
                    except (ValueError,KeyError,IndexError,TypeError,FileNotFoundError):rejected['quote_unreadable']+=1;continue
                    if not valid_odds(o,'trio'):rejected['quote_invalid']+=1;continue
                    coverage[q]+=1;a=[o[KEYS[j]] for j in tix];n9=sum(x>=9 for x in a);n10=sum(x>=10 for x in a);n15=sum(x>=15 for x in a)
                    rules={'A_all':True,'B_any9':n9>0,'C_any10':n10>0,'D_any15':n15>0,'E_three10':n10>=3}
                    for name,ok in rules.items():
                        if not ok:continue
                        for scope in ('all',day[:7],'venue:'+str(v),'venue_month:'+str(v)+':'+day[:7],'oct_dec' if d.month>=10 else 'jan_sep'):put((q,scope,name),hit,paid)
                        w.writerow([day,v,r,q,rec[5],KEYS[orig],'-'.join(map(str,actual)),max(a),n9,n10,n15,name,1000,paid,hit])
            state.learn(d,entries,fc,actuals)
    result={}
    for k,(n,stake,h,p,mx) in S.items():result['|'.join(k)]={'races':n,'hits':h,'hit_rate':round(100*h/n,2),'stake':stake,'paid':p,'profit':p-stake,'roi':round(100*p/stake,2),'roi_without_max':round(100*(p-mx)/stake,2)}
    return {'start':str(start),'end':str(end),'coverage':dict(coverage),'missing':missing,'rejected':dict(rejected),'policy':'Same odds-free recent model original, 10 tickets with at least two overlaps, 100 yen each; pre-cutoff 9–12 minute snapshots; exact and proxy cohorts kept separate (may overlap), no final odds, no retrospective selection; actual payout for settlement.','results':result}
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','odds','public','live','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',type=date.fromisoformat,default=date(2026,1,1));p.add_argument('--end',type=date.fromisoformat,default=date(2026,12,5));a=p.parse_args();j=run(a.raw,a.odds,a.public,a.live,a.start,a.end,a.output);a.output.write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n');print(j['coverage'])
