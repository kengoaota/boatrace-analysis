"""Descriptive rank movement research; no live recommendations or model promotion."""
import argparse,csv,gzip,hashlib,json
from collections import defaultdict,Counter,deque
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
from scripts.replay_three_models import complete,KEYS,TKEYS,cutoff_map
from scripts.replay_venue_v4 import Research,program,results,text,COMBOS,ORDER,GROUP,START,END,EXCLUDE,prior_weights
from scripts.replay_popularity_rank import stats,add,output
from model.venue_research import minute
SLOTS=(20,15,10,8)
def keep(out,k,g,a):
    # As-of snapshot, never later than its nominal time. At most 2 min older.
    for slot in SLOTS:
        if slot*60<=g<=slot*60+120:
            old=out[k].get(slot)
            if old is None or g<old[0]:out[k][slot]=(g,a)
def csv_series(root,d,cutoffs):
    out=defaultdict(dict)
    for typ,pre,keys,k in [('od1','3連複_',KEYS,'3f'),('od3','3連単_',TKEYS,'3t')]:
        path=root/typ/str(d.year)/f'{d.month:02}'/f'{d.day:02}.csv'
        if not path.is_file():continue
        with path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                try:
                    v=int(row['レース場']);r=int(row['レース回'].rstrip('R'));t=datetime.fromisoformat(row['取得日時']);c=datetime.fromisoformat(str(d)+'T'+row['締切時刻']+':00+09:00')
                    if row['レースコード']!=d.strftime('%Y%m%d')+f'{v:02}{r:02}' or row['レース日']!=str(d) or cutoffs.get((v,r))!=row['締切時刻']:continue
                    g=(c-t).total_seconds()
                    if not 480<=g<=1320:continue
                    a=complete({x[len(pre):].replace('=','-'):y for x,y in row.items() if x.startswith(pre)},keys)
                    if a is not None:keep(out,(v,r,k),g,a)
                except (ValueError,TypeError,KeyError):continue
    return out
def proxy_series(root,d,cutoffs):
    out=defaultdict(dict);f=root/f'{d}.json.gz';m=root/f'{d}.manifest.json'
    if not f.is_file() or not m.is_file():return out
    data=f.read_bytes();meta=json.loads(m.read_text())
    if meta.get('date')!=str(d) or hashlib.sha256(data).hexdigest()!=meta.get('sha256'):raise ValueError(f'bad hash {d}')
    rr=json.loads(gzip.decompress(data))['races']
    if len(rr)!=meta['saved_races'] or len({(r['venue'],r['race']) for r in rr})!=len(rr):raise ValueError(f'bad race ids {d}')
    for r in rr:
        v,n=r['venue'],r['race'];c=minute(cutoffs.get((v,n)))
        if r['date']!=str(d):raise ValueError('bad race date')
        if c is None or minute(r.get('source_race_time'))!=c:continue
        for typ,keys,k in [('trio',KEYS,'3f'),('tierce',TKEYS,'3t')]:
            for o in r.get('series',{}).get(typ,{}).get('observations',[]):
                t=minute(o.get('time'))
                if t is None or o.get('final'):continue
                g=(c-t)*60
                if not 480<=g<=1320:continue
                a=complete(o.get('odds',{}),keys)
                if a is not None:keep(out,(v,n,k),g,a)
    return out
def ranks(x):
    o=np.argsort(x,kind='stable');r=np.empty(len(o),int);r[o]=np.arange(1,len(o)+1);return r
def move(x):
    return 'up3plus' if x>=3 else 'up1to2' if x>0 else 'down3plus' if x<=-3 else 'down1to2' if x<0 else 'stable'
def main(a):
    state=Research();hist=defaultdict(deque);freq=np.zeros((24,120));gf=np.zeros(120);tot=defaultdict(stats);cov=Counter();missing=[]
    for di in range((END-START).days+1):
        d=START+timedelta(days=di);bp=a.raw/str(d)/f"B{d:%y%m%d}.lzh";kp=bp.with_name("K"+bp.name[1:])
        if not bp.is_file() or not kp.is_file():missing.append(str(d));continue
        src=text(bp);pp=program(src);out=results(text(kp));cut=cutoff_map(src)
        ee=[(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))]
        if not ee:continue
        f=state.predict(ee,d,details=True);Q=f[2]
        datasets={} if d in EXCLUDE else {'timestamp_csv':csv_series(a.public,d,cut),'minute_proxy':proxy_series(a.proxy,d,cut)}
        w={(v,k):prior_weights(hist[v,k],d) for v in range(1,25) for k in ('3f','3t')}
        loss=defaultdict(lambda:np.zeros(5));count=Counter();pending=[]
        for i,(v,r,b) in enumerate(ee):
            lanes,pay,_=out.get((v,r),({}, {},''))
            if set(lanes)!=set(b) or any(lanes[t][0]!=b[t][0] for t in b) or {x[1] for x in lanes.values() if isinstance(x[1],int)}!=set(range(1,7)):continue
            p3=pay.get('３連複',{});pt=pay.get('３連単',{})
            if len(p3)!=1 or len(pt)!=1:continue
            c3=next(iter(p3));ct=next(iter(pt))
            if c3 not in COMBOS or ct not in ORDER or tuple(sorted(ct))!=c3 or min(next(iter(p3.values())),next(iter(pt.values())))<70:continue
            ys={'3f':COMBOS.index(c3),'3t':ORDER.index(ct)};ps={'3f':next(iter(p3.values())),'3t':next(iter(pt.values()))}
            base=Q[i];q3=np.stack([*base,base.mean(0)]);g=gf+10;local=freq[v-1]+30*g/np.bincount(GROUP,weights=g,minlength=20)[GROUP];cond=local/np.bincount(GROUP,weights=local,minlength=20)[GROUP]
            for k,z in {'3f':q3,'3t':q3[:,GROUP]*cond}.items():
                y=ys[k];p=ps[k];loss[v,k]-=np.log(np.maximum(z[:,y],1e-12));count[v,k]+=1
                ai=np.argsort(-(w[v,k]@z),kind='stable')[:3]
                for ds,series in datasets.items():
                    ss=series.get((v,r,k),{});rk={s:ranks(a) for s,(_,a) in ss.items()}
                    for s in ss:cov[ds,k,'slot'+str(s)]+=1
                    if set(SLOTS)<=set(ss) and len({ss[s][0] for s in SLOTS})==4:cov[ds,k,'all_four']+=1
                    scopes=('all','month:'+str(d)[:7],'venue:'+str(v))
                    for early,late in ((20,15),(20,10),(20,8),(15,10),(15,8),(10,8)):
                        if early not in ss or late not in ss or ss[early][0]<=ss[late][0]:continue
                        label=f'{early}-{late}';cov[ds,k,label]+=1
                        for ar,j in enumerate(ai,1):
                            m=move(int(rk[early][j]-rk[late][j]));mr=int(rk[late][j]);o=ss[late][1][j]
                            for scope in scopes:
                                add(tot[ds,k,label,scope,f'ai{ar}:all'],j==y,p,o)
                                add(tot[ds,k,label,scope,f'ai{ar}:{m}'],j==y,p,o)
                                # Conditional comparisons by later popularity band, not optimized.
                                band='1-3' if mr<=3 else '4-6' if mr<=6 else '7-10' if mr<=10 else '11-20' if mr<=20 else '21plus'
                                add(tot[ds,k,label,scope,f'ai{ar}:{band}:{m}'],j==y,p,o)
                    for slot in ss:
                        if slot!=10:continue
                        for ar,j in enumerate(ai,1):
                            mr=int(rk[slot][j]);o=ss[slot][1][j]
                            if (k,ar,mr) not in [('3f',3,10),('3f',3,9),('3f',2,5),('3t',1,9),('3t',3,13),('3t',2,6)]:continue
                            for scope in scopes:add(tot[ds,k,'cross10',scope,f'{ar}:{mr}'],j==y,p,o)
            pending.append((v,ys['3t']))
        for key,n in count.items():
            hist[key].append((d,n,loss[key]))
            while hist[key] and hist[key][0][0]<d-timedelta(days=56):hist[key].popleft()
        for v,y in pending:freq[v-1,y]+=1;gf[y]+=1
        state.learn(d,ee,f,out)
        if di%30==0:print(str(d),flush=True)
    report={'period':[str(START),str(END)],'missing_days':missing,'coverage':{'|'.join(k):v for k,v in cov.items()},'policy':['Descriptive only; no optimization or live selection.','As-of slots 0-120 seconds older; no later observations; same source within pair.','Minute-label proxies separate from full timestamps; scheduled cutoff, not proof actual cutoff.','Prior-day AI rank. Movement category predetermined; same odds ties stable index.','Previously examined historical data, not independent future validation.'],'results':{}}
    for (ds,k,label,scope,m),z in tot.items():report['results'].setdefault(ds,{}).setdefault(k,{}).setdefault(label,{}).setdefault(scope,{})[m]=output(z)
    a.output.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':'))+'\n')
    print(json.dumps(report['coverage'],ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','public','proxy','output'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
