"""Retrospective weekly-36 rule replay. Separate from live ledger; no prospective claims."""
import sys,csv,json,hashlib,math
from pathlib import Path
from datetime import date,datetime,timedelta
from collections import defaultdict,Counter
from itertools import product
import numpy as np
pinned,research,data,live,csvroot=map(Path,sys.argv[1:])
gen=pinned/'generations'
sys.path.insert(0,str(gen/'v3.0-automation-repair-20261205'))
sys.path.insert(0,str(gen/'v3.0-weekly-live-20261205'))
import weekly,archives as parser
from connect_saved import C,O,KEY,REPORT_SHA,PARSER_SHA,features,digest
from collections import deque
assert digest(Path(parser.__file__))==PARSER_SHA
rp=gen/'v3.0/quant_v3_report.json';assert digest(rp)==REPORT_SHA
report=json.loads(rp.read_text())
lo=date(2026,11,10);end=date(2026,12,8)
keys={'odds3f':{KEY(c) for c in C},'odds3t':{KEY(c) for c in O}}
def archive(d,k):
    name=f'{k}{d:%y%m%d}.lzh'
    paths=[x/'raw'/str(d)/name for x in (research,data)]
    found=[x for x in paths if x.is_file()]
    if not found:return None
    if any(digest(x)!=digest(found[0]) for x in found):raise ValueError('conflicting archive '+name)
    return found[0]
def valid_odds(o,m):
    return set(o)==keys[m] and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in o.values())
def csv_obs(d):
    obs=defaultdict(list)
    for m,folder,prefix in [('odds3f','od1','3連複_'),('odds3t','od3','3連単_')]:
        p=csvroot/folder/f'{d:%Y}'/f'{d:%m}'/(f'{d:%d}'+'.csv')
        if not p.exists():continue
        with p.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                try:
                    v,r=int(row['レース場']),int(row['レース回'].rstrip('R'))
                    if row['レース日']!=str(d) or row['レースコード']!=f'{d:%Y%m%d}{v:02}{r:02}':continue
                    cut=datetime.fromisoformat(str(d)+'T'+row['締切時刻']+':00+09:00');at=datetime.fromisoformat(row['取得日時'])
                    if not 9<=(cut-at).total_seconds()/60<=12:continue
                    o={k[len(prefix):].replace('=','-'):float(x) for k,x in row.items() if k.startswith(prefix)}
                    if valid_odds(o,m):obs[(v,r,m)].append((cut,at,o))
                except (KeyError,ValueError,TypeError):continue
    return obs
def input_pair(d,v,r,obs):
    key=f'{v:02}-{r:02}';root=live/'live'/str(d);options=[]
    sp=root/'schedule.json'
    if sp.exists():
        sch=json.loads(sp.read_text()).get('races',{}).get(key,{})
        for p in sorted((root/'timed'/key).glob('*.json')):
            try:
                x=json.loads(p.read_text());cut=datetime.fromisoformat(x['deadline'])
                if cut.date()!=d or sch.get('deadline_jst')!=cut.strftime('%H:%M'):continue
                times=[];pubs=[]
                for m in keys:
                    a=x['pages'][m];at=datetime.fromisoformat(a['fetched_at']);pub=datetime.fromisoformat(a['publisher_at'])
                    if a.get('status')!='saved' or a.get('final') or a.get('is_final') or not pub<=at<cut or not 9<=(cut-at).total_seconds()/60<=12 or not valid_odds(a['odds'],m):raise ValueError('invalid')
                    times.append(at);pubs.append(pub)
                if abs((times[0]-times[1]).total_seconds())>120 or abs((pubs[0]-pubs[1]).total_seconds())>120:continue
                options.append((abs((cut-max(times)).total_seconds()-600),0,max(times),x,'saved_live'))
            except (KeyError,ValueError,TypeError):continue
    for (cf,tf,of),(ct,tt,ot) in product(obs[(v,r,'odds3f')],obs[(v,r,'odds3t')]):
        if cf!=ct or abs((tf-tt).total_seconds())>120:continue
        if sp.exists() and sch and sch.get('deadline_jst')!=cf.strftime('%H:%M'):continue
        x={'deadline':cf.isoformat(),'pages':{'odds3f':{'odds':of},'odds3t':{'odds':ot}}}
        options.append((abs((cf-max(tf,tt)).total_seconds()-600),1,max(tf,tt),x,'timestamped_csv'))
    if not options:return None
    return min(options,key=lambda x:x[:3])
hist=defaultdict(lambda:deque(maxlen=20));rows=[];daily={};missing=[];stopped=False;d=date(2026,5,1)
while d<end:
    b,k=archive(d,'B'),archive(d,'K')
    if b is None or k is None:
        missing.append(str(d));stopped=True
    if stopped:
        if d>=lo:daily[str(d)]={'status':'missing_archive_or_prior_continuity'}
        d+=timedelta(days=1);continue
    pp=parser.program(parser.text(b));rr=parser.results(parser.text(k))
    if not pp or not rr:raise ValueError('empty archive '+str(d))
    pending=[];counts=Counter()
    obs=csv_obs(d) if d>=lo else None
    for (v,r),(lanes,pay,_) in sorted(rr.items()):
        boats=pp.get((v,r),{})
        if parser.validate(boats,lanes,pay)!='分析対象':continue
        if d>=lo:
            counts['ordinary']+=1
            pair=input_pair(d,v,r,obs)
            if pair is None:counts['no_verified_pair']+=1
            else:
                _,_,at,rec,source=pair
                c=weekly.candidates(features(boats,v,hist),v,rec,report)
                assert len(c)==36
                w,y=next(iter(pay['３連複'].items()))
                rows.append(dict(date=str(d),venue=v,race=r,candidates=c,winner=KEY(tuple(sorted(w))),payout=y,source=source,quote_at=at.isoformat(),cutoff=rec['deadline'],replay_only=True))
                counts[source]+=1
        for a in range(1,7):pending.append(((v,boats[a][0]),(lanes[a][3],(a,lanes[a][1]))))
    for key,val in pending:hist[key].append(val)
    if d>=lo:daily[str(d)]=dict(counts)
    d+=timedelta(days=1)
plan=weekly.select(rows,end)
plan.update(replay_only=True,production_eligible=False,missing_archive_days=missing,coverage_days=sum(bool(x.get('saved_live',0)+x.get('timestamped_csv',0)) for x in daily.values()))
out={'replay_only':True,'production_eligible':False,'scope':[str(lo),str(end-timedelta(days=1))],'n':len(rows),'daily':daily,'plan':plan,'limitations':['Reconstructed after event, not actual forecasts','Archived program publication timestamp not proven','Strict 9–12 minute quote windows, two markets paired within 120 seconds','No future results used for features; missing B/K breaks continuity','No live plan replacement; separate replay research only']}
Path('weekly-replay-report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
Path('weekly-replay-candidates.json').write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False))
print(json.dumps(out,ensure_ascii=False))
