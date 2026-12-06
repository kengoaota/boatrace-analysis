"""Read-only annual coverage integration. Third-party raw data stays at its origin.
Records exact timestamps separately from historical minute-label proxies.
Never changes source data or invents missing observations.
"""
import argparse, csv, datetime as dt, gzip, hashlib, itertools, json, math, re
from pathlib import Path
from collections import defaultdict, Counter
from model.archives import text, DIGITS, program, results
JST=dt.timezone(dt.timedelta(hours=9))
SLOTS={20:(18,22),15:(13,17),10:(9,12),0:(0.000001,1440)}
KEYS={'trio':{'-'.join(map(str,x)) for x in itertools.combinations(range(1,7),3)},
      'tierce':{'-'.join(map(str,x)) for x in itertools.permutations(range(1,7),3)}}
SOURCE_COMMIT='576d1cee3498043207bec0d8915f422e608aa0eb'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def official(root,day):
    bp=root/day/('B'+day[2:].replace('-','')+'.lzh')
    kp=bp.with_name('K'+bp.name[1:])
    if not bp.is_file() or not kp.is_file():return {},{}
    source=text(bp); entries=program(source); outcome=results(text(kp))
    cutoffs={}; v=0
    for line in source.splitlines():
        m=re.match(r'^(\d{2})BBGN',line)
        if m:v=int(m[1]);continue
        m=re.match(r'^(\d{1,2})R\b.*締切予定(\d\d):(\d\d)',line.translate(DIGITS).strip())
        if m:
            k=(v,int(m[1]))
            if k in entries:cutoffs[k]=60*int(m[2])+int(m[3])
    return cutoffs,outcome
def valid_odds(o,k):
    return set(o)==KEYS[k] and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in o.values())
def csv_rows(root,day,cutoffs,counts):
    records=[]
    for folder,k,prefix in [('od1','trio','3連複_'),('od3','tierce','3連単_')]:
        path=root/folder/day[:4]/day[5:7]/(day[8:]+'.csv')
        if not path.is_file():continue
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            cols={c[len(prefix):].replace('=','-'):c for c in reader.fieldnames or [] if c.startswith(prefix)}
            if set(cols)!=KEYS[k]:raise ValueError(f'invalid header {path}')
            for i,row in enumerate(reader,2):
                try:
                    v=int(row['レース場']);r=int(row['レース回'].rstrip('R'))
                    if row['レースコード']!=day.replace('-','')+f'{v:02}{r:02}' or row['レース日']!=day:raise ValueError('identity')
                    cutoff=dt.datetime.fromisoformat(day+'T'+row['締切時刻']+':00+09:00')
                    t=dt.datetime.fromisoformat(row['取得日時'])
                    gap=(cutoff-t).total_seconds()/60
                    if t.tzinfo is None or gap<=0:raise ValueError('time')
                    if cutoffs.get((v,r))!=cutoff.hour*60+cutoff.minute:raise ValueError('official planned cutoff mismatch')
                    o={key:float(row[c]) for key,c in cols.items()}
                    if not valid_odds(o,k):raise ValueError('incomplete odds')
                except (ValueError,TypeError,KeyError) as e:
                    counts['csv_rejected:'+str(e)[:80]]+=1;continue
                for slot,(lo,hi) in SLOTS.items():
                    if lo<=gap<=hi:
                        records.append((v,r,slot,k,'exact_timestamp',gap,str(path.relative_to(root)),i))
    return records
def proxy_rows(root,day,cutoffs,counts):
    gz=root/(day+'.json.gz'); mf=root/(day+'.manifest.json')
    if not gz.is_file() or not mf.is_file():return []
    meta=json.loads(mf.read_text())
    if meta['date']!=day or sha(gz)!=meta['sha256']:raise ValueError('manifest mismatch '+day)
    records=[]
    seen=set()
    for r in json.loads(gzip.decompress(gz.read_bytes()))['races']:
        v,no=r['venue'],r['race'];key=v,no
        if r['date']!=day or key in seen:raise ValueError('race identity '+day)
        seen.add(key)
        c=cutoffs.get(key)
        try:
            h,m=map(int,r['source_race_time'].split(':'))
            if c!=h*60+m:continue
        except (ValueError,TypeError,AttributeError):continue
        for k in KEYS:
            for i,o in enumerate(r.get('series',{}).get(k,{}).get('observations',[])):
                if o.get('final') or not valid_odds(o.get('odds',{}),k):continue
                try:
                    h,m=map(int,o['time'].split(':'))
                    if not 0<=h<24 or not 0<=m<60:continue
                except (ValueError,TypeError,AttributeError):continue
                gap=c-h*60-m
                for slot,(lo,hi) in SLOTS.items():
                    if lo<=gap<=hi:records.append((v,no,slot,k,'minute_proxy',gap,gz.name,i))
    return records
def live_rows(root,day,cutoffs,counts):
    records=[]
    if not root:return records
    folder=root/day
    for p in sorted((folder/'timed').glob('*/*.json')):
        try:
            v,r=map(int,p.parent.name.split('-'))
            z=json.loads(p.read_text())
            cutoff=dt.datetime.fromisoformat(z['deadline'])
            if cutoff.date().isoformat()!=day or (v,r) not in cutoffs:continue
            if cutoff.hour*60+cutoff.minute!=cutoffs[v,r]:continue
            for k,pg in [('trio','odds3f'),('tierce','odds3t')]:
                a=z.get('pages',{}).get(pg,{})
                if a.get('status')!='saved' or not valid_odds(a.get('odds',{}),k):continue
                t=dt.datetime.fromisoformat(a['fetched_at'])
                pub=dt.datetime.fromisoformat(a['publisher_at'])
                if not pub<=t<cutoff:continue
                gap=(cutoff-t).total_seconds()/60
                for slot,(lo,hi) in SLOTS.items():
                    if lo<=gap<=hi:
                        records.append((v,r,slot,k,'exact_timestamp',gap,str(p.relative_to(root)),0))
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            counts['live_rejected:'+str(e)[:80]]+=1
    return records
def live_cutoffs(root,day):
    if not root:return {}
    p=root/day/'predictions_latest.json'
    if not p.is_file():return {}
    out={}
    for r in json.loads(p.read_text()).get('races',[]):
        try:
            h,m=map(int,r['deadline_jst'].split(':'))
            if 0<=h<24 and 0<=m<60:out[int(r['venue']),int(r['race'])]=60*h+m
        except (KeyError,ValueError,AttributeError,TypeError):continue
    return out
def run(raw,odds,public,start,end,live=None):
    daily={}; counts=Counter(); idx=[]; gaps=[]
    for i in range((end-start).days+1):
        day=(start+dt.timedelta(days=i)).isoformat()
        cutoff,outcomes=official(raw,day)
        schedule=live_cutoffs(live,day)
        for key,value in schedule.items():cutoff.setdefault(key,value)
        records=csv_rows(public,day,cutoff,counts)+proxy_rows(odds,day,cutoff,counts)+live_rows(live,day,cutoff,counts)
        best={}
        for v,r,s,k,quality,gap,source,record in records:
            key=(v,r,s,k,quality)
            val=(gap if s==0 else abs(gap-s),-gap,source,record)
            if key not in best or val<best[key][0]:best[key]=(val,gap,source,record)
        for (v,r,s,k,q),(_,gap,source,record) in sorted(best.items()):
            idx.append({'date':day,'venue':v,'race':r,'slot':s,'market':k,'quality':q,'gap_minutes':gap,'source':source,'record':record})
        row={'official_program_races':len(cutoff),'official_result_races':len(outcomes),'official_pair_present':bool(cutoff and outcomes)}
        for s in SLOTS:
            for q in ('exact_timestamp','minute_proxy','either'):
                a={k:{(v,r) for v,r,slot,kind,quality in best if slot==s and kind==k and (q=='either' or quality==q)} for k in KEYS}
                for k in KEYS:row[f'{s}_{q}_{k}']=len(a[k])
                row[f'{s}_{q}_both']=len(a['trio']&a['tierce'])
        for v,r in sorted(cutoff):
            absent=[]
            for slot in SLOTS:
                for market in KEYS:
                    if (v,r,slot,market,'exact_timestamp') not in best:
                        absent.append({'slot':slot,'market':market,'minute_proxy_present':(v,r,slot,market,'minute_proxy') in best})
            if absent:gaps.append({'date':day,'venue':v,'race':r,'missing_exact':absent})
        daily[day]=row
    totals=Counter()
    for row in daily.values():totals.update({k:int(v) for k,v in row.items()})
    return {'source_commit':SOURCE_COMMIT,'start':str(start),'end':str(end),'daily':daily,'totals':dict(totals),'rejected':dict(counts),'limitations':['Official scheduled cutoff comparison, not proof of unchanged actual deadline','Exact source timestamps differ from minute-label proxy','Both counts require both markets in slot, not identical seconds','Only metadata/row pointers saved; raw odds stay at their existing source','Missing data is not filled with final odds']},idx,gaps
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','odds','public','output','index'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--live',type=Path)
    p.add_argument('--gaps',type=Path,required=True)
    p.add_argument('--start',type=dt.date.fromisoformat,default=dt.date(2026,1,1));p.add_argument('--end',type=dt.date.fromisoformat,default=dt.datetime.now(JST).date()-dt.timedelta(days=1))
    a=p.parse_args();report,idx,gaps=run(a.raw,a.odds,a.public,a.start,a.end,a.live)
    a.gaps.write_bytes(gzip.compress(('\n'.join(json.dumps(x,ensure_ascii=False,separators=(',',':')) for x in gaps)+'\n').encode(),mtime=0))
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    a.index.write_bytes(gzip.compress(('\n'.join(json.dumps(x,ensure_ascii=False,separators=(',',':')) for x in idx)+'\n').encode(),mtime=0))
    print(json.dumps({'totals':report['totals'],'rejected':report['rejected'],'index_rows':len(idx)},ensure_ascii=False))
