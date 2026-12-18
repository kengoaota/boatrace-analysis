"""Read-only shadow research sidecar. No collection, betting or production writes."""
import argparse,base64,hashlib,json,struct,sys,zlib
from pathlib import Path
from datetime import date,datetime,timedelta
from zoneinfo import ZoneInfo
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v3.0-entry-repair-20261205'))
from connect_verified import verify_entry,canonical,features,history,infer,digest,REPORT_SHA,PARSER_SHA
JST=ZoneInfo('Asia/Tokyo')
def load_delta(path,day):
    obj=json.loads(path.read_text())
    if obj['valid_for']!=str(day) or obj['through']!=str(day-timedelta(days=1)) or obj['base_through']!=str(day-timedelta(days=2)):raise ValueError('derived history day mismatch')
    raw=zlib.decompress(base64.b64decode(obj['data'],validate=True))
    if hashlib.sha256(raw).hexdigest()!=obj['decoded_sha256']:raise ValueError('derived history checksum mismatch')
    rows=list(struct.iter_unpack(obj['layout'],raw))
    if len(rows)!=obj['rows'] or len({(v,r) for v,r,*_ in rows})!=len(rows):raise ValueError('derived history count mismatch')
    if any(not(1<=v<=24 and 1000<=r<=9999 and 0<=t<=n<=20 and 0<=sn<=n and 0<=s<=60*sn) for v,r,n,sn,s,f,t in rows):raise ValueError('invalid feature aggregates')
    return {(v,r):(n,sn,s,f,t) for v,r,n,sn,s,f,t in rows},obj
def merged_features(boats,v,hist,delta):
    x=features(boats,v,hist)
    for a in range(1,7):
        key=(v,boats[a][0])
        if key in delta:
            n,sn,s,f,t=delta[key]
            x[a-1,10]=(s/100-sn*.17)/(8+sn)*10
            x[a-1,11]=(f/20)/(8+n)
            x[a-1,17]=(t-.5*n)/(8+n)
            x[a-1,18]=n/20
    return x
def read(path):
    return json.loads(path.read_text())

def timed_record(root, key, cutoff):
    # The live collector's final odds snapshot is slot 8. Keep slot 10
    # compatible for older records, but prefer a complete record over a
    # missed placeholder.
    for slot in (8, 10):
        path=root/'timed'/key/f'{cutoff:%H%M}-{slot:02d}.json'
        try:
            record=read(path)
            if datetime.fromisoformat(record['deadline']) != cutoff:
                continue
            pages=record.get('pages') or {}
            if record.get('status') == 'missed':
                continue
            if any(not isinstance(pages.get(name),dict)
                   or pages[name].get('status')!='saved'
                   or not pages[name].get('fetched_at')
                   or not isinstance(pages[name].get('odds'),dict)
                   for name in ('odds3f','odds3t')):
                continue
            actual=int(record.get('slot',slot))
            if actual != slot:
                continue
            lower,upper=(420,540) if slot==8 else (540,720)
            if any(not lower<=(cutoff-datetime.fromisoformat(pages[name]['fetched_at'])).total_seconds()<=upper
                   or len(pages[name]['odds'])!=expected
                   for name,expected in (('odds3f',20),('odds3t',120))):
                continue
            if not pages['odds3f'].get('publisher_at') or pages['odds3f']['publisher_at']!=pages['odds3t'].get('publisher_at'):
                continue
            return path,record,actual
        except (OSError,TypeError,ValueError,KeyError):
            continue
    raise FileNotFoundError(f'no complete timed odds snapshot for {key} {cutoff.isoformat()}')

def history_limit(raw, day):
    # Only a short missing suffix may use a previous verified prefix.
    # The history() parser still rejects any earlier hole/corruption.
    for lag in range(3):
        end=day-timedelta(days=lag)
        prev=end-timedelta(days=1)
        if all((raw/(k+prev.strftime('%y%m%d')+'.lzh')).is_file() for k in 'BK'):
            return end
    raise ValueError('no contiguous B/K endpoint within two missing days')

def run(root,raw,parser_path,report_path,delta_path,output,commit):
    day=date.fromisoformat(root.name); now=datetime.now(JST)
    if day!=now.date():raise ValueError('not current JST day')
    if digest(parser_path)!=PARSER_SHA or digest(report_path)!=REPORT_SHA:raise ValueError('baseline hash mismatch')
    sys.path.insert(0,str(parser_path.parent));import archives
    if Path(archives.__file__).resolve()!=parser_path.resolve():raise ValueError('wrong parser')
    history_day=history_limit(raw,day)
    d=history_day-timedelta(days=1); delta={}; delta_meta=None
    stale=history_day!=day
    hist,_=history(raw,history_day,archives)
    report=read(report_path); schedule=read(root/'schedule.json')['races']
    rows=[]; excluded=Counter(); due=0
    b=raw/('B'+day.strftime('%y%m%d')+'.lzh')
    pp=archives.program(archives.text(b)) if b.exists() else None
    bh=digest(b) if pp is not None else None
    for key,row in sorted(schedule.items()):
        try:
            if row.get('result_posted') or row.get('status')!='scheduled' or not row.get('deadline_jst'):continue
            cutoff=datetime.fromisoformat(f"{day}T{row['deadline_jst']}:00+09:00")
            now=datetime.now(JST)
            # A late integration must not make a still-pre-cutoff race
            # permanently ineligible. The saved odds timestamp remains
            # strictly checked against the declared 8/10-minute slot below.
            if not 0 < (cutoff-now).total_seconds() <= 720:continue
            due+=1;v,r=map(int,key.split('-'))
            path,record,timed_slot=timed_record(root,key,cutoff)
            source_lower,source_upper=((7,9) if timed_slot==8 else (9,12))
            for page in ('odds3f','odds3t'):
                fetched=datetime.fromisoformat(record['pages'][page]['fetched_at'])
                age=(cutoff-fetched).total_seconds()/60
                if not source_lower <= age <= source_upper:
                    raise ValueError(f'saved {page} outside {timed_slot}-minute source window')
            if record.get('publisher_skew_seconds') is None and record['pages']['odds3f'].get('publisher_at') and record['pages']['odds3f']['publisher_at']==record['pages']['odds3t'].get('publisher_at'):record=dict(record,publisher_skew_seconds=0)
            # Require a saved official entry for the same race before the quote.
            limit=min(now,max(datetime.fromisoformat(record['pages'][k]['fetched_at']) for k in ('odds3f','odds3t')))
            options=[]
            for name in ('archive_entries','morning_entries','recovery_entries'):
                p=root/name/(key+'.json')
                if p.is_file():options.append((p,read(p)))
            for p in sorted((root/'timed'/key).glob('*.json')):
                t=read(p); e=t.get('pages',{}).get('racelist')
                if e and t.get('deadline')==record.get('deadline'):options.append((p,e))
            accepted=[]
            for p,e in options:
                try:
                    et=datetime.fromisoformat(e['fetched_at'])
                    if et>limit:continue
                    boats,audit=verify_entry(e,day,v,r,pp.get((v,r),{}) if pp is not None else None,bh)
                    accepted.append((et,p,e,boats,audit))
                except (ValueError,KeyError,TypeError,IndexError):continue
            if not accepted:raise ValueError('no valid saved entry')
            if any(canonical(x[3])!=canonical(accepted[0][3]) for x in accepted[1:]):raise ValueError('saved entries disagree')
            _,ep,entry,boats,audit=max(accepted,key=lambda x:x[0])
            result=infer(merged_features(boats,v,hist,delta),v,record,entry,report,datetime.now(JST),False)
            result['quality']='stale_history_reference' if stale else 'prospective_research_only'
            if stale:
                result['raw_virtual_rule_pass']=result.get('virtual_rule_pass',False)
                result['virtual_rule_pass']=False
                result['history_status']='stale_reference'
            result['input_commit']=commit
            result['history_through']=str(d)
            result['history_mode']='stale_complete_BK_prefix' if stale else 'complete_BK'
            rows.append(dict(key=key,**result,timed_slot=timed_slot,**audit,entry_file_sha256=digest(ep),odds_file_sha256=digest(path)))
        except (ValueError,KeyError,TypeError,IndexError,FileNotFoundError) as e:excluded[type(e).__name__+':'+str(e)]+=1
    payload=dict(date=str(day),calculated_at=datetime.now(JST).isoformat(),input_commit=commit,model='quant-v3.0-fixed-rule',research_only=True,production_eligible=False,history_through=str(d),derived_rows=len(delta),due=due,predictions=rows,excluded=dict(excluded))
    with output.open('x') as f:json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in payload.items() if k!='predictions'}|{'predictions':len(rows)},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('live','raw','parser','report','delta','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--commit',required=True);a=p.parse_args()
    run(a.live,a.raw,a.parser,a.report,a.delta,a.output,a.commit)
