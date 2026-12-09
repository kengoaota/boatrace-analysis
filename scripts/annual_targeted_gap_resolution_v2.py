"""Target unresolved historical races only. Preserve all existing source generations."""
import argparse,collections,concurrent.futures,datetime,hashlib,itertools,json,math,re,sqlite3,sys,time,threading,unicodedata,urllib.request,urllib.error,subprocess,os,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,read
from scripts.x20_settlement import payout
from scripts.exhibition14_recovery import official_times
from race_pages import soup,parse_preview
from collect_live import tables
from model.runtime import boat_data
STOP=threading.Event()
PAUSE_UNTIL=0.0
PAUSE_LOCK=threading.Lock()
def norm(x):return unicodedata.normalize('NFKC',str(x)).strip()
def unique(rows):
    return {l:next(iter(v)) for l,v in rows.items()} if set(rows)==set(range(1,7)) and all(len(v)==1 for v in rows.values()) else {}
def fetch(key,page):
    if STOP.is_set():raise ValueError('access_stop')
    d,v,r=key
    url=f'https://www.boatrace.jp/owpc/pc/race/{page}?hd={d.replace("-","")}&jcd={v:02}&rno={r}'
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'boatrace-historical-coverage-audit/1.0'})
        with urllib.request.urlopen(req,timeout=18) as res:
            if res.geturl().split('?')[-1]!=url.split('?')[-1]:raise ValueError('unexpected_redirect')
            raw=res.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise ValueError('oversize')
        return soup(raw),url,hashlib.sha256(raw).hexdigest()
    except urllib.error.HTTPError as e:
        if e.code in (401,403,429):
            global PAUSE_UNTIL
            from stable_transport import retry_after
            with PAUSE_LOCK:
                PAUSE_UNTIL=max(PAUSE_UNTIL,time.time()+max(3600,retry_after(e.headers.get('Retry-After'),time.time())))
                STOP.set()
        raise ValueError('http_'+str(e.code))
    finally:time.sleep(.5)
def evidence(raw):
    tabs=raw.get('tables',[])
    finish=next((t for t in tabs if t and [norm(x) for x in t[0][:3]]==['着','枠','ボートレーサー']),[])
    if not finish:raise ValueError('official_finish_missing')
    ids={};absent=[]
    for row in finish[1:]:
        if len(row)<3:continue
        status,l,reg=map(norm,row[:3]);m=re.match(r'^(\d{4})\b',reg)
        if len(l)!=1 or l not in '123456' or not m:continue
        l=int(l)
        if l in ids:raise ValueError('duplicate_finish_lane')
        ids[l]=int(m[1])
        if status in ('欠','欠場'):absent.append(l)
    if set(ids)!=set(range(1,7)):raise ValueError('official_finish_identity_incomplete')
    refunds=set();found=False
    for t in tabs:
        if t and t[0] and norm(t[0][0])=='返還':
            found=True
            for row in t[1:]:
                for cell in row:
                    s=norm(cell)
                    if not s or s in ('なし','無し','-','―','—','返還艇なし'):continue
                    if re.fullmatch(r'[1-6](?:[\s,、・]+[1-6])*',s):refunds.update(map(int,re.findall('[1-6]',s)))
                    else:raise ValueError('ambiguous_refund_field')
    if not found:raise ValueError('official_refund_table_missing')
    actual,y,z=payout(raw)
    if refunds.intersection(actual):raise ValueError('refund_winner_conflict')
    return ids,absent,sorted(refunds),actual,y,z
def main(a):
    global PAUSE_UNTIL
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.checkpoint
    checkpoint.mkdir(parents=True,exist_ok=True)
    checkpoint_meta=read(checkpoint/'checkpoint.json',{}) or {}
    for folder in a.live.glob('2026-*'):
        for state in (read(folder/'http_transport_state.json',{}) or {},(read(folder/'collector_status.json',{}) or {}).get('transport',{})):
            try:PAUSE_UNTIL=max(PAUSE_UNTIL,float(state.get('pause_until_epoch',0) or 0))
            except (TypeError,ValueError,AttributeError):pass
    PAUSE_UNTIL=max(PAUSE_UNTIL,float(checkpoint_meta.get('pause_until_epoch',0) or 0))
    if PAUSE_UNTIL>time.time():STOP.set()
    signature=os.environ['ANNUAL_INPUT_SIGNATURE']
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True);side=sqlite3.connect(f'file:{a.side}?mode=ro',uri=True)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok' and side.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    prior=json.loads(a.replay.read_text());excluded={tuple(x[:3]) for x in prior['unresolved']}
    previews={tuple(x) for x in side.execute("SELECT day,venue,race FROM unresolved WHERE kind='preview'")}
    keys=set(excluded)|previews
    cards=collections.defaultdict(lambda:collections.defaultdict(set));fin=collections.defaultdict(lambda:collections.defaultdict(set))
    for d,v,r,l,reg,g,n,loc,m,b in db.execute('SELECT DISTINCT day,venue,race,lane,registration,grade,national,local,motor_rate,boat_rate FROM entries'):
        if reg:cards[d,v,r][l].add((reg,g,n,loc,m,b))
    for d,v,r,l,reg,f in db.execute('SELECT DISTINCT day,venue,race,lane,registration,finish FROM finishes'):
        if reg:fin[d,v,r][l].add((reg,f))
    racekeys=set(tuple(x) for x in db.execute("SELECT day,venue,race FROM races WHERE day BETWEEN '2026-01-01' AND '2026-12-09'"))
    for folder in a.live.glob('2026-*'):
        if not '2026-01-01'<=folder.name<='2026-12-09':continue
        racekeys.update((folder.name,*map(int,k.split('-'))) for k in read(folder/'schedule.json',{}).get('races',{}))
    def full(k):
        b=unique(cards[k])
        return bool(b and all(x[1] in ('A1','A2','B1','B2') and all(isinstance(z,(int,float)) and math.isfinite(z) for z in x[2:]) for x in b.values()))
    entry_gaps={k for k in racekeys if not full(k)}
    keys|=entry_gaps
    def work(k):
        d,v,r=k;key=f'{v:02}-{r:02}';folder=a.live/d
        result={'key':list(k),'preview_target':k in previews,'entry_target':k in entry_gaps,'refund_target':k in excluded}
        c=unique(cards[k]);f=unique(fin[k]);ids={l:x[0] for l,x in c.items()} or {l:x[0] for l,x in f.items()}
        if c and f and any(c[l][0]!=f[l][0] for l in c):return dict(result,error='official_identity_conflict')
        rec=[];b={};raw=read(folder/'results'/f'{key}.json',{})
        try:
            sch=read(folder/'schedule.json',{}).get('races',{}).get(key,{})
            cut=datetime.datetime.fromisoformat(f"{d}T{sch['deadline_jst']}:00+09:00")
            rec=records(folder,key,cut.strftime('%H%M'));b,e=entry(folder,key,rec,cut-datetime.timedelta(microseconds=1))
            if b and not ids:ids={l:x[0] for l,x in b.items()}
            if b and k in entry_gaps and ids=={l:x[0] for l,x in b.items()}:result['entry']={'rows':[[l,*x] for l,x in sorted(b.items())],'source':'saved_predeadline_entry','source_sha256':hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()}
        except (KeyError,ValueError,TypeError):pass
        # Existing B/K archive already supplies explicit absence evidence, so no repeated request is needed for classification.
        abs0=sorted(l for l,x in f.items() if norm(x[1]) in ('欠','欠場'))
        if abs0:result['official_absent_lanes']=abs0;result['absence_source']='official_K_archive'
        if k in excluded or (k in previews and not abs0):
            try:
                if raw.get('status')=='confirmed':
                    sha=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest();url='saved_official_result'
                elif raw.get('status')=='cancelled':
                    result['cancelled']=True;raise ValueError('cancelled')
                else:
                    doc,url,sha=fetch(k,'raceresult');raw={'tables':tables(doc)}
                    if re.search('レース中止|レース不成立|競走不成立',doc.get_text(' ',strip=True)):
                        result['cancelled']=True;raise ValueError('cancelled')
                rids,absent,refund,actual,y,z=evidence(raw)
                if ids and ids!=rids:raise ValueError('official_identity_mismatch')
                ids=rids
                if absent:result['official_absent_lanes']=absent;result['absence_source']=url
                result['official_settlement']={'actual':list(actual),'payout3t':y,'payout3f':z,'refund_lanes':refund,'source':url,'sha256':sha}
            except (ValueError,OSError,TypeError,KeyError) as e:result['result_error']=str(e)
        if k in previews and not result.get('official_absent_lanes') and not result.get('cancelled'):
            try:
                if set(ids)!=set(range(1,7)):raise ValueError('identity_unverified')
                doc,url,sha=fetch(k,'beforeinfo')
                times=official_times(str(doc),ids)
                try:
                    pv=parse_preview(doc);by={x['boat']:x for x in pv['boats']}
                    rows=[[l,reg,t,by[l]['exhibition_course'],by[l]['exhibition_st_raw']] for l,reg,t in times]
                    result['preview']={'rows':rows,'complete':True,'source':url,'sha256':sha}
                except (KeyError,ValueError,TypeError):
                    result['preview']={'rows':[[l,reg,t,None,None] for l,reg,t in times],'complete':False,'source':url,'sha256':sha}
            except (ValueError,OSError,TypeError,KeyError) as e:result['preview_error']=str(e)
        if k in entry_gaps and not result.get('entry') and not result.get('cancelled'):
            try:
                if set(ids)!=set(range(1,7)):raise ValueError('identity_unverified')
                doc,url,sha=fetch(k,'racelist');b=boat_data({'tables':tables(doc)[1:]})
                if set(b)!=set(range(1,7)) or ids!={l:x[0] for l,x in b.items()}:raise ValueError('entry_registration_mismatch')
                result['entry']={'rows':[[l,*x] for l,x in sorted(b.items())],'source':url,'source_sha256':sha}
            except (ValueError,OSError,TypeError,KeyError) as e:result['entry_error']=str(e)
        return result
    # No shared SQLite connection in worker threads.
    out=a.out/'targeted-evidence.jsonl'
    output=[];saved=set();old=checkpoint/'targeted-evidence.jsonl'
    if checkpoint_meta.get('signature')==signature and old.exists():
        assert hashlib.sha256(old.read_bytes()).hexdigest()==checkpoint_meta.get('sha256')
        for line in old.read_text().splitlines():
            row=json.loads(line);k=tuple(row['key'])
            assert k in keys and k not in saved
            output.append(row);saved.add(k)
    pending=sorted(keys-saved,key=lambda k:(k[0]<'2026-12-01',k))
    def persist():
        shutil.copyfile(out,old)
        meta={'signature':signature,'done':len(output),'total':len(keys),'sha256':hashlib.sha256(old.read_bytes()).hexdigest(),'pause_until_epoch':PAUSE_UNTIL,'access_stopped':STOP.is_set()}
        (checkpoint/'checkpoint.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        subprocess.run(['git','-C',str(checkpoint),'add','targeted-evidence.jsonl','checkpoint.json'],check=True)
        if subprocess.run(['git','-C',str(checkpoint),'diff','--cached','--quiet']).returncode==1:
            subprocess.run(['git','-C',str(checkpoint),'-c','user.name=github-actions','-c','user.email=github-actions@github.com','commit','-m',f'Annual checkpoint {len(output)}/{len(keys)}'],check=True)
            subprocess.run(['git','-C',str(checkpoint),'push','origin','HEAD:refs/heads/research-annual-targeted-checkpoints'],check=True)
        print(json.dumps(meta,ensure_ascii=False),flush=True)
    with out.open('w') as stream,concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for x in output:stream.write(json.dumps(x,ensure_ascii=False)+'\n')
        stream.flush()
        print(f'Resuming {len(saved)} saved rows; {len(pending)} remaining',flush=True)
        for start in range(0,len(pending),50):
            for x in pool.map(work,pending[start:start+50]):
                output.append(x);stream.write(json.dumps(x,ensure_ascii=False)+'\n')
            stream.flush();persist()
        if not pending:persist()
    assert len(output)==len(keys)
    counts=collections.Counter()
    for x in output:
        if x['preview_target']:
            if x.get('official_absent_lanes'):counts['preview_official_absence']+=1
            elif x.get('cancelled'):counts['preview_cancelled']+=1
            elif x.get('preview',{}).get('complete'):counts['preview_complete']+=1
            elif x.get('preview'):counts['preview_time_only']+=1
            else:counts['preview_unresolved']+=1
        if x['entry_target']:counts['entry_recovered' if x.get('entry') else 'entry_unresolved']+=1
        if x['refund_target']:counts['settlement_recovered' if x.get('official_settlement') else 'settlement_unresolved']+=1
    summary={'research_only':True,'retrospective':True,'targets':{'preview':len(previews),'entry':len(entry_gaps),'settlement':len(excluded)},'counts':dict(counts),'access_stopped':STOP.is_set(),'limitations':['Historical page retrieval is not predeadline evidence','No values imputed; time-only recovery is not complete ST/course recovery','Refund is derived only from official explicit refund table']}
    (a.out/'targeted-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','side','replay','live','out','checkpoint'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
