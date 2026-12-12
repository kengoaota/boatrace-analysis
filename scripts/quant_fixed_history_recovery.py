"""Recover fixed quant history from verified saved official race data, never forge B/K."""
import argparse,collections,datetime as dt,hashlib,json,math,re,sqlite3,subprocess,sys,time,unicodedata
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from zoneinfo import ZoneInfo
from quant_history_quality import FULL,PARTIAL,BLOCK,classify,missing_records,confirmed_nonstandard
JST=ZoneInfo('Asia/Tokyo')
def read(p):return json.loads(p.read_text())
def norm(x):return unicodedata.normalize('NFKC',str(x)).strip()
def git(*a):return subprocess.check_output(['git',*a],timeout=60,text=True).strip()
def atomic(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False));t.replace(p)
def official_url(url,d,v,r,endpoint):
    u=urlparse(url);q=parse_qs(u.query)
    return u.scheme=='https' and u.hostname=='www.boatrace.jp' and u.path.endswith('/'+endpoint) and q.get('hd')==[d.strftime('%Y%m%d')] and q.get('jcd')==[f'{v:02}'] and q.get('rno')==[str(r)]
def web_result(p,d,v,r,cut,markets):
    x=read(p)
    if not official_url(x['source'],d,v,r,'raceresult') or (x['venue'],x['race'])!=(v,r):raise ValueError('wrong result identity')
    if not cut<=dt.datetime.fromisoformat(x['fetched_at']):raise ValueError('result timestamp')
    if x['status']=='cancelled':return None
    if x['status']!='confirmed':raise ValueError('result unconfirmed')
    lanes={};starts={};pays=collections.defaultdict(dict);market_names={norm(m):m for m in markets}
    for table in x['tables']:
        if not table:continue
        header=norm(table[0][0]);market=''
        if header=='着':
            for row in table[1:]:
                if len(row)<3:continue
                f,l,reg=map(norm,row[:3]);m=re.match(r'(\d{4})\b',reg)
                if l not in '123456' or len(l)!=1 or not m:continue
                a=int(l);f=int(f) if f.isdecimal() else f
                if a in lanes:raise ValueError('duplicate lane')
                lanes[a]=(int(m[1]),f,0,None)
        elif header=='スタート情報':
            for row in table[1:]:
                m=re.match(r'^([1-6])\s+([FL]?\s*\.?\d+(?:\.\d+)?)',norm(' '.join(row)))
                if m:
                    val=m[2].strip();st=None if val[0] in 'FL' else float(val)
                    starts[int(m[1])]=st
        elif header=='勝式':
            for row in table[1:]:
                c=list(map(norm,row))
                if not c:continue
                if c[0] in market_names:market=c.pop(0)
                elif not c[0]:c.pop(0)
                if market not in market_names or len(c)<2:continue
                a=tuple(map(int,re.findall('[1-6]',c[0])));y=re.sub('[^0-9]','',c[1])
                if market in ('2連複','3連複','拡連複'):a=tuple(sorted(a))
                if a and y and int(y)>0:
                    original=market_names[market]
                    if a in pays[original] and pays[original][a]!=int(y):raise ValueError('payout conflict')
                    pays[original][a]=int(y)
    if set(lanes)!=set(range(1,7)):raise ValueError('missing lanes')
    if set(starts)!=set(range(1,7)) and all(isinstance(x[1],int) for x in lanes.values()):raise ValueError('missing ST')
    lanes={a:(reg,f,0,starts.get(a)) for a,(reg,f,_,_) in lanes.items()}
    return lanes,dict(pays),''
def db_day(db,d):
    ds=d.isoformat();entries=collections.defaultdict(dict);results=collections.defaultdict(dict);pays=collections.defaultdict(lambda:collections.defaultdict(dict));bad=set()
    def add(dst,key,l,val):
        if l in dst[key] and dst[key][l]!=val:bad.add(key)
        dst[key][l]=val
    for v,r,l,reg in db.execute('SELECT DISTINCT venue,race,lane,registration FROM entries WHERE day=?',(ds,)):
        add(entries,(v,r),l,(int(reg),'','B1',0,0,0,0))
    for v,r,l,reg,f,s in db.execute('SELECT DISTINCT venue,race,lane,registration,finish,start FROM finishes WHERE day=?',(ds,)):
        f=norm(f);f=int(f) if f.isdecimal() else f
        add(results,(v,r),l,(int(reg),f,0,float(s) if s is not None else None))
    for v,r,m,c,y in db.execute('SELECT DISTINCT venue,race,market,combination,yen FROM payouts WHERE day=?',(ds,)):
        m=norm(m);a=tuple(map(int,re.findall('[1-6]',norm(c))))
        if m in ('2連複','3連複','拡連複'):a=tuple(sorted(a))
        if not a or not y or y<=0:continue
        m=m.translate(str.maketrans('23','２３'))
        k=(v,r)
        if a in pays[k][m] and pays[k][m][a]!=int(y):bad.add(k)
        pays[k][m][a]=int(y)
    return entries,results,pays,bad
def recover_historical_entry(d,v,r,entry_rows,out):
    """Fetch only missing research-history entries; never mark as a pre-race observation."""
    rel=Path('recovered_entries')/str(d)/f'{v:02}-{r:02}.json'
    # Reuse a prior recovered snapshot if it has valid official provenance.
    cached=subprocess.run(['git','show',f'origin/quant-fixed-history-recovered:{rel.as_posix()}'],
                          capture_output=True,text=True,timeout=30)
    if cached.returncode==0:
        try:
            record=json.loads(cached.stdout)
            if record.get('history_only') is True:
                return entry_rows(record,d,v,r),record,rel
        except (ValueError,KeyError,TypeError,IndexError):
            pass
    raise ValueError('no verified cached entry; do not retry refused historical racelist automatically')

def append_day(hist,d,root,db,parser,entry_rows,out):
    sch=read(root/'schedule.json')['races']
    if not sch:raise ValueError('empty schedule')
    e,rr,pp,bad=db_day(db,d)
    # The official downloadable B program is an independent source. It is kept
    # outside the raw B/K directory and never treated as a live observation.
    bpath=out/'official_b'/f'b{d:%y%m%d}.lzh'
    b_entries={};b_sha=None
    if bpath.is_file():
        try:
            meta=read(bpath.with_suffix('.json'))
            b_sha=hashlib.sha256(bpath.read_bytes()).hexdigest()
            if meta.get('source')!=f'https://www1.mbrace.or.jp/od2/B/{d:%Y%m}/b{d:%y%m%d}.lzh' or meta.get('sha256')!=b_sha:
                raise ValueError('B download provenance mismatch')
            b_entries=parser.program(parser.text(bpath))
        except (OSError,ValueError,KeyError,TypeError):
            b_entries={};b_sha=None
    counts=collections.Counter();missing=[];pending=[];db_entry_keys=[];official_b_keys=[]
    for key,row in sorted(sch.items()):
        v,r=map(int,key.split('-'));k=(v,r)
        try:
            cut=dt.datetime.fromisoformat(f"{d}T{row['deadline_jst']}:00+09:00")
            path=root/'results'/f'{key}.json';boats=None
            for folder in ('morning_entries','recovery_entries','archive_entries'):
                f=root/folder/f'{key}.json'
                if f.is_file():
                    try:boats=entry_rows(read(f),d,v,r);break
                    except (ValueError,KeyError,TypeError,IndexError):continue
            recovered_entry=None;db_entry=False;b_entry=False
            if not boats:
                # Fixed history consumes only registration, finish and ST. Use the
                # checksum-verified entry table only with a separate saved official result.
                # Never treat these registrations as a pre-race observation or raw B/K.
                if path.is_file() and set(b_entries.get(k,{}))==set(range(1,7)) and len({x[0] for x in b_entries[k].values()})==6:
                    boats=b_entries[k];b_entry=True
                elif path.is_file() and k not in bad and set(e.get(k,{}))==set(range(1,7)) and all(e[k][a][0]>0 for a in range(1,7)) and len({e[k][a][0] for a in range(1,7)})==6:
                    boats=e[k];db_entry=True
                else:
                    boats,record,rel=recover_historical_entry(d,v,r,entry_rows,out)
                    recovered_entry=(record,rel)
            if path.is_file():
                result=web_result(path,d,v,r,cut,parser.MARKETS)
                if result is None:counts['cancelled']+=1;continue
                source='official_saved_web'
                lanes,pay,_=result
                if set(lanes)!=set(boats) or any(lanes[a][0]!=boats[a][0] for a in lanes):raise ValueError('entry/result identity mismatch')
            else:
                if k in bad or k not in rr or k not in e:raise ValueError('missing result and no complete database substitute')
                if set(e[k])!=set(boats) or any(e[k][a][0]!=boats[a][0] for a in boats):raise ValueError('database entry identity mismatch')
                lanes,pay=rr[k],pp[k];source='verified_release_db'
                if parser.validate(boats,lanes,pay)!='分析対象':raise ValueError('incomplete database substitute')
                if any(x[3] is None for x in lanes.values()):raise ValueError('database ST missing')
            # Cache only after independent result or immutable DB registration checks.
            if recovered_entry is not None:
                record,rel=recovered_entry
                atomic(out/rel,record)
            reason=parser.validate(boats,lanes,pay)
            if reason!='分析対象':
                # Original fixed model excludes non-normal finishing races and payouts.
                if reason in ('6艇の通常着順なし','7券種の通常払戻未照合') and source=='official_saved_web' and (all(m in pay for m in parser.MARKETS) or confirmed_nonstandard(read(path),reason)):
                    counts['excluded_nonstandard']+=1;continue
                raise ValueError(reason)
            if any(x[3] is None or not math.isfinite(x[3]) for x in lanes.values()):raise ValueError('missing normal ST')
            if b_entry:
                official_b_keys.append(key)
                counts['official_saved_web_with_official_B_entry']+=1
            elif db_entry:
                db_entry_keys.append(key)
                counts['official_saved_web_with_verified_db_entry']+=1
            else:counts[source]+=1
            for a in range(1,7):pending.append(((v,boats[a][0]),(lanes[a][3],(a,lanes[a][1]))))
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:missing.append([key,str(exc)])
    return pending,dict(day=str(d),scheduled=len(sch),counts=dict(counts),verified_db_entry_keys=db_entry_keys,official_B_entry_keys=official_b_keys,official_B_sha256=b_sha if official_b_keys else None,missing=missing)
def main():
    p=argparse.ArgumentParser()
    for x in ('pinned','raw','live','db','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--db-release',default='unspecified');a=p.parse_args()
    code=a.pinned.resolve();sys.path.insert(0,str(code/'generations/v3.0-automation-repair-20261205'));import archives
    sys.path.insert(0,str(code/'generations/v3.0-entry-repair-20261205'));from connect_verified import entry_rows
    sys.path.insert(0,str(code/'generations/v3.0-github-sidecar-20261205'));import shadow_live as side
    day=dt.datetime.now(JST).date();through=day-dt.timedelta(days=1)
    report=code/'generations/v3.0/quant_v3_report.json';parser=Path(archives.__file__)
    if side.digest(parser)!=side.PARSER_SHA or side.digest(report)!=side.REPORT_SHA:raise ValueError('baseline changed')
    end=dt.date(2026,12,6)
    hist,_=side.history(a.raw,end,archives)
    audits=[];all_pending=[]
    with sqlite3.connect('file:'+str(a.db.resolve())+'?mode=ro',uri=True) as db:
        for d in (end+dt.timedelta(days=i) for i in range((day-end).days)):
            b,k=(a.raw/(n+d.strftime('%y%m%d')+'.lzh') for n in 'BK')
            if b.exists() and k.exists():
                ep=archives.program(archives.text(b));rs=archives.results(archives.text(k))
                if not ep or not rs:raise ValueError('empty archive')
                pending=[]
                for (v,r),(lanes,pay,_) in sorted(rs.items()):
                    boats=ep.get((v,r),{})
                    if archives.validate(boats,lanes,pay)=='分析対象':
                        for lane in range(1,7):pending.append(((v,boats[lane][0]),(lanes[lane][3],(lane,lanes[lane][1]))))
                audit=dict(day=str(d),counts={'verified_BK_normal':len(pending)//6},missing=[])
            else:pending,audit=append_day(hist,d,a.live/str(d),db,archives,entry_rows,a.out)
            audits.append(audit);all_pending.extend(pending)
            print(json.dumps(audit,ensure_ascii=False),flush=True)
    omissions=missing_records(audits)
    status=classify(omissions)
    manifest=dict(model='quant-v3.0-fixed-rule',status=status,archive_through='2026-12-05',history_through=str(through) if status in (FULL,PARTIAL) else '2026-12-05',history_missing=omissions,requested_through=str(through),source_commit=a.source_commit,db_release=a.db_release,days=audits,source_policy='official saved web and checksum-verified immutable release database; DB entry fallback requires six registrations matching separately saved official result; research history only; not raw B/K',research_only=True)
    a.out.mkdir(parents=True,exist_ok=True);atomic(a.out/'manifest.json',manifest)
    if status==BLOCK:return
    for key,val in all_pending:hist[key].append(val)
    # Preserve exact last-20 feature state, including lane and actual finish.
    state={'history_through':str(through),'history_status':status,'history_missing':omissions,'source_commit':a.source_commit,'histories':[[v,r,list(q)] for (v,r),q in sorted(hist.items())]}
    atomic(a.out/'history.json',state)
    # One bounded forward-only observation using unchanged quant inference.
    side.history_limit=lambda raw,d:day
    side.history=lambda raw,d,parser:(hist,0)
    output=a.out/'scan.json'
    if output.exists():output.unlink()
    try:
        side.run(a.live/str(day),a.raw,parser,report,code/'generations/v3.0-github-sidecar-20261205/history_20261204.json',output,a.source_commit)
        data=read(output);rows=[]
        for q in data['predictions']:
            at=dt.datetime.now(JST);cut=dt.datetime.fromisoformat(q['cutoff'])
            if at>=cut:continue
            q.update(quality=status+'_reference',history_mode='verified_saved_web_release',history_status=status,history_missing=omissions,history_through=str(through),virtual_rule_pass=False,research_only=True,save_attempt_at=at.isoformat())
            rows.append(q)
        atomic(a.out/'latest.json',dict(date=str(day),history_through=str(through),research_only=True,predictions=rows,excluded=data['excluded']))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        atomic(a.out/'latest.json',dict(date=str(day),history_through=str(through),research_only=True,predictions=[],error=str(exc)))
    finally:
        if output.exists():output.unlink()
if __name__=='__main__':main()
