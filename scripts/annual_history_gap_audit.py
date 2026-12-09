"""Read-only annual coverage audit and normalized historical supplement.
Never label retrospective archive observations as live inputs."""
import argparse,collections,concurrent.futures,datetime,hashlib,json,math,sqlite3,sys,unicodedata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,parse_results,read
from scripts.x20_settlement import payout
from model.preview_policy import select_preview
from model.runtime import JST
def norm(s):return unicodedata.normalize('NFKC',str(s)).strip()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def unique(rows):
    return {l:next(iter(v)) for l,v in rows.items()} if set(rows)==set(range(1,7)) and all(len(v)==1 for v in rows.values()) else {}
def main(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from historical_exhibition_import import fetch,normalize
    start,end=a.start,a.end
    a.out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(f'file:{a.db}?mode=ro',uri=True)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    races=set(tuple(x) for x in db.execute('SELECT DISTINCT day,venue,race FROM races WHERE day BETWEEN ? AND ?',(start,end)))
    E=collections.defaultdict(lambda:collections.defaultdict(set))
    F=collections.defaultdict(lambda:collections.defaultdict(set))
    P=collections.defaultdict(lambda:collections.defaultdict(set))
    for d,v,r,l,reg,nat in db.execute('SELECT DISTINCT day,venue,race,lane,registration,national FROM entries WHERE day BETWEEN ? AND ?',(start,end)):
        if reg and reg>0:E[d,v,r][l].add((reg,nat))
    for d,v,r,l,reg,f,c,st in db.execute('SELECT DISTINCT day,venue,race,lane,registration,finish,course,start FROM finishes WHERE day BETWEEN ? AND ?',(start,end)):
        if reg and reg>0:F[d,v,r][l].add((reg,f,c,st))
    for d,v,r,m,c,y in db.execute("SELECT DISTINCT day,venue,race,market,combination,yen FROM payouts WHERE day BETWEEN ? AND ? AND market IN ('3連単','３連単','3連複','３連複') AND yen>0",(start,end)):
        s=norm(c).replace('=','-');parts=s.split('-')
        if len(parts)==3 and all(x in '123456' and len(x)==1 for x in parts) and len(set(parts))==3:
            m=norm(m);o=tuple(map(int,parts));P[d,v,r][m].add((o if m=='3連単' else tuple(sorted(o)),y))
    byday=collections.defaultdict(set);official_absent={};cancelled=set();livepreview={};live_entries=set();live_results=set()
    for folder in sorted(a.live.glob('2026-*')):
        d=folder.name
        if not start<=d<=end:continue
        for k,s in read(folder/'schedule.json',{}).get('races',{}).items():
            try:
                v,r=map(int,k.split('-'));key=(d,v,r);races.add(key)
                if s.get('status') in ('cancelled','postponed'):cancelled.add(key);continue
                cut=datetime.datetime.fromisoformat(f"{d}T{s['deadline_jst']}:00+09:00")
                rec=records(folder,k,cut.strftime('%H%M'));b,_=entry(folder,k,rec,cut-datetime.timedelta(microseconds=1))
                if b:
                    live_entries.add(key)
                    # Keep official identity separate from database national-rate fields.
                    if not unique(E[key]):
                        for l,row in b.items():E[key][l].add((int(row[0]),None))
                    pv=select_preview(rec,cut,cut-datetime.timedelta(microseconds=1))
                    if pv:
                        boats=sorted(pv['preview']['boats'],key=lambda x:int(x['boat']))
                        livepreview[key]=[(int(x['boat']),int(b[int(x['boat'])][0]),float(x['exhibition_time']),None,None) for x in boats]
                raw=read(folder/'results'/f'{k}.json',{})
                if raw.get('status')=='cancelled':cancelled.add(key);continue
                if raw.get('status')!='confirmed' or datetime.datetime.fromisoformat(raw['fetched_at'])<cut:continue
                live_results.add(key)
                parsed=parse_results(raw)
                if parsed and not unique(F[key]):
                    for l,(reg,f,st) in parsed.items():F[key][l].add((reg,f,None,st))
                absent=[]
                for tab in raw.get('tables',[]):
                    if tab and [norm(x) for x in tab[0][:3]]==['着','枠','ボートレーサー']:
                        absent.extend(int(norm(x[1])) for x in tab[1:] if len(x)>1 and norm(x[0])=='欠' and norm(x[1]) in '123456')
                if absent:official_absent[key]=sorted(set(absent))
                try:
                    o,y,z=payout(raw)
                    if not P[key]['3連単']:P[key]['3連単'].add((o,y))
                    if not P[key]['3連複']:P[key]['3連複'].add((tuple(sorted(o)),z))
                except ValueError:pass
            except (KeyError,ValueError,TypeError):continue
    for k in races:byday[k[0]].add(k)
    out=sqlite3.connect(a.out/'historical-supplement.sqlite')
    out.executescript("""CREATE TABLE IF NOT EXISTS preview(day TEXT,venue INT,race INT,lane INT,registration INT,time REAL,course INT,st REAL,source_sha TEXT,source TEXT,PRIMARY KEY(day,venue,race,lane));
    CREATE TABLE IF NOT EXISTS identity(day TEXT,venue INT,race INT,lane INT,registration INT,source_sha TEXT,PRIMARY KEY(day,venue,race,lane));
    CREATE TABLE IF NOT EXISTS actual(day TEXT,venue INT,race INT,lane INT,registration INT,finish INT,course INT,st REAL,source_sha TEXT,PRIMARY KEY(day,venue,race,lane));
    CREATE TABLE IF NOT EXISTS days(day TEXT PRIMARY KEY,source TEXT,source_sha TEXT,status TEXT);
    CREATE TABLE IF NOT EXISTS unresolved(day TEXT,venue INT,race INT,kind TEXT,reason TEXT,PRIMARY KEY(day,venue,race,kind));
    CREATE TABLE IF NOT EXISTS recent_payout(day TEXT,venue INT,race INT,market TEXT,combination TEXT,yen INT,PRIMARY KEY(day,venue,race,market));""")
    before=collections.Counter();after=collections.Counter();monthly=collections.defaultdict(collections.Counter);issues=collections.Counter();day_status={}
    def inc(c,k,name):c[name]+=1;monthly[k[0][:7]][name]+=1
    for key in sorted(races):
        d,v,r=key;er=unique(E[key]);fr=unique(F[key])
        before['races']+=1;before['full_entry']+=bool(er and all(x[1] is not None for x in er.values()))
        before['official_identity']+=bool(er)
        before['normal_course']+=bool(fr and {x[1] for x in fr.values()}==set(range(1,7)) and {x[2] for x in fr.values()}==set(range(1,7)))
        before['paired_payout']+=bool(len(P[key]['3連単'])==len(P[key]['3連複'])==1)
        if key in live_results:
            for m,values in P[key].items():
                if len(values)==1:
                    o,y=next(iter(values));out.execute('INSERT OR IGNORE INTO recent_payout VALUES(?,?,?,?,?,?)',(*key,m,'-'.join(map(str,o)),y))
    def process(d,doc,url,sha,error):
        day=d.isoformat();day_status[day]=error or 'ok';out.execute('INSERT OR REPLACE INTO days VALUES(?,?,?,?)',(day,url,sha,error or 'ok'))
        for key in sorted(byday[day]):
            _,v,r=key;er=unique(E[key]);fr=unique(F[key]);normal=bool(fr and {x[1] for x in fr.values()}==set(range(1,7)))
            inc(after,key,'races')
            if key in cancelled:inc(after,key,'cancelled');continue
            full=bool(er and all(x[1] is not None for x in er.values()))
            if full:inc(after,key,'full_entry')
            else:inc(after,key,'full_entry_missing')
            identity={l:x[0] for l,x in er.items()}
            frids={l:x[0] for l,x in fr.items()}
            if identity and frids and identity!=frids:
                issues['entry_result_identity_conflict']+=1;identity={}
            if not identity and frids and normal:identity=frids
            race=None
            try:race=doc['programs']['stadiums'][str(v)]['races'][str(r)]
            except (KeyError,TypeError):pass
            if race is not None:
                try:
                    assert (race['date'],int(race['stadium_number']),int(race['race_number']))==key
                    racers=race['racers'];assert set(racers)==set('123456')
                    ids={l:int(racers[str(l)]['number']) for l in range(1,7)}
                    assert all(int(racers[str(l)]['entry_number'])==l for l in ids)
                    if identity!=ids:raise ValueError('registration_mismatch_or_unverified')
                    if not er:
                        out.executemany('INSERT OR IGNORE INTO identity VALUES(?,?,?,?,?,?)',[(*key,l,reg,sha) for l,reg in ids.items()])
                        inc(after,key,'recovered_identity')
                    ex=normalize(day,v,r,race)
                    assert all(ids[l]==reg for l,reg,*_ in ex)
                    out.executemany('INSERT OR IGNORE INTO preview VALUES(?,?,?,?,?,?,?,?,?,?)',[(*key,l,reg,t,c,st,sha,url) for l,reg,t,c,st in ex])
                except (AssertionError,KeyError,TypeError,ValueError,AttributeError) as exc:
                    issues['archive_preview:'+str(exc)[:150]]+=1
                if normal and identity:
                    try:
                        rr=race['result'];assert (rr['date'],int(rr['stadium_number']),int(rr['race_number']))==key
                        b=rr['racers'];assert set(b)==set('123456');rows=[]
                        for l in range(1,7):
                            x=b[str(l)];reg=int(x['number']);f=int(x['place_number']);c=int(x['course_number']);st=x.get('start_timing');st=float(st) if st is not None else None
                            assert int(x['entry_number'])==l and reg==fr[l][0] and f==fr[l][1] and (fr[l][2] is None or c==fr[l][2]) and (fr[l][3] is None or st is not None and abs(st-fr[l][3])<1e-7)
                            rows.append((*key,l,reg,f,c,st,sha))
                        assert sorted(x[6] for x in rows)==list(range(1,7))
                        if not all(fr[l][2] in range(1,7) for l in fr):out.executemany('INSERT OR IGNORE INTO actual VALUES(?,?,?,?,?,?,?,?,?)',rows)
                    except (AssertionError,KeyError,ValueError,TypeError) as exc:issues['archive_course:'+str(exc)[:150]]+=1
            if identity:inc(after,key,'verified_identity')
            else:inc(after,key,'identity_missing');out.execute('INSERT OR REPLACE INTO unresolved VALUES(?,?,?,?,?)',(*key,'identity','no unique official registration'))
            n=out.execute('SELECT count(*) FROM preview WHERE day=? AND venue=? AND race=?',key).fetchone()[0]
            if n==6:inc(after,key,'archive_preview_complete')
            elif key in livepreview:
                out.executemany('INSERT OR IGNORE INTO preview VALUES(?,?,?,?,?,?,?,?,?,?)',[(*key,l,reg,t,c,st,None,'saved_predeadline_live') for l,reg,t,c,st in livepreview[key]])
                inc(after,key,'live_preview_complete')
            elif key in official_absent:inc(after,key,'official_absence')
            else:inc(after,key,'preview_unresolved');out.execute('INSERT OR REPLACE INTO unresolved VALUES(?,?,?,?,?)',(*key,'preview',error or 'missing_or_unverified_archive_preview'))
            c=out.execute('SELECT count(*) FROM actual WHERE day=? AND venue=? AND race=?',key).fetchone()[0]
            if normal and {x[2] for x in fr.values()}==set(range(1,7)):inc(after,key,'official_course_complete')
            elif c==6:inc(after,key,'recovered_course')
            elif not normal:inc(after,key,'nonstandard_or_missing_finish')
            else:inc(after,key,'course_unresolved');out.execute('INSERT OR REPLACE INTO unresolved VALUES(?,?,?,?,?)',(*key,'course',error or 'missing_or_unverified_course'))
            p=P[key]
            if len(p['3連単'])==len(p['3連複'])==1 and tuple(sorted(next(iter(p['3連単']))[0]))==next(iter(p['3連複']))[0]:inc(after,key,'paired_payout')
            else:inc(after,key,'payout_missing_or_nonstandard');out.execute('INSERT OR REPLACE INTO unresolved VALUES(?,?,?,?,?)',(*key,'payout','missing_or_nonstandard'))
        out.commit()
    days=[datetime.date.fromisoformat(d) for d in sorted(byday)]
    denied=False
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0,len(days),2):
            batch=days[i:i+2]
            for d,doc,url,sha,error in pool.map(fetch,batch):
                process(d,doc,url,sha,error)
                denied|=error in ('http_401','http_403','http_429')
            if denied:
                for d in days[i+2:]:process(d,None,None,None,'not_attempted_access_stop')
                break
    integrity=out.execute('PRAGMA integrity_check').fetchone()[0];assert integrity=='ok'
    assert after['races']==len(races)
    assert sum(after[k] for k in ('archive_preview_complete','live_preview_complete','official_absence','preview_unresolved','cancelled'))==len(races)
    all_days=[(datetime.date.fromisoformat(start)+datetime.timedelta(days=i)).isoformat() for i in range((datetime.date.fromisoformat(end)-datetime.date.fromisoformat(start)).days+1)]
    summary=dict(scope=[start,end],research_only=True,retrospective=True,source_database_read_only=True,official_base=before,after=after,monthly={k:dict(v) for k,v in monthly.items()},issues=issues,source_days=day_status,days_without_official_race_index=[d for d in all_days if d not in byday],integrity=integrity,limitations=['Historical archive cannot establish predeadline availability','Recovered registration identity is not a complete reconstructed entry card','Payouts must originate in official stored sources; missing and nonstandard remain distinct from normal settlement','Missing source or identity mismatch stays unresolved; no fabricated values'])
    dump(a.out/'coverage.json',summary);print(json.dumps({k:summary[k] for k in ('scope','official_base','after','integrity','days_without_official_race_index')},ensure_ascii=False))
    out.close();db.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('db','adapter','live','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--start',default='2026-01-01');p.add_argument('--end',default='2026-12-09')
    main(p.parse_args())
