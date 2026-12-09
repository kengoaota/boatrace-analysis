"""Read-only saved-data storage benchmark, not a production migration.

Keep original source bytes and versions. One SQLite database contains one payload
per SHA256 and separate path references. No reforecasting, no external requests.
Compare the actual legacy settlement functions and preview assembly against the
same immutable files, including missing-path behavior. Benchmark setup separately.
"""
import argparse,contextlib,hashlib,json,random,sqlite3,statistics,sys,time
from datetime import datetime,timedelta
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

SCHEMA="""
CREATE TABLE objects(sha TEXT PRIMARY KEY,payload BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE paths(namespace TEXT NOT NULL,path TEXT NOT NULL,
 sha TEXT NOT NULL REFERENCES objects(sha),PRIMARY KEY(namespace,path)) WITHOUT ROWID;
CREATE TABLE manifest(namespace TEXT PRIMARY KEY,commit_sha TEXT NOT NULL) WITHOUT ROWID;
"""
def digest(raw):return hashlib.sha256(raw).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def file_read(path,default=None):return json.loads(path.read_text()) if path.is_file() else default

class Store:
    def __init__(self,db,namespace,root):
        self.db=db;self.namespace=namespace;self.root=root
    def read(self,path,default=None):
        key=path.relative_to(self.root).as_posix()
        row=self.db.execute("SELECT o.payload FROM paths p JOIN objects o ON o.sha=p.sha WHERE p.namespace=? AND p.path=?",(self.namespace,key)).fetchone()
        return json.loads(row[0].decode('utf-8')) if row is not None else default
    def glob(self,path,pattern):
        # Exact directory listing needed by the unchanged settlement engine.
        if pattern!='*.json':raise AssertionError('unsupported glob: '+pattern)
        prefix=path.relative_to(self.root).as_posix()+'/'
        # Match a prefix literally; filter only direct child files.
        rows=self.db.execute("SELECT path FROM paths WHERE namespace=? AND path>=? AND path<? ORDER BY path",(self.namespace,prefix,prefix+'\uffff'))
        return iter([self.root/p for (p,) in rows if p.endswith('.json') and '/' not in p[len(prefix):]])

def build(a):
    start=time.perf_counter()
    db=sqlite3.connect(a.out/'saved-day-benchmark.sqlite')
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript(SCHEMA)
    counts={}
    for namespace,root,sha in [('live',a.live,a.live_sha),('research',a.research,a.research_sha)]:
        files=0;bytes_=0
        with db:
            db.execute('INSERT INTO manifest VALUES(?,?)',(namespace,sha))
            for day in a.days:
                folder=root/day
                assert folder.is_dir(),str(folder)
                for path in sorted(folder.rglob('*.json')):
                    raw=path.read_bytes()
                    json.loads(raw.decode('utf-8'))
                    h=digest(raw)
                    db.execute('INSERT OR IGNORE INTO objects VALUES(?,?)',(h,raw))
                    db.execute('INSERT INTO paths VALUES(?,?,?)',(namespace,path.relative_to(root).as_posix(),h))
                    files+=1;bytes_+=len(raw)
        counts[namespace]={'files':files,'logical_bytes':bytes_}
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    count,size=db.execute('SELECT count(*),sum(length(payload)) FROM objects').fetchone()
    assert count>0
    total=sum(x['files'] for x in counts.values())
    assert db.execute('SELECT count(*) FROM paths').fetchone()[0]==total
    db.close()
    return dict(namespaces=counts,paths=total,unique_payloads=count,exact_duplicate_paths=total-count,logical_bytes=sum(x['logical_bytes'] for x in counts.values()),unique_payload_bytes=size,sqlite_bytes=(a.out/'saved-day-benchmark.sqlite').stat().st_size,build_seconds=time.perf_counter()-start)

def verify_bytes(db,a):
    n=0
    for ns,root in [('live',a.live),('research',a.research)]:
        for path,sha,raw in db.execute('SELECT p.path,p.sha,o.payload FROM paths p JOIN objects o ON o.sha=p.sha WHERE namespace=?',(ns,)):
            assert digest(raw)==sha and (root/path).read_bytes()==raw
            n+=1
    return n

def preview_inputs(root,reader):
    from model.runtime import boat_data,JST
    from model.preview_policy import select_preview
    schedule=reader(root/'schedule.json',{}).get('races',{})
    out={}
    for key,r in sorted(schedule.items()):
        if not r.get('deadline_jst'):continue
        cut=datetime.fromisoformat(f"{root.name}T{r['deadline_jst']}:00+09:00")
        now=cut-timedelta(microseconds=1);rev=cut.strftime('%H%M')
        rec=[reader(root/'timed'/key/f'{rev}-{s:02}.json',{}) for s in (20,15,10,8)]
        rec.append(reader(root/'exhibition_live'/key/f'{rev}.json',{}))
        candidates=[reader(root/f/f'{key}.json',{}) for f in ('morning_entries','recovery_entries','archive_entries')]
        candidates.extend(p.get('pages',{}).get('racelist',{}) for p in rec)
        out[key]={'entries':[boat_data(p) for p in candidates if p.get('status')=='saved'],
                  'preview':select_preview(rec,cut,now),
                  'result':reader(root/'results'/f'{key}.json',{}),
                  'odds_slots':[{k:x.get('odds') for k,x in p.get('pages',{}).items() if k in ('odds3t','odds3f')} for p in rec]}
    return out

def settlement(root,reader,glob=None):
    from model import score_day,trifecta,flexible_market,exhibition14_dual
    modules=(score_day,trifecta,flexible_market,exhibition14_dual)
    outputs={}
    # Always capture the calculated output, even if the existing score is identical.
    names={'backtest_day.json','trifecta_backtest_day.json','flexible_market_trifecta_backtest_day.json','exhibition14_dual_backtest_day.json'}
    def read(path,default=None):
        return default if path.name in names else reader(path,default)
    def write(path,obj):outputs[path.name]=obj
    with contextlib.ExitStack() as st:
        for m in modules:
            st.enter_context(patch.object(m,'read',read))
            st.enter_context(patch.object(m,'write_json',write))
        if glob is not None:
            def list_from_db(path,pattern):return glob(path,pattern)
            st.enter_context(patch.object(Path,'glob',list_from_db))
        score_day.write_day(root)
        trifecta.score_to_file(root)
        flexible_market.score(root)
        exhibition14_dual.score(root)
    assert set(outputs)==names
    return outputs

def research_inputs(root,reader):
    latest=reader(root/'latest.json',{})
    x=reader(root/'x20_latest.json',{})
    data=[]
    for r in latest.get('races',[]):
        rev=datetime.fromisoformat(r['cutoff']).strftime('%H%M')
        for model,m in sorted(r.get('methods',{}).items()):
            if m.get('status')=='saved':
                p=reader(root/'predictions'/r['key']/rev/f'{model}.json',{})
                assert p.get('status')=='saved',f"missing saved {r['key']} {model}"
                data.append(p)
    for r in x.get('races',[]):
        if r.get('status')=='saved':
            rev=datetime.fromisoformat(r['cutoff']).strftime('%H%M')
            p=reader(root/'x20_predictions'/r['key']/rev/'X20_60d_venue_frozen.json',{})
            assert p.get('status')=='saved'
            data.append(p)
    return [latest,x,data,reader(root/'score.json',{})]

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    summary=build(a)
    db=sqlite3.connect(f"file:{a.out/'saved-day-benchmark.sqlite'}?mode=ro",uri=True)
    assert verify_bytes(db,a)==summary['paths']
    store=Store(db,'live',a.live);research=Store(db,'research',a.research)
    # SQLite uses only virtual paths and database lookups, not the original JSON.
    virtual=Path('/__saved_day_virtual_live__')
    virtual_research=Path('/__saved_day_virtual_research__')
    assert not virtual.exists() and not virtual_research.exists()
    sql=Store(db,'live',virtual);sql_r=Store(db,'research',virtual_research)
    jobs={
        'preview_and_odds':(lambda:[preview_inputs(a.live/d,file_read) for d in a.days],lambda:[preview_inputs(virtual/d,sql.read) for d in a.days]),
        'settlement_four_engines':(lambda:[settlement(a.live/d,file_read) for d in a.days],lambda:[settlement(virtual/d,sql.read,sql.glob) for d in a.days]),
        'research_predictions':(lambda:[research_inputs(a.research/d,file_read) for d in a.days],lambda:[research_inputs(virtual_research/d,sql_r.read) for d in a.days])
    }
    tests={}
    for name,(files,sqlite) in jobs.items():
        f=files();s=sqlite();assert f==s,name+' output mismatch'
        assert canonical(f)==canonical(s),name+' serialization mismatch'
        times={'json':[],'sqlite':[]}
        expected=digest(canonical(f))
        for i in range(a.rounds):
            order=[('json',files),('sqlite',sqlite)]
            if i%2:order.reverse()
            for label,fn in order:
                start=time.perf_counter();value=fn();elapsed=time.perf_counter()-start
                assert digest(canonical(value))==expected
                times[label].append(elapsed)
        med={k:statistics.median(v) for k,v in times.items()}
        tests[name]={'equal':True,'output_sha256':expected,'seconds':times,'median_seconds':med,'sqlite_to_json_ratio':med['sqlite']/med['json']}
    db.close()
    # No automatic cutover: benchmark excludes live writes, checkout, update and publication.
    report={'schema':'saved-day-single-source-benchmark-v1','research_only':True,
            'days':a.days,'source_commits':{'live':a.live_sha,'research':a.research_sha},
            'storage':summary,'byte_parity':True,'workloads':tests,
            'read_speed_gate_passed':all(x['sqlite_to_json_ratio']<=1.0 for x in tests.values()),
            'production_eligible':False,
            'limitations':['Closed-day immutable snapshot benchmark; no official requests or recalculated forecasts.',
             'No live write latency, multi-worker concurrency, or whole-day incremental update benchmark yet.',
             'Existing normalized annual database remains authoritative; this is a disposable hot-read storage prototype.',
             'Model coefficients and policies are unchanged; distinct definitions are not merged.']}
    (a.out/'storage-report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('live','research','out'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('live-sha','research-sha'):p.add_argument('--'+k,required=True)
    p.add_argument('--days',nargs='+',required=True)
    p.add_argument('--rounds',type=int,default=5)
    run(p.parse_args())
