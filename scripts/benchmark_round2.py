"""Round 2 benchmark: current production baseline, bounded source requests, exact equality."""
import sys,time,json,statistics,inspect,re
from pathlib import Path
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from urllib.parse import urlencode
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import collect_live as cl
import race_pages as rp
import model.venue_research as vr
import model.archives as ar
from bisect import bisect_right

def measure(fn,n=3):
    times=[];outputs=[]
    for _ in range(n):
        t=time.perf_counter();outputs.append(fn());times.append(time.perf_counter()-t)
    return times,outputs
def summary(ts):
    return {'runs':ts,'median':statistics.median(ts),'max':max(ts)}
def variant(fn,changes,extra=None):
    src=inspect.getsource(fn)
    for a,b in changes:
        assert a in src,a
        src=src.replace(a,b)
    ns=dict(fn.__globals__);ns.update(extra or {})
    exec(src,ns)
    return ns[fn.__name__]
def network():
    # Fixed completed race pages; do not use these as live odds or send unbounded traffic.
    d=date(2026,12,2); tasks=[(p,19,r) for p in ('odds3f','odds3t') for r in (9,10,11,12)]
    def one(task):
        p,v,r=task;t=time.perf_counter()
        doc,at,u=cl.request(p,d,v,r)
        odds=rp.parse_odds(doc,p)
        assert len(odds)==(20 if p=='odds3f' else 120)
        assert all(type(o) in (int,float) and o>0 for o in odds.values())
        return task,odds,time.perf_counter()-t,doc
    records={n:[] for n in (3,4)}; fixtures={};refs={}
    # Production reserves separate pools for trio and trifecta. Compare same topology.
    for rnd in range(3):
        for n in ((3,4) if rnd%2==0 else (4,3)):
            t=time.perf_counter(); errors=[]; rows=[]
            with ThreadPoolExecutor(max_workers=n) as p1,ThreadPoolExecutor(max_workers=n) as p2:
                fs=[(task,(p1 if task[0]=='odds3f' else p2).submit(one,task)) for task in tasks]
                for task,f in fs:
                    try:rows.append(f.result())
                    except Exception as exc:errors.append([task,str(exc)])
            elapsed=time.perf_counter()-t
            match=True
            for task,odds,lat,doc in rows:
                if task in refs and refs[task]!=odds:match=False
                refs.setdefault(task,odds);fixtures[task]=doc
            records[n].append({'elapsed':elapsed,'success':len(rows),'expected':len(tasks),'latencies':[x[2] for x in rows],'errors':errors,'equal':match})
            time.sleep(1)
    # Other page types are deliberately fetched only once each for parsing checks.
    other={}
    for p in ('pay','racelist','beforeinfo','raceresult'):
        doc,_,_=cl.request(p,d,None if p=='pay' else 19,None if p=='pay' else 12)
        other[p]=doc
    grid=variant(rp.grid,[("table.select('tr')","table.find_all('tr')")])
    fast_odds=variant(rp.parse_odds,[("soup(raw).select('table')","soup(raw).find_all('table')")],{'grid':grid})
    grid_only=variant(rp.parse_odds,[],{'grid':grid})
    def parse_batch(fn):
        return [fn(doc,task[0]) for _ in range(12) for task,doc in fixtures.items()]
    assert len(fixtures)==8
    ref=parse_batch(rp.parse_odds)
    parser={}
    for name,fn in [('baseline',rp.parse_odds),('grid_only',grid_only),('find_all',fast_odds)]:
        ts,outs=measure(lambda:parse_batch(fn),3)
        assert all(o==ref for o in outs),name
        parser[name]=summary(ts)|{'equal':True}
    fast_tables=variant(cl.tables,[('table.select("tr")','table.find_all("tr")')])
    docs=[*fixtures.values(),*other.values()]
    def table_batch(fn):return [fn(doc) for _ in range(6) for doc in docs]
    base=table_batch(cl.tables);tables={}
    for name,fn in [('baseline',cl.tables),('find_all',fast_tables)]:
        ts,outs=measure(lambda:table_batch(fn),3)
        assert all(o==base for o in outs)
        tables[name]=summary(ts)|{'equal':True}
    print('NETWORK_RESULT '+json.dumps({'pools':{str(n):{'median':statistics.median(x['elapsed'] for x in rows),'max':max(x['elapsed'] for x in rows),'runs':rows} for n,rows in records.items()},'odds_parse':parser,'table_parse':tables},ensure_ascii=False),flush=True)

def analysis(raw):
    day=date(2026,12,3)
    orig=vr.calibrated
    a="int(np.searchsorted(CAL_BINS,p,side='right')-1)"
    faster=variant(orig,[(a,"bisect_right(CAL_BINS,p)-1")],{'bisect_right':bisect_right})
    state,error=vr.replay(raw,day);assert state is not None,error
    def go(fn):
        state.calibration_cache.clear();return fn(state,day)
    expected=go(orig);cal={}
    for name,fn in [('baseline',orig),('bisect',faster)]:
        ts,outs=measure(lambda:go(fn),3)
        assert all(o==expected for o in outs)
        cal[name]=summary(ts)|{'equal':True}
    # Compile existing regexes once instead of performing a cache lookup for every source line.
    changes_p=[("re.match(r'^(\\d{2})BBGN', raw)","B_VENUE.match(raw)"),("re.match(r'^(\\d{1,2})R\\b', line)","B_RACE.match(line)"),("re.search(r'\\d\\d:\\d\\d', line)","B_TIME.search(line)")]
    changes_k=[("re.match(r'^(\\d{2})KBGN',line)","K_VENUE.match(line)"),("re.match(r'^\\s{1,4}(\\d{1,2})R\\s+.+H\\s*\\d+',line)","K_RACE.match(line)")]
    new_p=variant(ar.program,changes_p,{'B_VENUE':re.compile(r'^(\d{2})BBGN'),'B_RACE':re.compile(r'^(\d{1,2})R\b'),'B_TIME':re.compile(r'\d\d:\d\d')})
    new_k=variant(ar.results,changes_k,{'K_VENUE':re.compile(r'^(\d{2})KBGN'),'K_RACE':re.compile(r'^\s{1,4}(\d{1,2})R\s+.+H\s*\d+')})
    sources=[(ar.text(p),ar.text(p.with_name('K'+p.name[1:]))) for p in sorted(Path(raw).rglob('B*.lzh')) if p.with_name('K'+p.name[1:]).is_file()]
    def parse(p,k):return [(p(b),k(r)) for b,r in sources]
    ref=parse(ar.program,ar.results);archive={}
    for name,p,k in [('baseline',ar.program,ar.results),('compiled',new_p,new_k)]:
        ts,outs=measure(lambda:parse(p,k),3)
        assert all(o==ref for o in outs)
        archive[name]=summary(ts)|{'equal':True}
    print('ANALYSIS_RESULT '+json.dumps({'calibration':cal,'archive_parse':archive,'days':len(sources),'ledger':len(state.ledger)}),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='network':network()
    else:analysis(sys.argv[2])
