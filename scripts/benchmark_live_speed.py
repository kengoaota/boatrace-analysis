"""Bounded production-source and archived-data speed benchmark; no live writes."""
import os,sys,time,json,statistics,copy,random,threading
from pathlib import Path
from datetime import date,timedelta
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from urllib.parse import urlencode
from bs4 import BeautifulSoup
import requests
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect_live import SOURCE,race_index,tables,unordered_odds
from race_pages import parse_odds,parse_preview
import model.venue_research as vr
from model.archives import program,results,text

def timed(fn):
    t=time.perf_counter();r=fn();return time.perf_counter()-t,r
def stats(xs):return {'median_s':round(statistics.median(xs),6),'runs_s':[round(x,6) for x in xs]}
def url(page,day,v=None,r=None):
    q={'hd':day.strftime('%Y%m%d')}
    if v is not None:q.update(jcd=f'{v:02}',rno=r)
    return f'{SOURCE}/{page}?{urlencode(q)}'
tls=threading.local()
def fetch(u,transport):
    if transport=='urllib':
        with urlopen(u,timeout=16) as response:body=response.read(2_000_001)
    else:
        if not hasattr(tls,'session'):tls.session=requests.Session()
        with tls.session.get(u,timeout=(5,16),stream=True) as response:
            response.raise_for_status();body=response.raw.read(2_000_001,decode_content=True)
    if len(body)>2_000_000:raise ValueError('body size')
    return body
def extract(body,page,parser,day):
    doc=BeautifulSoup(body,parser)
    if not doc.select_one('.contentsFrame1'):raise ValueError('missing race content')
    if page=='pay':return race_index(doc,day)
    if page in ('odds3f','odds3t','odds2tf'):
        odds=unordered_odds(doc) if page=='odds2tf' else parse_odds(doc,page)
        return (odds,[(x.get_text(' ',strip=True) if x else None) for x in (doc.select_one('.tab4_time'),doc.select_one('.tab4_refreshText'))])
    if page=='beforeinfo':return (tables(doc),parse_preview(doc))
    return tables(doc)
def network_bench():
    # Closed historical pages, not live quotes. Six URLs x 3 rounds x 3 variants.
    d=date(2026,12,2);v=19;r=12
    pages=['pay','racelist','beforeinfo','odds3f','odds3t','raceresult']
    urls=[(p,url(p,d,None if p=='pay' else v,None if p=='pay' else r)) for p in pages]
    fixtures={};baseline={}
    for p,u in urls:
        try:
            body=fetch(u,'urllib');expected=extract(body,p,'html.parser',d);fixtures[p]=body;baseline[p]=expected
        except Exception as e:print('FIXTURE_ERROR',p,str(e),flush=True)
    parser_rows={}
    for parser in ('html.parser','lxml'):
        match=0;errors=[]
        for p,body in fixtures.items():
            try:
                if extract(body,p,parser,d)==baseline[p]:match+=1
                else:errors.append(p+': mismatch')
            except Exception as e:errors.append(p+': '+str(e))
        ts=[]
        if match==len(fixtures) and fixtures:
            for _ in range(3):
                dt,_=timed(lambda:[extract(body,p,parser,d) for _ in range(3) for p,body in fixtures.items()]);ts.append(dt)
        parser_rows[parser]={'matches':match,'total':len(fixtures),'errors':errors,**(stats(ts) if ts else {})}
    profiles=[('urllib',2),('urllib',4),('session',4)]
    network={str(p):{'times':[],'success':0,'total':0,'errors':[]} for p in profiles}
    # Fixed modest concurrency; alternate order across repetitions.
    for k in range(3):
        for transport,n in profiles[k:]+profiles[:k]:
            rec=network[str((transport,n))]
            def one(task):
                p,u=task
                try:
                    body=fetch(u,transport)
                    obj=extract(body,p,'html.parser',d)
                    return p, obj==baseline.get(p),None
                except Exception as e:return p,False,str(e)
            def batch():
                with ThreadPoolExecutor(max_workers=n) as pool:return list(pool.map(one,[(p,u) for p,u in urls if p in fixtures]))
            elapsed,rows=timed(batch);rec['times'].append(elapsed);rec['total']+=len(rows);rec['success']+=sum(x[1] for x in rows);rec['errors'] += [f'{p}: {err or "mismatch"}' for p,ok,err in rows if not ok]
            time.sleep(.5)
    for r in network.values():r.update(stats(r.pop('times')))
    return {'fixtures':list(fixtures),'parser':parser_rows,'network':network}
def make_methods_variant():
    import inspect
    src=inspect.getsource(vr.methods)
    a="            recent=[z for z in state.ledger if z[1]==venue and day-timedelta(days=14)<=z[0]<day]\n            older=[z for z in state.ledger if z[1]==venue and day-timedelta(days=28)<=z[0]<day-timedelta(days=14)]\n"
    assert a in src
    src=src.replace(a,'').replace('    stats={}',"    lower=day-timedelta(days=14); upper=day-timedelta(days=28)\n    recent=[z for z in state.ledger if z[1]==venue and lower<=z[0]<day]\n    older=[z for z in state.ledger if z[1]==venue and upper<=z[0]<lower]\n    stats={}")
    ns=dict(vr.__dict__);exec(src,ns);return ns['methods']
def predict_variants():
    import inspect,textwrap
    src=textwrap.dedent(inspect.getsource(vr.Research.predict));feat=textwrap.dedent(inspect.getsource(vr.Research.features))
    old="        for vv in np.unique(v):\n            z=[item for dt,items in self.history if dt>=day-timedelta(days=30)\n               for item in items if item[0]==vv]"
    new="        grouped=defaultdict(list)\n        since=day-timedelta(days=30)\n        for dt,items in self.history:\n            if dt>=since:\n                for item in items:grouped[item[0]].append(item)\n        for vv in np.unique(v):\n            z=grouped[vv]"
    assert old.replace('        for','    for',1) not in src or True
    # Dedented function retains four-space body.
    import textwrap
    old=textwrap.dedent(old);new=textwrap.dedent(new)
    old=textwrap.indent(old,'    ');new=textwrap.indent(new,'    ')
    assert old in src
    ns=dict(vr.__dict__);exec(src.replace(old,new),ns)
    assert "np.clip((local or n)-n,-3,3)" in feat
    exec(feat.replace("np.clip((local or n)-n,-3,3)","min(3,max(-3,(local or n)-n))"),ns)
    return ns['predict'],ns['features']
def analysis_bench(raw):
    day=date(2026,12,3);dt,state_result=timed(lambda:vr.replay(raw,day))
    state,error=state_result;assert state is not None,error
    # Test frozen real entries from three different dates using the same prior state for each implementation.
    paths={p.stem[1:]:p for p in Path(raw).rglob('B*.lzh')}
    entries=[]
    for ymd in ('261130','261201','261202'):
        bp=paths[ymd];pp=program(text(bp))
        entries.append([(v,r,{k:(x[0],*x[2:]) for k,x in b.items()}) for (v,r),b in sorted(pp.items()) if set(b)==set(range(1,7))])
    orig_methods=vr.methods;fast_methods=make_methods_variant()
    from types import SimpleNamespace
    def baseline():return {v:orig_methods(state,v,day) for v in range(1,25)}
    def hoisted():return {v:fast_methods(state,v,day) for v in range(1,25)}
    def indexed():
        groups=vr.defaultdict(list)
        for z in state.ledger:groups[z[1]].append(z)
        return {v:fast_methods(SimpleNamespace(ledger=groups[v]),v,day) for v in range(1,25)}
    b=baseline();method_rows={}
    for name,fn in [('baseline',baseline),('hoisted',hoisted),('indexed',indexed)]:
        ts=[]
        for _ in range(3):
            t,out=timed(fn);assert out==b,(name,'method mismatch');ts.append(t)
        method_rows[name]={'equal':True,**stats(ts)}
    predict_fast,features_fast=predict_variants();predict_old=vr.Research.predict;features_old=vr.Research.features
    refs=[predict_old(state,e,day,True) for e in entries];pred={}
    for name,p,f in [('baseline',predict_old,features_old),('grouped',predict_fast,features_old),('scalar',predict_old,features_fast),('both',predict_fast,features_fast)]:
        ts=[]
        vr.Research.predict=p;vr.Research.features=f
        try:
            for _ in range(3):
                t,out=timed(lambda:[state.predict(e,day,True) for e in entries])
                for a,b in zip(refs,out):
                    for x,y in zip(a,b):assert np.array_equal(x,y),(name,'prediction mismatch',np.max(np.abs(x-y)))
                ts.append(t)
            pred[name]={'equal':True,**stats(ts)}
        finally:vr.Research.predict=predict_old;vr.Research.features=features_old
    # Compare repeated monthly lookups (12 races per venue) versus one lookup per venue.
    chosen={v:b['selected'] for v,b in baseline().items()}
    fn=lambda:[vr.monthly_comparison(state,v,chosen[v],day) for v in chosen for _ in range(12)]
    def cached():
        m={v:vr.monthly_comparison(state,v,chosen[v],day) for v in chosen}
        return [m[v] for v in chosen for _ in range(12)]
    comp={}
    for name,f in [('baseline',fn),('cached',cached)]:
        times=[]
        for _ in range(3):
            t,out=timed(f);assert out==cached();times.append(t)
        comp[name]={'equal':True,**stats(times)}
    return {'replay_s':dt,'ledger':len(state.ledger),'entries':[len(e) for e in entries],'methods':method_rows,'predict':pred,'monthly':comp}
if __name__=='__main__':
    output={}
    try:output['collection']=network_bench()
    except Exception as e:output['collection_error']=str(e)
    print('COLLECTION_RESULT '+json.dumps(output,ensure_ascii=False),flush=True)
    output['analysis']=analysis_bench(sys.argv[1])
    Path('speed-benchmark.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print('BENCHMARK_RESULT '+json.dumps(output,ensure_ascii=False),flush=True)
