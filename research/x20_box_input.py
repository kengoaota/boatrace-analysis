"""Read only decisions and official payouts at explicit commits. Never fill a missing live forecast."""
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime
from hashlib import sha256
from x20_flow_inputs import src,turn,DAY,JST,rows,restore,Engine,settle,predict
from x20_prior_scenario import scenario
from x20_cross_runner import runner
from x20_cover_head import heads
import subprocess,json,gzip,re
PIN='fbb27d9fd5ae3740e6e8e4cf3c0ddbc25c04ef8f'
D2='2027-01-02'
STORE=Path('pair-data/ledger.gz')
ROOT=Path('boxes')
C=Counter()

def current():
    root=src.LIVE=turn.LIVE=Path('today')
    stamps=src.snapshot(root,PIN,[D2])
    sch=src.read(root/'live'/D2/'schedule.json')['races']
    state=ROOT/'wall8-state/current.json.gz'
    engine=Engine.read(state)
    live=src.read(ROOT/D2/'wall8.json')
    assert engine.day==D2 and sha256(state.read_bytes()).hexdigest()==live['model']
    print('TODAY',len(sch),len(live['cancelled']),live['unsaved'],live['total']['saved'],live['total']['graded'],flush=True)
    for k,z in sorted(live['races'].items()):
        if k in live['cancelled'] or not z.get('result'):continue
        cut=datetime.fromtimestamp(z['cut'],JST)
        assert z['live'] and z['cut']-60*z['m']<=z['at']<z['cut']-120
        q=None
        if not z.get('route'):
            x=turn.capture(D2,k,cut,sch,stamps)
            if x.get('missing') and z.get('cardSource',{}).get('scope')=='card-only':
                x=restore(x,D2,k,cut,sch[k],stamps,root)
            if src.digest(x)==z['hash']:
                v=restore(x,D2,k,cut,sch[k],stamps,root) if z.get('readingHash') else x
                if v is x or src.digest(v)==z['readingHash']:
                    q,_=predict(engine,D2,k,v)
                    if not z.get('readingHash'):assert q['p']==z['p']
        y=src.outcome(D2,k,cut,stamps)
        assert y.get('w')==z['win'],k
        r=settle(dict(y,day=D2,v=k[:2]),z['p'])
        assert z['result']==[int(r[4]>0),r[2],r[3]]
        yield D2,k,z['p'],q,None,y,None

def payouts(records):
    root=Path('today')
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True)
    assert git('rev-parse','HEAD').strip()==PIN
    git('sparse-checkout','set','--no-cone','/live/2026-12-*/results/*.json','/live/2027-01-0*/results/*.json')
    for rec in records:
        doc=src.read(root/'live'/rec['d']/'results'/(rec['k']+'.json'))
        tabs={}
        for table in doc.get('tables',[]):
            for row in table:
                if len(row)>=3 and src.norm(row[0]) in ['3連複','3連単']:
                    tabs[src.norm(row[0])]=(re.sub('[^1-6]','',src.norm(row[1])),int(re.sub('[^0-9]','',src.norm(row[2])) or 0))
        y=rec['y']
        if tabs.get('3連単')!=(y['w'],y['pay']):continue
        combo,pay=tabs.get('3連複',('',0))
        if combo==''.join(sorted(y['w'])) and pay>0:y['trio']=pay

def ledger():
    x20={p.parent.name:src.read(p)['races'] for p in ROOT.glob('*/x20.json')}
    wall={p.parent.name:src.read(p)['races'] for p in ROOT.glob('*/wall8.json')}
    old=turn.inputs()
    records=[]
    for batch in (rows(),current()):
        for d,k,b,q,_,y,_ in batch:
            if not y.get('w'):
                C['no_return']+=1
                continue
            z=wall.get(d,{}).get(k,{})
            live=bool(z.get('mainRunner') and z.get('scenario') and z.get('live') and z['at']<z['cut']-120)
            if not q and not live:
                C[d+'-no_pair']+=1
                continue
            cut=z['cut'] if z else old[d][k][0]['cut']
            if q:
                plan=scenario(q['f'],q['a'])
                a=plan['boat']
                s=runner(plan,q['a'],q['dist'])['boat']
                if live:
                    assert (a,s)==(z['scenario']['boat'],z['mainRunner']['boat']),(d,k)
                alert=q['a']['boat']+q['a']['follow']
                order=heads(q['f'],'blend')['order'][:2]
                joint=max((t for t in sorted(q['dist']) if t[0]==a),key=q['dist'].get)[1]
                line=q['line']
            else:
                a,s=z['scenario']['boat'],z['mainRunner']['boat']
                alert=z['attack']['boat']+z['attack']['follow']
                order=z['headForecast']['order'][:2]
                line=z['line']
                joint=None
                C['stored_only']+=1
            if live:assert b==z['p'] and y['w']==z['win']
            old2=next((t[1] for t in b if t[0]==a),None)
            row=x20.get(d,{}).get(k,{})
            xs={}
            if row.get('cut')==cut:
                for label in ('X20','pairs','K3','third'):
                    r=row.get('methods',{}).get(label,{})
                    if r.get('live') and 0<r.get('at',0)<cut-120 and r.get('p'):
                        if label in ('X20','pairs') and not all(re.fullmatch('[1-6]{2}',t) and t[0]!=t[1] for t in r['p']):continue
                        xs[label]=r['p']
            records.append(dict(d=d,k=k,b=b,pair=a+s,line=line,live=live,old=old2,joint=joint,
                                alert=alert,order=order,x=xs,y={k:y[k] for k in ('w','pay','pay2','refund')}))
    payouts(records)
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_bytes(gzip.compress(src.encode(records),compresslevel=3,mtime=0))
    print('EXCLUSIONS',dict(C))

def read():
    return json.loads(gzip.decompress(STORE.read_bytes()))

if __name__=='__main__':
    if not STORE.exists():ledger()
    recap=defaultdict(Counter)
    data=read()
    assert len(set((e['d'],e['k']) for e in data))==len(data)
    for e in data:
        x=e['x']
        recap[e['d']].update(n=1,live=e['live'],trio=bool(e['y'].get('trio')),new='X20' in x,old='pairs' in x,
            both='X20' in x and 'pairs' in x,missing=e['old'] is None,refund=bool(e['y']['refund']))
    print('LEDGER',len(data),src.digest(data))
    for d,v in sorted(recap.items()):print('COUNT',d,*v.values())
