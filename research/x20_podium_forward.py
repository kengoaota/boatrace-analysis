"""Apply the already fixed study to a detached Jan 2 production/observation pair."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import re,sys
from x20_podium_replay import previous,fallback,report
from x20_podium_prior import ORIGIN,choices
from x20_flow_inputs import src,turn,restore,Engine,JST,settle,predict
from x20_cover_head import heads

def direction(root,stamps,sch,k,cut,x):
    if not x.get('weather') or not x.get('ex'):return None
    at=datetime.fromtimestamp(x['at'],JST)
    url=f'https://www.boatrace.jp/owpc/pc/race/beforeinfo?hd={cut:%Y%m%d}&jcd={k[:2]}&rno={int(k[-2:])}'
    for path in sorted((root/'live'/ORIGIN/'exhibition_live'/k).glob('*.json')):
        stamp=stamps.get(str(path.relative_to(root)))
        if not stamp or stamp>at.timestamp():continue
        doc=src.read(path)
        p=doc.get('pages',{}).get('beforeinfo',{})
        if not turn.valid(p,cut,at) or src.ts(doc.get('deadline'))!=cut:continue
        if p.get('source')!=url or p.get('page')!='beforeinfo':continue
        fetched=src.ts(p.get('fetched_at')).timestamp()
        if fetched>stamp or [stamp,fetched]!=x['provenance']['ex']:continue
        ex=src.exhibition(p,ORIGIN,k,sch)
        if not ex or ex[0]!=x['ex'] or ex[1]!=x['weather']:continue
        code=p['preview']['weather'].get('wind_direction_css','')
        if re.fullmatch(r'is-wind(?:[1-9]|1[0-6])',str(code)) and ex[1][0]>0:return code

def forecast(z,k,cut,root,stamps,sch,engine,study,follow):
    d=ORIGIN
    b=z['p']
    if z.get('route'):return fallback(b),'five'
    x=turn.capture(d,k,cut,sch,stamps)
    if x.get('missing')=='no_verified_input' and z.get('cardSource',{}).get('scope')=='card-only':
        x=restore(x,d,k,cut,sch[k],stamps,root)
    if src.digest(x)!=z['hash']:return fallback(b),'changed_input'
    if z['m']!=x['m'] or x['at']>z['at']:return fallback(b),'timing'
    original,_=predict(engine,d,k,x)
    assert original['p']==b,k
    q=original
    if z.get('readingHash'):
        view=restore(x,d,k,cut,sch[k],stamps,root)
        if src.digest(view)!=z['readingHash']:return fallback(b),'unverified_card'
        q,_=predict(engine,d,k,view)
    assert heads(q['f'],'blend')==z['headForecast'],k
    ip=round(q['f']['rows'][q['line'][0]]['win'],7)
    assert ip==z['insideProb']
    code=direction(root,stamps,sch,k,cut,x)
    joint,opened,_=choices(follow,b,q,ip,k)
    out,_=study.predict(k,b,q,code,joint,opened)
    assert out['head']['base']==z['headForecast']['order'][0]
    return out,'verified'

def forward(ref):
    trainer,follow=previous(False)
    d=ORIGIN
    root=src.LIVE=turn.LIVE=Path('forward-data')
    stamps=src.snapshot(root,ref,[d])
    sch=src.read(root/'live'/d/'schedule.json')['races']
    published=Path('forward-cards')
    state=published/'wall8-state/current.json.gz'
    live=src.read(published/d/'wall8.json')
    engine=Engine.read(state)
    assert live['day']==engine.day==d and sha256(state.read_bytes()).hexdigest()==live['model']
    pending=[]
    counts=Counter()
    for k,z in sorted(live['races'].items()):
        if k in live['cancelled']:continue
        assert z['live'] and z['cut']-z['m']*60<=z['at']<z['cut']-120 and z['model']==live['model']
        cut=datetime.fromtimestamp(z['cut'],JST)
        if sch.get(k,{}).get('deadline_jst')!=cut.strftime('%H:%M'):
            out,tag=fallback(z['p']),'deadline'
        else:out,tag=forecast(z,k,cut,root,stamps,sch,engine,trainer,follow)
        pending.append((k,cut,out))
        counts[tag]+=1
    print('LOCK_TODAY',len(sch),len(live['cancelled']),len(live['unsaved']),len(pending),
          dict(counts),src.digest([(k,out) for k,cut,out in pending]),flush=True)
    assert len(pending)==live['total']['saved']
    scored=[]
    for k,cut,out in pending:
        z=live['races'][k]
        if not z.get('result'):continue
        y=src.outcome(d,k,cut,stamps)
        assert y.get('w')==z['win'] and y.get('known'),k
        r=settle(dict(y,day=d,v=k[:2]),out['tickets']['base'])
        assert z['result']==[int(r[4]>0),r[2],r[3]]
        scored.append((d,k,out,y))
    assert len(scored)==live['total']['graded']
    print('FINISHED',len(scored),len(pending)-len(scored),live['total']['paid'],live['total']['stake'])
    from x20_podium_scope import diagnose
    diagnose('jan2',scored)
    report('jan2',scored,True)
    for tag,fn in [('weak2',lambda z:z['ip']<.4),('middle2',lambda z:.4<=z['ip']<.6)]:
        report(tag,[r for r in scored if 'ip' in r[2] and fn(r[2])])

if __name__=='__main__':
    assert re.fullmatch('[0-9a-f]{40}',sys.argv[1])
    forward(sys.argv[1])
