"""Attach only the wind code from the identical, saved, pre-race observation."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import re,subprocess
from x20_flow_inputs import DAY,LIVE_REF,JST,src,turn,rows,depth,settle,summary
from x20_flow_model import marginal,M,S,Z
from x20_wall8_engine import dawn
from x20_wall_model import racers
from x20_cover_head import heads
from x20_flow_eval import pair
from math import exp
from x20_turn_model import clip

def wind_codes(batch):
    root=Path('closing')
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True)
    git('fetch','--no-tags','-q','--filter=blob:none','--shallow-since=2026-12-07T00:00:00+09:00','origin',LIVE_REF)
    assert git('rev-parse','HEAD').strip()==LIVE_REF
    paths=[f'live/{d}/{part}' for d in ('2026-12-*',DAY) for part in ('exhibition_live/*/*.json','schedule.json')]
    git('sparse-checkout','set','--no-cone',*['/'+p for p in paths])
    stamps={}
    for line in git('log','--first-parent','--format=@%ct','--name-only','--no-renames','--',*paths).splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:stamps.setdefault(line,stamp)
    print('INPUTS',len(stamps),len(list(root.glob('live/2026-12-*/exhibition_live/*/*.json'))),flush=True)
    dec=turn.inputs()
    checks=Counter()
    live=src.read(Path('decisions')/DAY/'wall8.json')['races']
    codes={}
    status=Counter()
    for d,records in batch.items():
        sch=src.read(root/'live'/d/'schedule.json').get('races',{})
        for k,base,q,_ in records:
            tag='dec' if d<DAY else 'jan'
            if not q or not q['x']['weather']:
                status[tag,'unknown']+=1
                continue
            x=dec[d][k][0] if d<DAY else live[k]
            cut=datetime.fromtimestamp(x['cut'],JST)
            at=datetime.fromtimestamp(x['cut']-60*x['m'],JST)
            for path in sorted((root/'live'/d/'exhibition_live'/k).glob('*.json')):
                stamp=stamps.get(str(path.relative_to(root)))
                if not stamp or stamp>at.timestamp():continue
                checks[tag,'stamp']+=1
                doc=src.read(path)
                page=doc.get('pages',{}).get('beforeinfo',{})
                if src.ts(doc.get('deadline'))!=cut or not turn.valid(page,cut,at):continue
                url=f'https://www.boatrace.jp/owpc/pc/race/beforeinfo?hd={cut:%Y%m%d}&jcd={k[:2]}&rno={int(k[-2:])}'
                if page.get('source')!=url or page.get('page')!='beforeinfo':continue
                checks[tag,'url']+=1
                when=src.ts(page['fetched_at']).timestamp()
                if when>stamp:continue
                if d<DAY and [stamp,when]!=x['provenance']['ex']:continue
                checks[tag,'time']+=1
                ex=src.exhibition(page,d,k,sch)
                if not ex or ex[0]!=q['x']['ex'] or ex[1]!=q['x']['weather']:continue
                checks[tag,'ex']+=1
                code=page['preview']['weather'].get('wind_direction_css','')
                if re.fullmatch(r'is-wind(?:[1-9]|1[0-6])',str(code)) and ex[1][0]>0:
                    codes[d,k]=code
                    break
            status[tag,'matched' if (d,k) in codes else 'unverified_or_calm']+=1
    print('WIND_INPUT',dict(status),len(set(k[:2] for d,k in codes)),flush=True)
    print('CHECK',dict(checks),flush=True)
    assert sum(d<DAY for d,k in codes)>0,'No December observation matched'
    return codes

def frame(q,wind,history):
    # Residual relative to this race's existing prediction. No sharing wind IDs across venues.
    dist=q['dist']
    line=q['line']
    position={a:j for j,a in enumerate(line)}
    speed,wave=q['x']['weather']
    strength=min(1.,speed/4+.04*wave)
    def f(t):
        a,b,c=map(position.get,t)
        return [int(a==0),int(a>=3),int(b==0),int(b>=3),int(c==0),int(c>=3),int(0 not in (a,b,c)),int(b>a)]
    h=history[wind]
    n=h['n']
    fx={t:f(t) for t in dist}
    expected=[sum(dist[t]*fx[t][i] for t in dist) for i in range(8)]
    signal=[clip(3*strength*h[i]/(n+28),.35) for i in range(8)]
    adjusted={t:p*exp(sum(x*z for x,z in zip(signal,fx[t]))) for t,p in sorted(dist.items())}
    return n,adjusted,expected,fx,strength

def alternatives(base,dist,active):
    options=dict.fromkeys(('base','wind','windPair','wind3'),base)
    if not active:return options
    count=Counter(t[0] for t in base)
    for name,length in [('wind',0),('windPair',1),('wind3',2)]:
        scores=[(p-dist[u],j,t) for t,p in dist.items() if t not in base
                    for j,u in enumerate(base[2:],2) if u[:length]==t[:length]
                    and (t[0]==u[0] or count[u[0]]>=2) and p>dist[u]]
        if scores:
            _,j,t=max(scores)
            options[name]=base[:j]+[t]+base[j+1:]
            assert len(set(options[name]))==8
    return options

def audit():
    batches=defaultdict(list)
    for d,k,base,q,info,y,ip in rows():batches[d].append((k,base,q,y))
    ids=wind_codes(batches)
    hist=defaultdict(Counter)
    pending=[]
    bags=defaultdict(lambda:defaultdict(list))
    tally=defaultdict(Counter)
    checks=[]
    for d,events in sorted(batches.items()):
        later=[]
        for ts,key,update in pending:
            if ts<dawn(d):hist[key].update(update)
            else:later.append((ts,key,update))
        pending=later
        frozen=[]
        for k,b,q,_ in events:
            key=(k[:2],ids.get((d,k)))
            active=False
            pick=old=None
            dist=learn=None
            if q:
                h=heads(q['f'],'blend')
                old=pick=h['order'][0]
            if key[1]:
                n,dist,expected,fx,strength=frame(q,key,hist)
                learn=(expected,fx,strength)
                active=n>=8
                if active:
                    pre=marginal(q['dist'],1)
                    new=marginal(dist,1)
                    p={a:v*new[a]/pre[a] for a,v in zip(h['order'],h['prob'])}
                    pick=max(p,key=p.get)
            plans=alternatives(b,dist,active)
            control=alternatives(b,q["dist"] if q else None,active)
            plans.update({"plain"+name[4:]:t for name,t in control.items() if name!="base"})
            frozen.append((k,key,old,pick,active,plans,learn))
        checks.append(src.digest([z[:6] for z in frozen]))
        for (k,b,q,y),(kk,key,old,pick,active,plans,learn) in zip(events,frozen):
            assert k==kk
            if not y.get('w'):continue
            g='jan' if d==DAY else 'dec'
            groups=[g] if d==DAY else [g,'early' if d<'2026-12-19' else 'mid' if d<'2026-12-25' else 'late']
            if learn and racers(y) and y.get('known'):
                mean,fx,w=learn
                update=Counter({i:w*(z-mean[i]) for i,z in enumerate(fx[y['w']])})
                update['n']=1
                pending.append((y['known'],key,update))
            for group in groups:
                if q and racers(y) and y.get('style'):
                    tally[group].update(n=1,old=old==y['w'][0],new=pick==y['w'][0],changed=pick!=old)
                tally[group].update(used=active,verified=bool(key[1]))
                for name,tickets in plans.items():
                    bags[group][name].append(settle(dict(y,day=d,v=k[:2]),tickets))
                    tally[group][name]+=tickets!=b
    print('WIND_LOCK',src.digest(checks))
    for group,variants in bags.items():
        print('WIND_DIAG',group,dict(tally[group]))
        for name,rs in variants.items():
            a=summary(rs)
            print('WIND',group,name,tally[group][name],a[0],a[1],a[2],a[5],a[6],a[7],sum(z[3]>800 for z in rs),*pair(rs,variants['base']))
    assert summary(bags['dec']['base'])[5]==-622040 and summary(bags['jan']['base'])[5]==-38660
if __name__=='__main__':audit()
