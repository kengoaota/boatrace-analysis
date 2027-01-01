"""Joint route study. No current-race labels are accepted by score()."""
from collections import Counter,defaultdict
from math import log,exp
from x20_turn_model import E,M,S,Z,O,clip,norm
from x20_order_choice import Choice
from x20_prior_model import matrix,STYLES
def frames(q,k,h):
    f,x=q['f'],q['x']
    rows=f['rows']
    line=f['line']
    prices=x['book']
    prices=norm({t:1/p for t,p in prices.items()}) if prices else q['dist']
    win={a:sum(v for t,v in prices.items() if t[0]==a) for a in line}
    course={a:i for i,a in enumerate(line,1)}
    mix={(a,m):p for a,m,p in matrix(f,x['entry'],k[:2],h,'mix')}
    heads={}
    forms={}
    for a in line:
        i=course[a]
        z=rows[a]
        heads[a]=(z['win'],[clip(3*log(win[a]/z['win']),2),clip(log(z['win']*6),2),
                    float(i==1),float(i==2),float(i==3),float(i>=5)])
        if i==1:continue
        raw=z['moves']['player']
        adj=norm({m:mix[a,m]/z['win'] if m!=O else max(1-sum(mix[a,m1] for m1 in (M,S,Z))/z['win'],1e-8) for m in STYLES})
        # Relative chance of a runner when a wins vs the rest of the board.
        def contrast(pred):
            def rate(keys):
                return sum(n for t,n in prices.items() if keys(t) and pred(t[1]))/max(1e-10,sum(n for t,n in prices.items() if keys(t)))
            return clip(4*(rate(lambda t:t[0]==a)-rate(lambda t:t[0]!=a and not pred(t[0]))),1.5)
        stats=[contrast(lambda b:b==line[0]),contrast(lambda b:course[b]>i),contrast(lambda b:b==line[i-2])]
        diff=clip(3*log(win[a]/z['win']),2)
        stats+= [diff,clip(log(win[a]*6),2),float(i==2)]
        for mode in ('joint','jointMix'):
            forms[mode,a]={}
            for m in STYLES:
                sign={M:1.,Z:-.25,S:-1.,O:0}[m]
                features=[sign*v for v in stats]+[float(m==Z)*v for v in stats[:3]]
                forms[mode,a][m]=((adj if mode=='jointMix' else raw)[m],features)
        forms['direct',a]={}
        for m in STYLES:
            force=clip(1.4*(stats[1]-stats[0]),1.2)
            forms['direct',a][m]=(raw[m]*exp(force*{M:.65,Z:-.15,S:-.5,O:0}[m]),[])
    return heads,forms,win
def score(q,ff,models):
    heads,forms,win=ff
    line=q['line']
    r=q['f']['rows']
    base={a:z['win'] for a,z in r.items()}
    output={}
    refined=models['head'].prob(heads)
    for mode in ['original','direct','joint','jointMix','markets','trained','trainedMix']:
        p=refined if mode.startswith('trained') else norm({a:(win[a]*base[a])**.5 for a in line}) if mode=='markets' else base
        ss=[]
        for a in line[1:]:
            label=mode.replace('trained','joint')
            if label=='direct':moves=norm({m:z[0] for m,z in forms[label,a].items()})
            elif label.startswith('joint'):moves=models[label].prob(forms[label,a])
            else:moves=r[a]['moves']['player']
            ss.extend((a,m,p[a]*moves[m]) for m in (M,S,Z))
        rank=sorted(ss,key=lambda t:(-t[2],STYLES.index(t[1]),line.index(t[0])))
        primary=max([(line[0],E,p[line[0]]*.94),rank[0]],key=lambda t:t[2])
        output[mode]=(rank,primary)
    return output

def trial():
    import json
    from pathlib import Path
    from x20_prior_test import slate,racers
    from x20_wall8_engine import dawn
    raw=slate()
    h=json.loads(Path('prior-store/predec.json').read_text())
    models={'head':Choice(6,110),'joint':Choice(9,40),'jointMix':Choice(9,40)}
    batches=defaultdict(list)
    for d,k,tickets,q,info,y in raw:batches[d].append((k,q,y))
    totals=defaultdict(Counter)
    pending=[]
    for d,g in sorted(batches.items()):
        later=[]
        for known,w,m,(head,form,_) in pending:
            if known>=dawn(d):
                later.append((known,w,m,(head,form,{})))
                continue
            models['head'].add(head,w)
            for typ in ('joint','jointMix'):
                if (typ,w) in form:models[typ].add(form[typ,w],m if m in STYLES else O)
        pending=later
        for model in models.values():model.finish()
        for k,q,y in g:
            ff=frames(q,k,h)
            plans=score(q,ff,models)
            if not racers(y) or not y['style']:continue
            truth=(y['w'][0],y['style'])
            pending.append((y['known'],*truth,ff))
            inside=(q['line'][0],E)
            groups=['jan'] if d.startswith('2027') else ['all','early' if d<'2026-12-19' else 'mid' if d<'2026-12-25' else 'late']
            for mode,(rank,primary) in plans.items():
                hit=rank[0][:2]==truth
                loss=sum((p-int((a,m)==truth))**2 for a,m,p in rank)
                for tag in groups:
                    totals[tag,mode].update(n=1,boat=rank[0][0]==truth[0],one=hit,three=any(r[:2]==truth for r in rank[:3]),escape=inside==truth,main=primary[:2]==truth,change=inside!=primary[:2],brier=loss)
    for (tag,mode),z in sorted(totals.items()):
        print('RANK',mode,tag,*(z[t] for t in 'n boat one three escape main change'.split()),round(z['brier']/z['n'],6))
    for m,o in models.items():print('COEF',m,o.n,[round(t,4) for t in o.beta])
if __name__=='__main__':trial()
