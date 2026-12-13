"""Locked 2026 Jan-Sep history. Outcome diagnostics never enter test scoring."""
import csv,gzip,io,json,math,tempfile,itertools
from collections import Counter,defaultdict
from pathlib import Path
from annual_tail import source,sha,ar,dump
from annual_order_trial import ROOT,DEST,CUT,features,signals,top,ORDERS
from annual_conditional import restore,report
OUT=ROOT/'interaction-v1'
LANES=range(1,7)
N=[tuple(map(int,t)) for t in ORDERS]

def races(manifest):
    raw=(ROOT/'all.csv.gz').read_bytes()
    assert sha(raw)==manifest['files']['all.csv.gz']
    days=defaultdict(list)
    for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig'))):
        if r['grade1']:days[r['date']].append(r)
    with tempfile.TemporaryDirectory() as tmp:
        for d in manifest['days']:
            day=d['day']
            if day not in days:continue
            def load(kind):
                f=d['files'][kind]
                raw=source(f['ref'],f'raw/{day}/{kind}'+day[2:].replace('-','')+'.lzh')
                assert sha(raw)==f['sha']
                path=Path(tmp)/'file.lzh';path.write_bytes(raw)
                return (ar.program if kind=='B' else ar.results)(ar.text(path))
            book=load('B')
            results=load('K') if day<CUT else None
            for r in days[day]:
                v,n=int(r['venue']),int(r['race'])
                yield (day,v,n),book[v,n],results[v,n][0] if results else None,r

def history():
    return dict(st=defaultdict(lambda:[0.,0]),style=defaultdict(lambda:[0,0,0]),defense=defaultdict(lambda:[0,0]),
                pair=defaultdict(lambda:[0,0]),meetings=[])

def update(db,b,lanes,method):
    assert all(b[i][0]==lanes[i][0] for i in LANES)
    for i in LANES:
        reg,place,course,st=lanes[i]
        if st is not None and 0<=st<=.99:
            a=db['st'][reg];a[0]+=st;a[1]+=1
        if i==1:
            a=db['defense'][reg];a[0]+=int(place<=3);a[1]+=1
        elif place==1 and method:
            a=db['style'][reg];a[0]+=int(method in ('まくり','捲り'))
            a[1]+=int(method in ('差し','まくり差し','捲り差し'));a[2]+=1
        for j in range(i+1,7):
            other,rank=lanes[j][:2]
            db['meetings'].append((i,j,reg,other,int(place<rank)))

def freeze(db):
    counts=Counter((i,j) for i,j,*_ in db['meetings'])
    wins=Counter((i,j) for i,j,_,_,hit in db['meetings'] if hit)
    for i,j,u,v,hit in db.pop('meetings'):
        delta=hit-wins[i,j]/counts[i,j]
        a=db['pair'][u,v];a[0]+=delta;a[1]+=1
        a=db['pair'][v,u];a[0]-=delta;a[1]+=1

def predict(db,b,q,h):
    regs={i:b[i][0] for i in LANES}
    st={};style={};duel=Counter();seen=0
    for i,k in regs.items():
        s,n=db['st'].get(k,(0,0))
        st[i]=(s+20*.16)/(n+20)
        m,d,n=db['style'].get(k,(0,0,0))
        style[i]=(m-d)/(n+10)
    for i,j in itertools.combinations(LANES,2):
        w,n=db['pair'].get((regs[i],regs[j]),(0,0))
        residual=w/(n+8)
        duel[i]+=residual;duel[j]-=residual
        seen+=int(n>0)
    kept,n=db['defense'].get(regs[1],(0,0))
    defense=(kept+.82*10)/(n+10)-.82
    edge={i:st[i-1]-st[i] for i in range(2,7)}
    edge[1]=st[2]-st[1]
    attack={i:max(-1.,min(1.,edge[i]*18+style[i])) for i in (3,4)}
    starts=[];pairs=[];inter=[]
    for i,j,k in N:
        starts.append(8*edge[i]+3*(.16-st[j])+1.5*(.16-st[k]))
        pairs.append(.42*duel[i]+.26*duel[j]+.14*duel[k])
        z=0
        if i in attack:
            # For an attacking winner, distinguish outer followers and resistance by lane one.
            z=attack[i]*(.55*(j in (i+1,i+2))+.32*(k in (i+1,i+2))-.4*(j==1)-.2*(k==1))
            z+=defense*(1.2 if j==1 else .65 if k==1 else -.8)
        inter.append(z)
    def choose(weights,*terms):
        return top([p*math.exp(sum(a)) for p,a in zip(weights,zip(*terms))])
    picks=dict(usual=top(q),high=top(h),start=choose(h,starts),pair=choose(h,pairs),
               follow=choose(h,inter),combined=choose(h,starts,pairs,inter),usual_combined=choose(q,starts,pairs,inter))
    return picks,edge,attack,seen

def diag(c,t,y,i):
    c['n']+=1;c['high']+=int(y>=10000);c['win']+=int(t[0]==i)
    c['outside']+=int(1 not in t)
    if t[0]==i:
        c['followers']+=int(bool(set(t[1:])&{i+1,i+2}))
        c['one_second']+=int(t[1]==1);c['one_third']+=int(t[2]==1)
        c['one_out']+=int(1 not in t);c['win_high']+=int(y>=10000)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT/'manifest.json').read_text())
    saved=json.loads((DEST/'summary.json').read_text())
    z=json.loads((DEST/'models.json').read_text())
    ordinary,tail=[restore(v) for v in z['models'][:2]]
    raw=(DEST/'audit.csv.gz').read_bytes()
    assert sha(raw)==saved['rows_sha256']
    prior={(r['day'],int(r['venue']),int(r['race'])):r for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig')))}
    db=history();train=0;counts=Counter();groups=defaultdict(list);diagnostics=defaultdict(Counter)
    s=io.StringIO();w=csv.writer(s)
    w.writerow(['date','venue','race','result','payout','edge3','edge4','attack3','attack4','known_pairs','usual','high','start','pair','follow','combined','usual_combined'])
    for key,b,lanes,row in races(manifest):
        day,v,n=key
        method=row['method'].replace('捲','まく')
        if day<CUT:
            update(db,b,lanes,method);train+=1
            continue
        if "meetings" in db:freeze(db)
        assert lanes is None and train==39389
        x=features(b,v,n);q=ordinary.dist(x);h=tail.dist(x)
        picks,edge,attack,seen=predict(db,b,q,h)
        assert picks['usual']==prior[key]['usual'].split('/') and picks['high']==prior[key]['high'].split('/')
        thresholds=z['thresholds']
        flags=[l for l,p,cut in zip((3,4,5),signals(q)[2:],thresholds[2:]) if p>=cut]
        targets=['all']+['win'+str(i) for i in flags]
        for i in (3,4):
            if edge[i]>=.01:targets.append('edge'+str(i))
            if i in flags and attack[i]>0:targets.append('attack'+str(i))
        if seen:targets.append('known')
        # Only after selecting tickets and groups, access realized outcomes.
        t=row['trifecta'];y=int(row['yen'])
        for g in targets:
            for group in (g,g+'/'+day[:7]):groups[group].append((t,y,picks))
        counts['known_pairs']+=seen;counts['known_races']+=int(seen>0)
        for i in (3,4):
            for g in ('all','fast' if edge[i]>=.01 else 'other'):
                diag(diagnostics[str(i)+'/'+g],tuple(map(int,t)),y,i)
            if int(t[0])==i:
                diag(diagnostics[str(i)+'/actual/'+(method or 'unknown')],tuple(map(int,t)),y,i)
        w.writerow([*key,t,y,edge[3],edge[4],attack[3],attack[4],seen,*['/'.join(ts) for ts in picks.values()]])
    assert len(groups['all'])==len(prior)==9728
    raw=gzip.compress(s.getvalue().encode('utf-8-sig'),mtime=0)
    (OUT/'audit.csv.gz').write_bytes(raw)
    summary=dict(research_only=True,production_eligible=False,retrospective=True,train=train,cut=CUT,
                 historical_st=sum(v[1] for v in db['st'].values()),historical_players=len(db['st']),
                 historical_styles=sum(v[2] for v in db['style'].values()),coverage=counts,sha=sha(raw),
                 diagnostics=diagnostics,groups={g:report(rs) for g,rs in groups.items()})
    dump(OUT/'summary.json',summary)
if __name__=='__main__':run()
