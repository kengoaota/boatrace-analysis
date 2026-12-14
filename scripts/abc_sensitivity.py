"""Untimed annual scenario and separate frozen 5-method evaluation."""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
import hashlib, gzip, itertools, json, math

D='123456'
PARAM={'A':(.45,.70,.45,.55),'B':(.55,.75,.45,.55),'C':(.55,.75,.50,.70)}
def read(path):return json.loads(Path(path).read_bytes())
def gz(path):return json.loads(gzip.decompress(next(Path(path).rglob('rows.json.gz')).read_bytes()))
def rid(r):return r['day'],f"{int(r['venue']):02}-{int(r['race']):02}"
stats=defaultdict(lambda:defaultdict(Counter))
counts=Counter()
monthly=defaultdict(Counter)
root=Path('abc-sensitivity')
root.mkdir(exist_ok=True)
out=gzip.open(root/'trace.jsonl.gz','wt')
def test(group,day,key,p,b,bp,bi,e,ep,ei,win,pay,old=None):
    picks={'all':sorted(t+l for t in p for l in D if l not in t)}
    for name,(a,i,c,j) in PARAM.items():
        picks[name]=[t for t in picks['all'] if
            all(l in t[:2] or (bp<a and bi[l]<i) for l in b)
            and all(l not in t or (ep<c and ei[l]<j) for l in e)]
    if old:picks['saved8']=old
    for name,ts in picks.items():
        assert len(ts)==len(set(ts))
        hit=win in ts
        for part in ('total',day[:7],'venue'+key[:2]):
            s=stats[group+'/'+name][part]
            s.update(n=1,bet=int(bool(ts)),hits=int(hit),stake=len(ts)*100,paid=pay*hit,big_hit=int(hit and pay>=10000))
            s['largest']=max(s['largest'],pay*hit)
    out.write(json.dumps([group,day,key,p,b,bp,bi,e,ep,ei,picks,win,pay],separators=(',',':'))+'\n')

from bisect import bisect_right
axes=[list(range(40,66,5)),list(range(55,96,5)),list(range(45,66,5)),list(range(55,101,5))]
steps=[[i/100 for i in l] for l in axes]
keys=list(itertools.product(*[range(len(s)) for s in steps]))
def params(k):return tuple(l[i] for l,i in zip(axes,k))
def idx(p):return tuple(l.index(n) for l,n in zip(axes,p))
def table():return defaultdict(lambda:[0,0,0])
train,hold=table(),table()
def integrate(t):
    for j in range(4):
        for k in keys:
            if k[j]==0:continue
            v=list(k);v[j]-=1
            a=t[k];b=t[tuple(v)]
            for i in range(3):a[i]+=b[i]
def metrics(v):
    n,h,y=v
    return dict(points=n,hits=h,paid=y,profit=y-100*n,roi=round(y/n,3) if n else None)
def bands():
    return defaultdict(lambda:[0,0,0])
prices=bands()
miss=Counter()
def add(v,hit,pay):
    v[0]+=1
    if hit:v[1]+=1;v[2]+=pay
last=None
annual=0
def quotes(day):
    d={}
    for folder in ['2026','supplement-2026']:
        f=Path(f'reference-books/{folder}/{day}.json')
        if f.exists():d.update(read(f)['races'])
    return d
for line in gzip.open('abc-2026/trace.jsonl.gz','rt'):
    group,day,key,p,b,bp,bi,e,ep,ei,picks,win,pay=json.loads(line)
    if group!='market':continue
    annual+=1
    if day!=last:books=quotes(day);last=day
    price={k.replace('-',''):v for k,v in books[key]['trifecta'].items()}
    rank={k:i for i,k in enumerate(sorted(price,key=lambda z:(price[z],z)),1)}
    cohort=train if day<'2026-09-01' else hold
    if pay>=10000:
        miss['total']+=1
        if win[:2] not in p:
            miss['reverse_only' if win[1::-1] in p else 'neither']+=1
        elif any(l not in win[:2] and (bp>=.55 or bi[l]>=.75) for l in b):miss['axis']+=1
        elif win not in picks['B']:miss['exclusion']+=1
        else:miss['hit']+=1
    for t in picks['all']:
        hit=t==win
        for pos in (2,3):
            bx=[bi[l] for l in b if l not in t[:pos]]
            ex=[ei[l] for l in e if l in t]
            k=(bisect_right(steps[0],bp) if bx else 0,bisect_right(steps[1],max(bx)) if bx else 0,
               bisect_right(steps[2],ep) if ex else 0,bisect_right(steps[3],max(ex)) if ex else 0)
            add(cohort[pos,k],hit,pay)
        if t in picks['B']:
            for label in ['rank'+str(bisect_right([5,10,20,40],rank[t]-1)),'odds'+str(bisect_right([10,20,50,100],price[t]))]:
                add(prices[label],hit,pay)
def build(d,pos):
    tmp=table()
    for k in keys:tmp[k]=d[pos,k]
    integrate(tmp)
    return tmp
grid={}
for pos in (2,3):
    u,v=build(train,pos),build(hold,pos)
    for k in keys:
        grid[(pos,)+params(k)]=dict(train=metrics(u[k]),hold=metrics(v[k]),total=metrics([x+y for x,y in zip(u[k],v[k])]))
assert annual==49134 and len(grid)==5400
prior=read('abc-2026/summary.json')['summary']
for name,p in PARAM.items():
    z=grid[(2,)+tuple(round(100*v) for v in p)]['total']
    b=prior['market/'+name]
    assert (z['points']*100,z['hits'],z['paid'])==(b['stake'],b['hits'],b['paid'])
assert sum(miss.values())==2*miss['total']
def best(part,field):
    k=max(grid,key=lambda k:grid[k][part][field])
    return [k,grid[k]]
result=dict(n=annual,explored=len(grid),best_train=best('train','roi'),best_profit=best('train','profit'),
    annual_max=best('total','roi'),hold_max=best('hold','roi'),
    annual_positive=sum(v['total']['profit']>0 for v in grid.values()),
    bands={k:metrics(v) for k,v in sorted(prices.items())},big=miss,
    protocol='Position 2/3, axis joint and individual, exclusion joint and individual in percent. Train Jan-Aug, hold Sep-Dec already explored in prior summaries. Untimed market proxies only. B ranks 1-5/6-10/11-20/21-40/41+, ties by ticket. Odds <10/10-20/20-50/50-100/100+. Misses counted sequentially.')
with gzip.open(root/'grid.json.gz','wt') as f:json.dump({str(k):v for k,v in grid.items()},f)
day='2026-12-14'
live=Path('live-data/live')/day
xs={x['key']:x for x in read('x20/'+day+'/x20_latest.json')['races']}
for a in read(live/'exacta_latest.json')['races']:
    key=a['key']
    x=xs.get(key,{})
    b=x.get('production_axis8')
    e=x.get('exclusion24')
    methods=list(a['methods'].values())+[x.get('research_exacta_x20')]
    if not b or not e or len(methods)!=5 or x.get('status')!='saved' or a['cutoff']!=x['cutoff']:continue
    if any(not y or y.get('retrospective') or len(y.get('ranked',[]))<5 for y in methods):continue
    if not all(datetime.fromisoformat(y['calculated_at'])<datetime.fromisoformat(a['cutoff']) for y in methods+[x,b]):continue
    counts['live_five']+=1
    file=live/'results'/(key+'.json')
    if not file.exists():continue
    resultrow=read(file)
    if resultrow['status']!='confirmed':continue
    tables=resultrow['tables']
    if any(any(r) for r in tables[3][1:]):continue
    row=tables[2][1]
    if row[0]!='3連単':continue
    win=''.join(i for i in row[1] if i in D)
    pay=int(''.join(i for i in row[2] if i.isdigit()))
    if len(set(win))!=3 or len(win)!=3:continue
    vs=Counter(t for y in methods for t in set(z['combination'].replace('-','') for z in y['ranked'][:5]))

    ei={str(y['lane']):y['probability'] for y in e['excluded']}
    subset='fit8' if key in '02-10 06-12 03-12 20-03 22-12 12-05 15-06 20-09'.split() else 'later'
    for threshold in (3,4,5):
      p=sorted(t for t,n in vs.items() if n>=threshold)
      for group in ('live'+str(threshold),subset+str(threshold)):
        test(group,day,key,p,list(map(str,b['lanes'])),b['probability'],b['individual_top3'],list(ei),e['joint_probability'],ei,win,pay,b['tickets'])
out.close()
for parts in stats.values():
    for s in parts.values():
        s['profit']=s['paid']-s['stake']
        s['roi']=round(100*s['paid']/s['stake'],2) if s['stake'] else None
        s['hit_pct']=round(100*s['hits']/s['bet'],2) if s['bet'] else None

result['live']={k:v['total'] for k,v in stats.items()}
result['counts']=counts
(root/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(annual,len(grid),counts)
