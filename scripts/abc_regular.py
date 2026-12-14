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
root=Path('abc-regular')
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
axes=[list(range(40,91,5)),list(range(50,96,5)),list(range(30,91,5)),list(range(50,96,5))]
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

# Compare identical races, keep all stakes even when a large payout is discounted.
def add(v,hit,pay):
    v[0]+=1
    if hit:
        v[1]+=1
        if pay<10000:v[2]+=pay
sc=defaultdict(lambda:[0]*8)
def score(name,n,ix,pay):
    s=sc[phase,name]
    s[0]+=1
    s[1]+=n>0
    s[2]+=n*100
    if 0<ix<=n:
        s[3]+=1
        s[4]+=pay
        s[5]+=pay if pay<10000 else 0
        s[6]+=pay<n*100
        s[7]+=pay>n*100
def pack(s):
    n,bet,cost,hits,revenue,regular,loss_hit,net_hit=s
    return dict(n=n,bet=bet,stake=cost,hits=hits,paid=revenue,profit=revenue-cost,ordinary=regular,
        roi=round(100*revenue/cost,3) if cost else 0,regular_roi=round(100*regular/cost,3) if cost else 0,
        loss_hit=loss_hit,net_hit=net_hit)
last=None
annual=0
miss=Counter()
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

    phase='jan_aug' if day<'2026-09-01' else 'sep_dec'
    cohort=train if phase=='jan_aug' else hold
    ordered=sorted(picks['all'],key=lambda t:(price[t],t))
    for name in ('A','B','C','all'):
        chosen=set(picks[name])
        ts=[t for t in ordered if t in chosen]
        ix=ts.index(win)+1 if win in chosen else 0
        score(name,len(ts),ix,pay)
        if name!='B':continue
        if pay<10000:
            if win[:2] not in p:miss['pair']+=1
            elif any(l not in win[:2] and (bp>=.55 or bi[l]>=.75) for l in b):miss['axis']+=1
            elif win not in chosen:miss['exclusion']+=1
            else:miss['hit']+=1
        seen=Counter()
        ranked=[]
        for t in ts:
            seen[t[:2]]+=1
            ranked.append((seen[t[:2]],t))
        for third in range(1,5):
            subset=[t for rank,t in ranked if rank<=third]
            ix=subset.index(win)+1 if win in subset else 0
            n=len(subset)
            score(f'third{third}',n,ix,pay)
            safe=max(0,math.ceil(price[subset[0]])-1) if n else 0
            for limit in range(1,11):
                score(f'{third}/{limit}',min(n,limit),ix,pay)
                score(f'{third}/{limit}/safe',min(n,limit,safe),ix,pay)
    for t in picks['all']:
        hit=t==win
        for pos in (2,3):
            bx=[bi[l] for l in b if l not in t[:pos]]
            ex=[ei[l] for l in e if l in t]
            k=(bisect_right(steps[0],bp) if bx else 0,bisect_right(steps[1],max(bx)) if bx else 0,
               bisect_right(steps[2],ep) if ex else 0,bisect_right(steps[3],max(ex)) if ex else 0)
            add(cohort[pos,k],hit,pay)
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

assert annual==49134 and len(grid)==28600
prior=read('abc-2026/summary.json')['summary']
calc={}
for name in sorted(set(k for phase,k in sc)):
    a,b=sc['jan_aug',name],sc['sep_dec',name]
    calc[name]=dict(train=pack(a),hold=pack(b),total=pack([x+y for x,y in zip(a,b)]))
for name,p in PARAM.items():
    v=calc[name]['total']
    assert all(prior['market/'+name][k]==v[k] for k in ('stake','hits','paid'))
    u=grid[(2,)+tuple(round(100*x) for x in p)]['total']
    assert u['paid']==v['ordinary'] and u['points']*100==v['stake']
def best(d,field):
    key=max(d,key=lambda k:d[k]['train'][field])
    return [key,d[key]]
limited={k:v for k,v in calc.items() if '/' in k}
result=dict(thresholds=len(grid),best_grid=best(grid,'roi'),peak=max(v['total']['roi'] for v in grid.values()),
    best_sizing=best(limited,'regular_roi'),best_net=best(limited,'profit'),miss=miss,
    sizing_peak=max(v['total']['regular_roi'] for v in limited.values()),
    protocol='Annual market proxy. Threshold grid paid and ROI count only payouts below JPY 10000, with stakes on every chosen ticket. Fixed B sizing: third candidates per pair, overall cap, optionally cap strictly below shortest quoted odds. Sort by untimed odds then ticket. January-August selection, September-December previously explored comparison. Live votes use true saved methods and actual payouts.')
(root/'sizing.json').write_text(json.dumps(calc,indent=2))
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
