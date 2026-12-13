"""Research only. Recover ranks with quarter-frozen probabilities, validate saved pairs first."""
from annual_order_trial import Model,ROOT,ORDERS,data,dump,sha
from collections import Counter,defaultdict
import gzip,json
S=ROOT/'skip-v1'
inputs={}
def read(p):
    raw=p.read_bytes()
    inputs[str(p)]=sha(raw)
    return json.loads(gzip.decompress(raw))
def key(r):return r['day'],int(r['venue']),int(r['race'])
pairs={key(r):r for r in read(ROOT/'four-v1/audit.json.gz') if r['chosen']}
saved={}
for r in read(S/'walkforward.json.gz')+read(S/'audit.json.gz'):
    k=key(r)
    assert k not in saved
    z=r if 'original' in r else pairs[k]
    saved[k]=(z['original'],z['adjusted'],r['keep']['agreement'],r['old'])
assert len(saved)==4378
m=Model()
last=0
stats=defaultdict(list)
miss=defaultdict(Counter)
audit=[]
seen=set()
for k,x,t,y in data(json.loads((ROOT/'manifest.json').read_text())):
    q=(int(k[0][5:7])-1)//3+1
    if q!=last:
        assert q>last
        if q>1:m.freeze()
        last=q
    if k in saved:
        assert k not in seen
        seen.add(k)
        a,b,keep,paid=saved[k]
        p=m.dist(x)
        order=sorted(ORDERS,key=dict(zip(ORDERS,p)).get,reverse=True)
        assert order[:2]==a and (y if t in a else 0)==paid and bool(set(a)&set(b))==keep,k
        if keep:
            choices={str(i):order[:i] for i in (1,2,3,4,6,8)}
            choices['permutations']=[v for v in order if any(set(v)==set(u) for u in a)]
            choices['shared']=[u for u in a if u in b]
            choices['different_sets']=[a[0],next(u for u in order if set(u)!=set(a[0]))]
            choices['both_shared']=a if set(a)==set(b) else []
            rank=order.index(t)+1
            common=max(len(set(t)&set(u)) for u in a)
            bucket=next(i for i in (2,4,10,20,40,60,120) if rank<=i)
            for period in ('all','Q'+str(q)):
                if y>=10000 and not paid:
                    miss[period+'-boats'][common]+=1
                    miss[period+'-rank'][bucket]+=1
                    miss[period+'-winner'][int(any(u[0]==t[0] for u in a))]+=1
                for name,c in choices.items():
                    stats[period+'/'+name].append((100*len(c),y if t in c else 0,y>=10000))
            audit.append([*k,t,y,rank,common,a,b])
    # add updates counts only. freeze publishes them at next quarter.
    if q<4 and y>=10000:m.add(x,t)
assert len(seen)==4378 and len(audit)==3774 and sum(miss['all-boats'].values())==636
def report(rows):
    stake=sum(s for s,_,_ in rows)
    wins=sorted([w for _,w,_ in rows if w],reverse=True)
    return dict(n=sum(s>0 for s,w,h in rows),high=sum(h and s>0 for s,w,h in rows),
        hits=len(wins),caught=sum(w>=10000 for w in wins),stake=stake,paid=sum(wins),
        net=sum(wins)-stake,roi=[round(100*sum(wins[i:])/stake,2) if stake else None for i in (0,1,3)])
results={k:report(v) for k,v in stats.items()}
assert results['all/2']['net']==9360 and results['all/2']['caught']==18
raw=gzip.compress(json.dumps(audit).encode(),mtime=0)
(S/'miss-v1.json.gz').write_bytes(raw)
dump(S/'miss-v1.json',dict(retrospective=True,production_eligible=False,validated=len(seen),
    inputs=inputs,audit_sha=sha(raw),columns='date venue race actual yen rank best_overlap original adjusted',
    roi='all, remove largest payout, remove three largest payouts (stake unchanged)',miss=miss,results=results))
