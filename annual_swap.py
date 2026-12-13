from annual_interaction import ROOT,races,history,update,freeze,sha,dump
import itertools,json,gzip
from collections import defaultdict
S=ROOT/'skip-v1'
raw=(S/'miss-v1.json.gz').read_bytes()
assert sha(raw)==json.loads((S/'miss-v1.json').read_text())['audit_sha']
saved={(d,v,r):a for d,v,r,t,y,rank,c,a,b in json.loads(gzip.decompress(raw)) if set(a)==set(b) and a[0][0]!=a[1][0]}
stats=defaultdict(list)
audit=[]
db=history()
for q,group in itertools.groupby(races(json.loads((ROOT/'manifest.json').read_text())),lambda z:(int(z[0][0][5:7])-1)//3+1):
    if q>1:
        prior=history()
        prior['meetings']=db['meetings']
        freeze(prior)
        st=dict((k,(s+20*.16)/(n+20)) for k,(s,n) in db['st'].items())
    for k,b,lanes,row in group:
        if k in saved:
            a,z=saved[k]
            def score(i):
                u=b[i][0]
                speed=st.get(u,.16)
                duel=0
                for j in b:
                    if j!=i:
                        w,n=prior['pair'].get((u,b[j][0]),(0,0))
                        duel+=w/(8+n)
                return b[i][3]+.02*(b[i][5]-35)+18*(.16-speed)+.42*duel
            old=int(a[0])
            pool=[i for i in range(1,7) if str(i) not in a and str(i)+a[1:]!=z]
            best=max(pool,key=score)
            alt=str(best)+a[1:]
            gap=score(best)-score(old)
            picks=dict(base=a,always=alt,positive=alt if gap>0 else a,clear=alt if gap>=1 else a)
            t=row['trifecta'];y=int(row['yen'])
            audit.append([*k,a,z,alt,gap,t,y])
            for name,u in picks.items():
                for period in ['all',str(q)]:
                    stats[name+period].append((y if t in (u,z) else 0,u!=a,t==u and u!=a,t==a and u!=a))
        if q<4:update(db,b,lanes,row['method'])
def report(rows):
    w=sorted([v[0] for v in rows if v[0]],reverse=True)
    s=len(rows)*200
    return dict(n=len(rows),changed=sum(v[1] for v in rows),gain=sum(v[2] for v in rows),lost=sum(v[3] for v in rows),hits=len(w),high=sum(x>=10000 for x in w),net=sum(w)-s,roi=[round(100*sum(w[i:])/s,2) for i in (0,1,3)])
res={k:report(v) for k,v in stats.items()}
assert len(audit)==len(saved)==814 and res['baseall']['net']==94220
(S/'swap-v1.json.gz').write_bytes(gzip.compress(json.dumps(audit).encode(),mtime=0))
dump(S/'swap-v1.json',dict(retrospective=True,production_eligible=False,exhibition=False,results=res))
