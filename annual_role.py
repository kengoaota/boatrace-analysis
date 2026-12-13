"""Quarter-frozen role models. Never route to production."""
from annual_order_trial import ROOT,ORDERS,data,Model,dump,sha,top
from collections import Counter,defaultdict
from itertools import combinations,groupby
import gzip,json,math
S=ROOT/'skip-v1'
raw=(S/'miss-v1.json.gz').read_bytes()
assert sha(raw)==json.loads((S/'miss-v1.json').read_text())['audit_sha']
locked={(d,v,r):(t,y,a,b) for d,v,r,t,y,rank,common,a,b in json.loads(gzip.decompress(raw))}
def feats(x,i):
    grade,nat,rank,gap,loc,motor,boat,v,n=x[int(i)-1]
    return (grade,rank,gap,motor,loc,boat,v,n)
class Roles:
    def __init__(self):
        self.count=Counter()
    def learn(self,x,t):
        for prefix,label in [('W',t[0])]+[(''.join(sorted(set(t)-{i})),i) for i in t]:
            for i in '123456':
                if i in prefix:continue
                for key in [(prefix,i)]+[(prefix,i,j,z) for j,z in enumerate(feats(x,i))]:
                    self.count[key,0]+=1
                    self.count[key,1]+=int(label==i)
    def score(self,x,prefix):
        out={}
        for i in '123456':
            if i in prefix:continue
            k=prefix,i
            p=(self.count[k,1]+1)/(self.count[k,0]+6-len(prefix.replace('W','')))
            z=math.log(p)
            for j,val in enumerate(feats(x,i)):
                k=prefix,i,j,val
                z+=.35*math.log((self.count[k,1]+80*p)/((self.count[k,0]+80)*p))
            out[i]=math.exp(z)
        return {i:z/sum(out.values()) for i,z in out.items()}
def predict(x,a,p,role):
    w=role.score(x,'W')
    winner=max(w,key=w.get)
    prior=Counter()
    for u,z in zip(ORDERS,p):prior[u[0]]+=z
    tri={}
    for pair in combinations('123456',2):
        pair=''.join(pair)
        for i,z in role.score(x,pair).items():
            tri.setdefault(''.join(sorted(pair+i)),[]).append(z)
    factors={k:math.prod(v)**(1/3) for k,v in tri.items()}
    win=[z*math.sqrt(w[u[0]]/prior[u[0]]) for z,u in zip(p,ORDERS)]
    def complete(base):
        # Reweight sets within each winner without changing winner mass.
        val=[z*math.sqrt(factors[''.join(sorted(u))]) for u,z in zip(ORDERS,base)]
        for i in range(0,120,20):
            ratio=sum(base[i:i+20])/sum(val[i:i+20])
            val[i:i+20]=[z*ratio for z in val[i:i+20]]
        return top(val)
    return dict(base=a,winner=top(win),third=complete(p),joint=complete(win),
                supported=a if any(u[0]==winner for u in a) else [],
                split=a if a[0][0]!=a[1][0] else [],same=a if a[0][0]==a[1][0] else [])
m=Model()
role=Roles()
stats=defaultdict(list)
seen=set()
audit=[]
for q,group in groupby(data(json.loads((ROOT/'manifest.json').read_text())),lambda row:(int(row[0][0][5:7])-1)//3+1):
    if q>1:m.freeze()
    pending=[]
    for k,x,t,y in group:
        if k in locked:
            assert k not in seen
            seen.add(k)
            actual,paid,a,b=locked[k]
            p=m.dist(x)
            assert top(p)==a and (actual,paid)==(t,y)
            choices=predict(x,a,p,role)
            audit.append([*k,choices])
            for cohort in ['kept']+(['exact'] if set(a)==set(b) else []):
                for name,c in choices.items():
                    if not c:continue
                    assert len(c)==len(set(c))==2
                    row=(y if t in c else 0,y>=10000,any(u[0]==t[0] for u in c),any(set(t)==set(u) for u in c),c!=a)
                    for period in ['all','Q'+str(q),k[0][:7]]:
                        stats[cohort+'/'+name+'/'+period].append(row)
        if q<4 and y>=10000:pending.append((x,t))
    for x,t in pending:
        m.add(x,t)
        role.learn(x,t)
def report(rows):
    n=len(rows)
    wins=sorted([r[0] for r in rows if r[0]],reverse=True)
    h=[r for r in rows if r[1]]
    return dict(n=n,hits=len(wins),high=len(h),caught=sum(bool(r[0]) for r in h),
        first=sum(r[2] for r in h),boats=sum(r[3] for r in h),changed=sum(r[4] for r in rows),
        stake=n*200,paid=sum(wins),net=sum(wins)-200*n,
        roi=[round(sum(wins[i:])/(2*n),2) for i in (0,1,3)])
res={k:report(v) for k,v in stats.items()}
assert len(seen)==3774 and res['exact/base/all']['net']==102230
payload=gzip.compress(json.dumps(audit).encode(),mtime=0)
(S/'role-v1.json.gz').write_bytes(payload)
dump(S/'role-v1.json',dict(input_sha=sha(raw),audit_sha=sha(payload),retrospective=True,production_eligible=False,
     roi='gross, omit largest payout, omit largest three (stake unchanged)',results=res))
