"""Frozen Jan-Sep 2026 model. No result or market inputs at inference."""
import ast,math,collections as C,json,itertools,base64,gzip,hashlib
from functools import lru_cache
from pathlib import Path
ORDERS=[''.join(t) for t in itertools.permutations('123456',3)]
POS=[tuple(t.find(str(i))+1 for i in range(1,7)) for t in ORDERS]
def features(b,v,n):
    result=[]
    for i in range(1,7):
        _,_,grade,nat,loc,motor,boat=b[i]
        opp=[b[j][3] for j in b if j!=i]
        gap=nat-max(opp)
        result.append((grade,int(nat),sum(x>nat for x in opp),max(-5,min(4,math.floor(gap))),
                       int(loc) if loc else -1,min(6,int(motor//10)),min(6,int(boat//10)),v,n))
    return result

class Model:
    def __init__(self):
        self.freq=C.Counter()
        self.base=[[0]*4 for i in range(6)]
        self.bins=C.defaultdict(lambda:[0]*4)
    def dist(self,x):
        a=[]
        for i,f in enumerate(x):
            changes=[self.adjust.get((i,k,z),(0,0,0,0)) for k,z in enumerate(f)]
            a.append([sum(col) for col in zip(*changes)])
        b,c,d,e,f,g=a
        raw=[math.exp(v+b[j]+c[k]+d[l]+e[m]+f[n]+g[o]) for v,(j,k,l,m,n,o) in zip(self.prior,POS)]
        total=sum(raw)
        return [v/total for v in raw]

def top(q,allowed=None):
    ids=range(120) if allowed is None else allowed
    return [ORDERS[i] for i in sorted(ids,key=lambda i:-q[i])[:2]]
def restore(z):
    m=Model()
    m.prior=[math.log(z['frequency'].get(t,0)+5) for t in ORDERS]
    m.adjust={ast.literal_eval(k):v for k,v in z['adjustments'].items()}
    return m

class Classifier:
    def __init__(self):
        self.count=C.Counter()
        self.table=C.defaultdict(C.Counter)
    def add(self,x,y):
        self.count[y]+=1
        for i,f in enumerate(x):self.table[i,f][y]+=1
    def predict(self,x):
        n=sum(self.count.values())
        out={}
        for y,c in self.count.items():
            p=c/n
            z=math.log(p)
            for i,f in enumerate(x):
                d=self.table.get((i,f),{})
                adj=(d.get(y,0)+60*p)/(sum(d.values())+60)
                z+=.5*math.log(adj/p)
            out[y]=math.exp(z)
        den=sum(out.values())
        return {k:v/den for k,v in out.items()}

def labels(t,method):
    return dict(style=method if method in ('まくり','差し','まくり差し') else 'other',
                wing=''.join(l for l in '56' if l in t) or 'none',one=str(t.find('1')+1))


def unpack(z):
    models={}
    for k,(count,table) in z['classes'].items():
        m=models[k]=Classifier()
        m.count=count
        m.table={ast.literal_eval(i):v for i,v in table.items()}
    return [restore(m) for m in z['models']],models,z['limit'],z['st'],z['past']

def select(state,b,v,n):
    (normal,model),models,limit,st,past=state
    def speed(reg):
        s,n=st.get(str(reg),(0.,0));return (s+20*.16)/(n+20)
    def build(b,v):
        mean=[speed(b[l][0]) for l in range(1,7)]
        m=C.Counter(past.get(str(b[4][0]),{}))
        return [v]+[int(b[l][3]) for l in range(1,7)]+[int(b[l][5]//10) for l in (1,4,5,6)]+[
            round(50*(mean[i]-mean[3])) for i in (0,2,4,5)]+[
            round(b[5][3]-b[6][3]),round(b[4][3]-b[1][3]),
            round(5*(m['まくり']-m['差し']-m['まくり差し'])/(10+sum(m.values())))]

    f=features(b,v,n)
    if sum(normal.dist(f)[60:80])<limit:return 'four_score',[]
    m=C.Counter(past.get(str(b[4][0]),{}))
    edge=18*(speed(b[3][0])-speed(b[4][0]))+(m['まくり']-m['差し']-m['まくり差し'])/(10+sum(m.values()))
    if edge<=0:return 'attack',[]
    probs={k:c.predict(build(b,v)) for k,c in models.items()}
    h=model.dist(f)
    original=top(h)
    adjusted=h.copy()
    for i in range(60,80):
        t=ORDERS[i];la=labels(t,'')
        for k in ('wing','one'):
            y=la[k];p=models[k].count[y]/sum(models[k].count.values())
            adjusted[i]*=math.sqrt(probs[k][y]/p)
        attack=probs['style']['まくり']-models['style'].count['まくり']/sum(models['style'].count.values())
        adjusted[i]*=math.exp(attack*(1 if la['wing']!='none' else -1))
    picks=top(adjusted)

    if set(original)!=set(picks):return 'disagree',[]
    if original[0][0]==original[1][0]:return 'same_winner',[]
    return 'selected',original

SHA='efe8a429d4b93bdee07eb948e3b4004abf65c5622cdf44bdb202358b4fbb9b25'
@lru_cache(maxsize=1)
def state():
    raw=base64.b64decode(Path(__file__).with_name('tail_v1.b64').read_bytes(),validate=True)
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('model digest')
    return unpack(json.loads(gzip.decompress(raw)))
