"""Date-frozen research trial, never used for live selection."""
from annual_interaction import races,ROOT,OUT,DEST,sha,source,dump,CUT,features,restore,ORDERS,top
import collections as C,math,json,csv,io,gzip,itertools,datetime as dt
from pathlib import Path
TARGET=ROOT/'four-v1'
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


from annual_order_trial import Model
from annual_skip import compare,OUT as SKIP
def research_keep(original,adjusted):
    if not all(len(pair)==len(set(pair))==2 for pair in (original,adjusted)):return None
    return bool(set(original)&set(adjusted))

def run():
    normal=Model();model=Model();train=[];results=[];thresholds={}
    models={k:Classifier() for k in ['style','wing','one']}
    st=C.defaultdict(lambda:[0.,0]);past=C.defaultdict(C.Counter)
    def speed(reg):
        s,n=st.get(reg,(0.,0));return (s+20*.16)/(n+20)
    def build(b,v):
        mean=[speed(b[l][0]) for l in range(1,7)]
        m=past.get(b[4][0],C.Counter())
        return [v]+[int(b[l][3]) for l in range(1,7)]+[int(b[l][5]//10) for l in (1,4,5,6)]+[
            round(50*(mean[i]-mean[3])) for i in (0,2,4,5)]+[
            round(b[5][3]-b[6][3]),round(b[4][3]-b[1][3]),
            round(5*(m['まくり']-m['差し']-m['まくり差し'])/(10+sum(m.values())))]

    manifest=json.loads((ROOT/'manifest.json').read_text())
    fold=''
    for day,group in itertools.groupby(races(manifest),key=lambda z:z[0][0]):
        if day>=CUT:break
        batch=list(group)
        quarter='Q3' if day>='2026-07-01' else 'Q2' if day>='2026-04-01' else ''
        if quarter!=fold:
            normal.freeze();model.freeze()
            values=sorted(sum(normal.dist(x)[60:80]) for x in train)
            threshold=values[int(.8*len(values))]
            thresholds[quarter]=dict(n=len(train),threshold=threshold)
            fold=quarter
        for key,b,lanes,r in batch:
            d,v,n=key
            if fold:
                x=features(b,v,n)
                if sum(normal.dist(x)[60:80])>=threshold:
                    m=past[b[4][0]]
                    a=(m['まくり']-m['差し']-m['まくり差し'])/(10+sum(m.values()))
                    if 18*(speed(b[3][0])-speed(b[4][0]))+a>0:
                        probs={k:c.predict(build(b,v)) for k,c in models.items()}
                        h=model.dist(x)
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

                        keep=research_keep(original,picks)
                        assert keep is not None
                        y=int(r['yen']);t=r['trifecta']
                        results.append(dict(day=day,venue=v,race=n,fold=quarter,keep={'agreement':keep,'all':True},
                            old=y if t in original else 0,new=y if t in picks else 0,original=original,adjusted=picks))
        if day<'2026-07-01':
            for (d,v,n),b,lanes,r in batch:
                f=features(b,v,n);train.append(f);normal.add(f,r['trifecta'])
                if int(r['yen'])>=10000:model.add(f,r['trifecta'])
                if r['trifecta'][0]!='4':continue
                x=build(b,v)
                for k,y in labels(r['trifecta'],r['method'].replace('捲','まく')).items():models[k].add(x,y)
            for _,b,lanes,r in batch:
                for l,(reg,j,course,t) in lanes.items():
                    if t is not None and 0<=t<=.99:
                        st[reg][0]+=t;st[reg][1]+=1
                    if j==1 and l!=1:past[reg][r['method'].replace('捲','まく')]+=1
            continue

    report={}
    for label in ['Q2','Q3','combined']+sorted({r['day'][:7] for r in results}):
        rs=[r for r in results if label in ('combined',r['fold'],r['day'][:7])]
        report[label]={m:{name:compare(rs,name,m) for name in ('all','agreement')} for m in ('old','new')}
    dump(SKIP/'walkforward.json',dict(retrospective=True,production_eligible=False,fit=thresholds,tests=report))
    (SKIP/'walkforward.json.gz').write_bytes(gzip.compress(json.dumps(results).encode(),mtime=0))
if __name__=='__main__':run()
