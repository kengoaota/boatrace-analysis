from annual_four import *
from tail_core import unpack,select
import base64
def run():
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
    state=None;seen={};manifest=json.loads((ROOT/'manifest.json').read_text())
    for day,group in itertools.groupby(races(manifest),key=lambda z:z[0][0]):
        batch=list(group)
        if day<CUT:
            for (d,v,n),b,lanes,r in batch:
                if r['trifecta'][0]!='4':continue
                x=build(b,v)
                for k,y in labels(r['trifecta'],r['method'].replace('捲','まく')).items():models[k].add(x,y)
            for _,b,lanes,r in batch:
                for l,(reg,j,course,t) in lanes.items():
                    if t is not None and 0<=t<=.99:
                        st[reg][0]+=t;st[reg][1]+=1
                    if j==1 and l!=1:past[reg][r['method'].replace('捲','まく')]+=1
            continue

        if state is None:
            z=json.loads((DEST/'models.json').read_text())
            obj=dict(models=z['models'][:2],limit=z['thresholds'][3],st=st,past=past,
                classes={k:[m.count,{repr(i):val for i,val in m.table.items()}] for k,m in models.items()})
            raw=gzip.compress(json.dumps(obj,separators=(',',':')).encode(),mtime=0)
            state=unpack(json.loads(gzip.decompress(raw)))
        for key,b,_,r in batch:
            reason,t=select(state,b,key[1],key[2])
            if t:seen[key]=t
    expected={tuple(row[:3]):row[7] for row in json.loads(gzip.decompress((ROOT/'skip-v1/miss-v1.json.gz').read_bytes())) if row[0]>=CUT and set(row[7])==set(row[8]) and row[7][0][0]!=row[7][1][0]}
    assert seen==expected and seen,(len(seen),len(expected))
    (ROOT/'skip-v1/tail.b64').write_text(base64.b64encode(raw).decode())
    dump(ROOT/'skip-v1/export.json',dict(n=len(seen),sha=sha(raw)))
run()
