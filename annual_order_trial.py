"""Frozen program-only study. No live predictions, prices or purchase changes."""
from annual_tail import ar,source,sha,dump
from pathlib import Path
import csv,gzip,io,itertools,json,math,tempfile,collections as C
ROOT=Path('annual-tail/2026-12-13')
DEST=ROOT/'order-v1'
CUT='2026-10-01'
ORDERS=[''.join(t) for t in itertools.permutations('123456',3)]
POS=[tuple(t.find(str(i))+1 for i in range(1,7)) for t in ORDERS]
def key(r):return r['date'],int(r['venue']),int(r['race'])
def data(manifest):
    raw=(ROOT/'all.csv.gz').read_bytes()
    assert sha(raw)==manifest['files']['all.csv.gz']
    byday=C.defaultdict(list)
    for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig'))):
        if r['grade1']:byday[r['date']].append(r)
    with tempfile.TemporaryDirectory() as tmp:
        for d in manifest['days']:
            day=d['day']
            if day not in byday:continue
            meta=d['files']['B']
            path=f'raw/{day}/B{day[2:].replace("-","")}.lzh'
            payload=source(meta['ref'],path)
            assert sha(payload)==meta['sha'],day
            p=Path(tmp)/'b.lzh';p.write_bytes(payload)
            book=ar.program(ar.text(p))
            for r in byday[day]:
                _,venue,race=key(r)
                b=book[venue,race]
                assert len(b)==6 and b[1][2]==r['grade1'] and b[1][3]==float(r['national1'])
                yield key(r),features(b,venue,race),r['trifecta'],int(r['yen'])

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
    def add(self,x,t):
        self.freq[t]+=1
        for i,f in enumerate(x):
            j=t.find(str(i+1))+1
            self.base[i][j]+=1
            for k,value in enumerate(f):self.bins[i,k,value][j]+=1
    def freeze(self):
        self.prior=[math.log(self.freq[t]+5) for t in ORDERS]
        self.adjust={}
        # Relative strength features share information. Shrink small categories.
        for (i,k,value),counts in self.bins.items():
            prior=[(c+1)/(sum(self.base[i])+4) for c in self.base[i]]
            weight=(.18,.23,.30,.29,.18,.30,.12,.45,.18)[k]
            self.adjust[i,k,value]=[weight*math.log((c+65*p)/((sum(counts)+65)*p)) for c,p in zip(counts,prior)]
    def dist(self,x):
        a=[]
        for i,f in enumerate(x):
            changes=[self.adjust.get((i,k,z),(0,0,0,0)) for k,z in enumerate(f)]
            a.append([sum(col) for col in zip(*changes)])
        b,c,d,e,f,g=a
        raw=[math.exp(v+b[j]+c[k]+d[l]+e[m]+f[n]+g[o]) for v,(j,k,l,m,n,o) in zip(self.prior,POS)]
        total=sum(raw)
        return [v/total for v in raw]

def signals(q):
    win=[sum(q[i:i+20]) for i in range(0,120,20)]
    return [sum(p for p,t in zip(q,ORDERS) if '1' not in t),sum(win[2:5]),*win[2:5]]
def top(q,allowed=None):
    ids=range(120) if allowed is None else allowed
    return [ORDERS[i] for i in sorted(ids,key=lambda i:-q[i])[:2]]
NO1=[i for i,t in enumerate(ORDERS) if '1' not in t]
MID=[i for i,t in enumerate(ORDERS) if t[0] in '345']
def choose(x,models,thresholds):
    q,h,o=[m.dist(x) for m in models]
    values=signals(q)
    flags=[v>=limit for v,limit in zip(values,thresholds)]
    both=[i for i in NO1 if i in MID]
    pairs={'usual':top(q),'high':top(h),'outside':top(o,NO1),'middle':top(h,MID),
           'adaptive':top(o,both if flags[1] else NO1) if flags[0] else top(h,MID) if flags[1] else top(h),
           'fixed':top(models[0].prior)}
    return flags,pairs

def summarize(rs):
    actual=[r[1] for r in rs]
    result=dict(n=len(rs),high=sum(r[2]>=10000 for r in rs),outside=sum('1' not in t for t in actual),
                middle=sum(t[0] in '345' for t in actual),first=dict(C.Counter(t[0] for t in actual)))
    methods={}
    if rs:
        for name in rs[0][4]:
            wins=[y if t in picks[name] else 0 for _,t,y,flags,picks in rs]
            paid=sum(wins);stake=200*len(rs)
            bank=peak=loss=streak=longest=0
            for w in wins:
                bank+=w-200;peak=max(peak,bank);loss=max(loss,peak-bank)
                streak=0 if w else streak+1;longest=max(streak,longest)
            methods[name]=dict(hits=sum(bool(w) for w in wins),high_hits=sum(w>=10000 for w in wins),paid=paid,
                stake=stake,profit=paid-stake,roi=round(100*paid/stake,2),max_losses=longest,drawdown=loss,
                stress={str(k):round(100*(paid-sum(sorted(wins,reverse=True)[:k]))/stake,2) for k in (1,3)})
    result['methods']=methods
    return result

def run():
    DEST.mkdir(parents=True,exist_ok=True)
    target=DEST/'summary.json'
    fingerprint=sha(Path(__file__).read_bytes()+(ROOT/'manifest.json').read_bytes()+Path(ar.__file__).read_bytes())
    if target.exists() and json.loads(target.read_text())['fingerprint']==fingerprint:return
    rows=sorted(data(json.loads((ROOT/'manifest.json').read_text())))
    train=[r for r in rows if r[0][0]<CUT]
    test=[r for r in rows if r[0][0]>=CUT]
    assert len(train)==39389 and len(test)==9728 and len(set(r[0] for r in rows))==len(rows)
    models=[Model() for _ in range(3)]
    for key_,x,t,y in train:
        models[0].add(x,t)
        if y>=10000:models[1].add(x,t)
        if '1' not in t:models[2].add(x,t)
    for m in models:m.freeze()
    levels=list(zip(*(signals(models[0].dist(x)) for _,x,_,_ in train)))
    thresholds=[sorted(v)[int(.8*len(v))] for v in levels]
    buckets=C.defaultdict(list)
    out=io.StringIO();w=csv.writer(out)
    names=['outside','middle','win3','win4','win5']
    w.writerow(['day','venue','race','actual','payout']+names+['usual','high','outside_tickets','middle_tickets','adaptive','fixed'])
    for k,x,t,y in test:
        flags,picks=choose(x,models,thresholds)
        assert all(len(set(p))==2 for p in picks.values())
        item=k,t,y,flags,picks
        w.writerow([*k,t,y,*flags,*['/'.join(p) for p in picks.values()]])
        for g in ['all']+[n for n,flag in zip(names,flags) if flag]+(['both'] if all(flags[:2]) else []):
            buckets[g].append(item)
            buckets[g+'/'+k[0][:7]].append(item)
    raw=gzip.compress(out.getvalue().encode('utf-8-sig'),mtime=0)
    (DEST/'audit.csv.gz').write_bytes(raw)
    params=[dict(frequency=dict(m.freq),adjustments={str(k):a for k,a in m.adjust.items()}) for m in models]
    dump(DEST/'models.json',dict(models=params,thresholds=thresholds))
    summary=dict(research_only=True,retrospective=True,eligible=False,split=CUT,fingerprint=fingerprint,
                 rows_sha256=sha(raw),thresholds=dict(zip(names,thresholds)),training=[sum(m.freq.values()) for m in models],
                 groups={k:summarize(v) for k,v in buckets.items()})
    dump(target,summary)
    print(summary['training'],summary['groups']['all'])

if __name__=='__main__':run()
