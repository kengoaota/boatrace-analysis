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

def stats(rs):
    if not rs:return {'n':0}
    pays=[r['win'] for r in rs];total=sum(pays);stake=200*len(rs)
    peak=balance=dd=loss=mx=0
    for p in pays:
        balance+=p-200;peak=max(peak,balance);dd=max(dd,peak-balance)
        loss=0 if p else loss+1;mx=max(mx,loss)
    return dict(n=len(rs),hits=sum(bool(p) for p in pays),high_hits=sum(p>=10000 for p in pays),
                stake=stake,paid=total,profit=total-stake,roi=round(100*total/stake,2),
                stress={str(i):round(100*(total-sum(sorted(pays,reverse=True)[:i]))/stake,2) for i in (1,3)},
                drawdown=dd,max_losses=mx,wins4=sum(r['actual'][0]=='4' for r in rs),
                hits4=sum(bool(r['win']) and r['actual'][0]=='4' for r in rs))

def assessment(rs,models):
    wins=[r for r in rs if r['actual'][0]=='4']
    out={}
    for k,clf in models.items():
        actual=C.Counter(r['truth'][k] for r in wins)
        confusion=C.defaultdict(C.Counter)
        base=clf.count.most_common(1)[0][0]
        for r in wins:confusion[r['pred'][k]][r['truth'][k]]+=1
        out[k]=dict(actual=actual,confusion=confusion,correct=sum(v[p] for p,v in confusion.items()),
                    baseline=base,baseline_correct=actual[base])
    single=[r for r in wins if r['truth']['wing'] in ('5','6')]
    out['single']=dict(n=len(single),actual5=sum(r['truth']['wing']=='5' for r in single),
                       correct=sum(r['single']==r['truth']['wing'] for r in single))
    return out

def live_inputs():
    books={}
    for day in ('2026-12-12','2026-12-13'):
        def read(n):return json.loads(source('origin/research-x20-results',day+'/'+n+'.json'))['races']
        markets=read('independent120_market_cache_v1')
        for r in read('independent120_rank_source_v1'):
            v=markets.get(r['key'],{})
            if not r['boats'] or not r['preview_sha256'] or not v.get('market') or r['refunded']:continue
            if v['prediction_sha256']!=r['prediction_sha256']:continue
            stamp=dt.datetime.fromisoformat
            if stamp(v['forecast_at'])>stamp(v['cutoff'])-dt.timedelta(minutes=9):continue
            books[(day,*map(int,r['key'].split('-')))]=r
    return books

def run():
    TARGET.mkdir(exist_ok=True)
    def read_archive(folder,field):
        raw=(folder/'audit.csv.gz').read_bytes()
        assert sha(raw)==json.loads((folder/'summary.json').read_text())[field]
        return {(r['day'] if 'day' in r else r['date'],int(r['venue']),int(r['race'])):r for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig')))}
    old=read_archive(OUT,'sha')
    base=read_archive(DEST,'rows_sha256')
    model=restore(json.loads((DEST/'models.json').read_text())['models'][1])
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
    records=[];manifest=json.loads((ROOT/'manifest.json').read_text())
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
        for key,b,lanes,r in batch:
            d,v,n=key;prior=old[key]
            assert lanes is None
            x=build(b,v)
            probs={k:c.predict(x) for k,c in models.items()}
            pred={k:max(z,key=z.get) for k,z in probs.items()}
            single='5' if probs['wing']['5']>=probs['wing']['6'] else '6'
            chosen=base[key]['win4']=='True' and float(prior['attack4'])>0
            original=prior['high'].split('/')
            picks=original
            if chosen:
                h=model.dist(features(b,v,n))
                assert top(h)==original
                adjusted=h.copy()
                for i in range(60,80):
                    t=ORDERS[i];la=labels(t,'')
                    for k in ('wing','one'):
                        y=la[k];p=models[k].count[y]/sum(models[k].count.values())
                        adjusted[i]*=math.sqrt(probs[k][y]/p)
                    attack=probs['style']['まくり']-models['style'].count['まくり']/sum(models['style'].count.values())
                    adjusted[i]*=math.exp(attack*(1 if la['wing']!='none' else -1))
                picks=top(adjusted)
            actual=r['trifecta'];pay=int(r['yen'])
            records.append(dict(day=d,venue=v,race=n,actual=actual,truth=labels(actual,r['method'].replace('捲','まく')),
                    pred=pred,single=single,chosen=chosen,win=pay if actual in original else 0,
                    new_win=pay if actual in picks else 0,original=original,adjusted=picks))
    sel=[r for r in records if r['chosen']]
    assert len(records)==9728 and len(sel)==1157 and stats(sel)['paid']==329220
    result=dict(train=sum(models['style'].count.values()),research_only=True,production_eligible=False,retrospective=True,
        all=stats(records),selected=stats(sel),adjusted=stats([dict(r,win=r['new_win']) for r in sel]),
        diagnostics=assessment(records,models),selected_diagnostics=assessment(sel,models))
    result['venues']={v:dict(selected=stats([r for r in sel if r['venue']==v]),
                             without=stats([r for r in sel if r['venue']!=v])) for v in range(1,25)}
    result['style_groups']={y:stats([r for r in sel if r['pred']['style']==y]) for y in models['style'].count}
    result['months']={m:{k:stats([dict(r,win=r[k]) for r in sel if r['day'][:7]==m]) for k in ('win','new_win')} for m in sorted(set(r['day'][:7] for r in sel))}
    timed=C.defaultdict(C.Counter)
    for (day,v,n),r in live_inputs().items():
        b=r['boats'];u=speed(b['3']['reg'])-speed(b['4']['reg'])
        fast=b['4']['st_bucket']<b['3']['st_bucket']
        for k in ('all','ex_fast' if fast else 'ex_other','history_fast' if u>=.01 else 'history_other',
                  ('hist_fast' if u>=.01 else 'hist_other')+('_ex_fast' if fast else '_ex_other')):
            z=timed[k];z['n']+=1;z['win4']+=r['actual'][0]=='4';z['high']+=r['payout']>=10000
    result['timed']=timed
    raw=gzip.compress(json.dumps(records,ensure_ascii=False,sort_keys=True).encode(),mtime=0)
    (TARGET/'audit.json.gz').write_bytes(raw)
    dump(TARGET/'summary.json',dict(result,sha=sha(raw)))
if __name__=='__main__':run()
