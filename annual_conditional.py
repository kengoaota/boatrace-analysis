"""Research only: conditional exacta after predicted winner, locked prior models."""
from annual_order_trial import ROOT,DEST,CUT,ORDERS,Model,features,signals,top,data,sha,dump
from annual_tail import source,norm
import ast,math,collections as C,json,csv,gzip,io,re,datetime as dt,subprocess
from pathlib import Path

OUT=ROOT/'conditional-v1'
WIN='345'
def restore(z):
    m=Model()
    m.prior=[math.log(z['frequency'].get(t,0)+5) for t in ORDERS]
    m.adjust={ast.literal_eval(k):v for k,v in z['adjustments'].items()}
    return m

def make(q,h,x,models):
    # Conditional probabilities of 2nd and 3rd as a pair, normalized within each winner.
    # Use ordinary and longshot-specific frequencies, preserving all three 1-lane states.
    a=[0.]*120;b=[0.]*120
    for i,l in enumerate(WIN):
        ids=range((i+2)*20,(i+3)*20)
        for j,vector,dest in [(0,q,a),(1,h,b)]:
            cond=models[l,j].dist(x)
            weight=sum(vector[k] for k in ids)/sum(cond[k] for k in ids)
            for k in ids:dest[k]=cond[k]*weight
    return a,b

def tickets(q,h,a,b):
    pool=list(range(40,100))
    return {'ordinary':top(q),'annual_high':top(h),'middle_high':top(h,pool),
            'conditional':top(a,pool),'conditional_high':top(b,pool),
            **{'force'+l:top(b,range((int(l)-1)*20,int(l)*20)) for l in WIN}}

def report(rows):
    d=dict(n=len(rows),high=sum(y>=10000 for t,y,p in rows),methods={})
    if not rows:return d
    for m in rows[0][2]:
        paid=[y if t in p[m] else 0 for t,y,p in rows]
        assert all(len(set(p[m]))==2 for t,y,p in rows)
        stake=len(paid)*200
        d['methods'][m]=dict(stake=stake,paid=sum(paid),hits=sum(x>0 for x in paid),
         actual_high_hits=sum(x>=10000 for x in paid),profit=sum(paid)-stake,
         roi=round(100*sum(paid)/stake,2),stress3=round(100*(sum(paid)-sum(sorted(paid,reverse=True)[:3]))/stake,2))
    return d

def entry(day,key,r,limit):
    for folder in ('recovery_entries','morning_entries'):
        proc=subprocess.run(['git','show',f'origin/boatrace-live:live/{day}/{folder}/{key}.json'],capture_output=True)
        if proc.returncode or sha(proc.stdout)!=r['entry_sha256']:continue
        raw=json.loads(proc.stdout)
        if dt.datetime.fromisoformat(raw['fetched_at'])>limit:continue
        b={}
        for row in raw['tables'][0]:
            if len(row)<8 or not re.fullmatch('[1-6]',norm(row[0])):continue
            m=re.match(r'^(\d{4})\s*/\s*([AB][12])\b',norm(row[2]))
            if not m:continue
            l=int(row[0])
            if int(m[1])!=r['boats'][str(l)]['reg']:return None
            b[l]=(int(m[1]),'',m[2],*[float(norm(row[c]).split()[j]) for c,j in ((4,0),(5,0),(6,1),(7,1))])
        if len(b)==6:return features(b,*map(int,key.split('-')))
    return None

def live_ablation(raw_models,models):
    groups=C.defaultdict(list);skip=C.Counter()
    for day in ('2026-12-12','2026-12-13'):
        def read(n):return json.loads(source('origin/research-x20-results',day+'/'+n+'.json'))['races']
        markets=read('independent120_market_cache_v1')
        for r in read('independent120_rank_source_v1'):
            key=r['key'];v=markets.get(key,{})
            if not v.get('market') or not r['boats'] or not r['preview_sha256'] or v['prediction_sha256']!=r['prediction_sha256']:
                skip['missing_market_or_features']+=1;continue
            if r['refunded']:skip['refund']+=1;continue
            stamp=dt.datetime.fromisoformat
            m=v['market'];limit=stamp(v['cutoff'])-dt.timedelta(minutes=9)
            if not stamp(m['published_at'])<=stamp(m['odds_at'])<=limit or stamp(v['forecast_at'])>limit:
                skip['timing']+=1;continue
            try:x=entry(day,key,r,limit)
            except (KeyError,IndexError,TypeError,ValueError):x=None
            if not x:skip['entry_not_verified']+=1;continue
            q,h=[u.dist(x) for u in raw_models]
            a,b=make(q,h,x,models)
            odds=m['quotes']
            def factor(l):
                z=r['boats'][l]
                return .09*(3.5-z['ex_rank'])-.04*z['st_bucket']+.14*(int(l)-z['course'])
            ex=[p*math.exp(sum(w*factor(l) for w,l in zip((1,.65,.4),t))) for p,t in zip(b,ORDERS)]
            pool=[i for i in range(40,100) if odds[i]>=100]
            if len(pool)<2:skip['thin_market']+=1;continue
            mix=[p**.7/o**.3 for p,o in zip(ex,odds)]
            picks=dict(program=top(b,pool),exhibition=top(ex,pool),market=top(mix,pool),
                       annual_high=top(h,pool),unfiltered=top(b,range(40,100)))
            item=(r['actual'],r['payout'],picks)
            for g in (day,'all'):groups[g].append(item)
    return dict(skipped=dict(skip),groups={k:report(v) for k,v in groups.items()})

def run():
    OUT.mkdir(exist_ok=True)
    model=json.loads((DEST/'models.json').read_text())
    saved=json.loads((DEST/'summary.json').read_text())
    raw_models=[restore(m) for m in model['models'][:2]]
    old=(DEST/'audit.csv.gz').read_bytes()
    assert sha(old)==saved['rows_sha256']
    prior={(r['day'],int(r['venue']),int(r['race'])):r for r in csv.DictReader(io.StringIO(gzip.decompress(old).decode('utf-8-sig')))}
    models={(l,j):Model() for l in WIN for j in (0,1)}
    groups=C.defaultdict(list);patterns=C.defaultdict(C.Counter);states=C.defaultdict(C.Counter)
    output=io.StringIO();w=csv.writer(output)
    w.writerow(['date','venue','race','actual','yen','predicted_winner','normal_pair','tail_pair','lane1_predicted'])
    for k,x,t,y in data(json.loads((ROOT/'manifest.json').read_text())):
        if k[0]<CUT:
            if t[0] in WIN:
                models[t[0],0].add(x,t)
                if y>=10000:models[t[0],1].add(x,t)
            continue
        if not groups:
            for m in models.values():m.freeze()
        q,h=[u.dist(x) for u in raw_models]
        a,b=make(q,h,x,models)
        p=tickets(q,h,a,b)
        assert p['annual_high']==prior[k]['high'].split('/') and p['ordinary']==prior[k]['usual'].split('/')
        scores=signals(q)
        gates=[l for l,v,thr in zip(WIN,scores[2:],model['thresholds'][2:]) if v>=thr]
        winner=max(WIN,key=lambda l:scores[int(l)-1])
        pool=range((int(winner)-1)*20,int(winner)*20)
        state=lambda z:z.find('1')+1
        proba={s:sum(a[i] for i in pool if state(ORDERS[i])==s) for s in (0,2,3)}
        pred=max(proba,key=proba.get)
        selected=[i for i in pool if state(ORDERS[i])==pred]
        p['winner']=top(b,pool);p['winner_state']=top(b,selected)
        w.writerow([*k,t,y,winner,'/'.join(p['conditional']),'/' .join(p['conditional_high']),pred])
        for g in ['all']+gates+(['any'] if gates else []):
            groups[g].append((t,y,p));groups[g+'/'+k[0][:7]].append((t,y,p))
        if t[0] in WIN:
            for target in [t[0]]+([t[0]+'_high'] if y>=10000 else []):
                patterns[target][t]+=1
                states[target][state(t)]+=1
            if winner==t[0]:states['pred'+str(pred)][state(t)]+=1
    assert len(groups['all'])==len(prior)==9728
    raw=gzip.compress(output.getvalue().encode(),mtime=0)
    (OUT/'audit.csv.gz').write_bytes(raw)
    dump(OUT/'models.json',{l+str(j):dict(frequency=dict(m.freq),adjustments={str(k):v for k,v in m.adjust.items()}) for (l,j),m in models.items()})
    result=dict(research_only=True,retrospective=True,production_eligible=False,split=CUT,sha=sha(raw),
        training={l+str(j):sum(m.freq.values()) for (l,j),m in models.items()},
        groups={k:report(v) for k,v in groups.items()},positions=states,
        orders={k:v.most_common() for k,v in patterns.items()},live=live_ablation(raw_models,models))
    dump(OUT/'summary.json',result)
if __name__=='__main__':run()
