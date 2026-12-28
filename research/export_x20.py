from x20_windows_20261228 import *
def replay(rows):
    train=[[] for _ in range(3)];target=[[] for _ in range(3)]
    waiting=[];venue=defaultdict(lambda:[Counter(),Counter(),Counter()])
    out={m:{} for m in MINUTES};training={}
    for day,g in groupby(rows,key=lambda x:x['day']):
        midnight=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        pending=[]
        for h in waiting:
            if not h['settled'] or h['settled']>midnight:pending.append(h);continue
            assert h['day']<day
            for j,(a,y) in enumerate(h['example']):
                train[j].append(a);target[j].append(y);venue[h['v']][j][h['w'][j]]+=1
        waiting=pending
        weights=[]
        for j in range(3):
            M=np.stack(train[j]) if train[j] else np.empty((0,6-j,19))
            weights.append(posterior(M,np.asarray(target[j],dtype=int),True))
        if day=='2026-12-28':
            print('MODELJSON',json.dumps(dict(weights=[x.tolist() for x in weights],venue=venue,n=len(train[0])),separators=(',',':')))
            return
        training[day]=len(train[0]);logs=defaultdict(list)
        for r in g:
            v=r['v'];key=(day,r['k']);ex=None;cache={}
            for m in (7,):
                o=r['windows'][str(m)]
                assert o['decision']==r['cut']-60*m
                prior=[h for h in logs[m,v] if h['settled'] and h['settled']<=o['decision']]
                assert all(h['decision']<o['decision'] for h in prior)
                counts={i:(sum(i in h['hits'] for h in prior),sum(h['hits'].get(i,0) for h in prior)) for i in 'FET'}
                inp={k:o[k] for k in ['entry','ex','od2','od3']}
                token=json.dumps(inp,separators=(',',':'))
                if token not in cache:
                    X,C=make_features(inp,venue[v])
                    cache[token]=X,C,distribution(X,C,weights)
                X,C,fit=cache[token]
                ex=X,C
            X,C=ex;example=[]
            for j in range(3):
                ix=PREFIX[j].index(r['w'][:j])
                example.append((X[j][ix].copy(),C[j][ix].index(r['w'][j])))
            waiting.append(dict(day=day,v=v,settled=r['settled'],w=r['w'],example=example))

replay(get_rows()+[dict(day='2026-12-28')])
