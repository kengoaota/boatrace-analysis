"""Extra coverage kept separate from the standard sample. Run via x20_box_eval."""
from x20_card_replay import fetch,inputs,read,Engine,FIRST,dawn,racers,datetime,restore,digest
from x20_prior_slate import predict
from x20_prior_scenario import scenario
from x20_cross_runner import runner
from x20_replay_cash import summary,settle

def extra(standard,tickets):
    folder,stamps=fetch()
    existing={(e['d'],e['k']) for e in standard}
    data=inputs()
    eng=Engine()
    pending=[]
    decisions=[]
    for d,batch in sorted(data.items()):
        eng.day=d
        later=[]
        for day,k,y,train in pending:
            if y['known']<dawn(d):eng.fit(day,k,y,train)
            else:later.append((day,k,y,train))
        pending=later
        eng.finish()
        schedule=read(folder/'live'/d/'schedule.json').get('races',{})
        for k,(x,y) in sorted(batch.items()):
            train=None
            if d>=FIRST and x.get('missing')=='no_verified_input':
                s=schedule.get(k,{})
                if s.get('deadline_jst'):
                    cut=datetime.fromisoformat(d+'T'+s['deadline_jst']+':00+09:00')
                    v=restore(x,d,k,cut,s,stamps,folder)
                    if v.get('entry'):
                        assert (d,k) not in existing and max(v['provenance']['entry'])<=cut.timestamp()-300==v['at']
                        q,_=predict(eng,d,k,v)
                        a=q['a']
                        plan=scenario(q['f'],a)
                        p=plan['boat']+runner(plan,a,q['dist'])['boat']
                        decisions.append((d,k,p,q['p']))
            elif d>=FIRST and not x.get('missing') and racers(y) and y.get('known'):
                train=eng.predict(d,k,x,train=True)
            if racers(y) and y.get('known'):pending.append((d,k,y,train))
    out=[]
    base=[]
    for d,k,p,b in decisions:
        y=dict(data[d][k][1],day=d,v=k[:2])
        if y.get('w'):
            out.append(settle(y,tickets(p)[0]))
            base.append(settle(y,b))
    assert len(decisions)==65 and summary(base)[:5]==[53,23,43.4,42400,33060]
    print('EXTRA',digest(decisions),*summary(out))
    print('PLUS',*summary(out+[e['c']['box'] for e in standard]))
