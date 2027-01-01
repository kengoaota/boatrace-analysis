"""Isolate supplemental race-card-only decisions. Never train on them or overwrite a decision."""
from x20_card_replay import fetch,inputs,read,Engine,FIRST,dawn,racers,datetime,restore,settle,summary,digest
from collections import Counter
from x20_prior_test import slate
from x20_prior_slate import predict
from x20_prior_scenario import scenario
from x20_cross_runner import runner

def audit():
    folder,stamps=fetch()
    old={(d,k):p for d,k,p,*_ in slate()}
    data=inputs()
    c=Counter()
    e=Engine()
    pending=[]
    more=[]
    for d,batch in sorted(data.items()):
        e.day=d
        later=[]
        for day,k,y,train in pending:
            if y['known']<dawn(d):e.fit(day,k,y,train)
            else:later.append((day,k,y,train))
        pending=later
        e.finish()
        schedule=read(folder/'live'/d/'schedule.json').get('races',{})
        for k,(x,y) in sorted(batch.items()):
            train=None
            if d>=FIRST and x.get('missing')=='no_verified_input':
                c['missing']+=1
                s=schedule.get(k,{})
                if s.get('deadline_jst'):
                    cut=datetime.fromisoformat(d+'T'+s['deadline_jst']+':00+09:00')
                    view=restore(x,d,k,cut,s,stamps,folder)
                    if view.get('entry'):
                        c['eligible']+=1
                        assert (d,k) not in old and view['m']==5 and not view['ex'] and not view['book']
                        assert max(view['provenance']['entry'])<=cut.timestamp()-300==view['at']
                        q,_=predict(e,d,k,view)
                        a=q['a']
                        r=runner(scenario(q['f'],a),a,q['dist'])
                        assert len(q['p'])==len(set(q['p']))==8
                        more.append([d,k,q['p'],r])
                        c['st']+=bool(view['cardSource']['st'])
                        c['cutChanged']+=view['cardSource']['revised']
            elif d>=FIRST and not x.get('missing'):
                if racers(y) and y.get('known'):train=e.predict(d,k,x,train=True)
            if racers(y) and y.get('known'):pending.append((d,k,y,train))
        if d>=FIRST:print('RECOVER',d,dict(c),flush=True)
    bags=[]
    for d,k,p,r in more:
        y=data[d][k][1]
        if y.get('w'):
            bags.append(settle(dict(y,day=d,v=k[:2]),p))
            c['refund']+=bool(y.get('refund'))
        else:c['unscored']+=1
    print('RESCUE',dict(c),summary(bags),digest(more))
    assert c['missing']==93 and len(more)==65
if __name__=='__main__':audit()
