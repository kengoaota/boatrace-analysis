"""Historical alert reconciliation. Existing picks only, no production access."""
import json
from collections import defaultdict
from x20_trio_check import inputs,records
from x20_trio_gate import choose
from x20_alert_audit import count,check,independent,frac
def emit(k,x):print('REP',k,json.dumps(x,separators=(',',':'),allow_nan=False))
def main():
    source=inputs();g=[];days=defaultdict(list);venues=defaultdict(list)
    for entry in records():
        d,k=entry['day'],entry['k']
        obs=source[d,k]['windows'][str(entry['minute'])]
        p=entry['t'] if entry['alert'] else {}
        arm=choose(p,obs['od3'])[0] if p else 'paired'
        e=dict(entry,protect=entry['t']['protect'][0])
        x=check(e,p,arm,obs)
        assert x['flag']==entry['flag']
        g.append(x);days[d].append(x);venues[x['v']].append(x)
    assert len(g)==len(set((r['day'],r['k']) for r in g))==2868
    total=count(g);emit('summary',total)
    assert sum(r['flag']=='alert' for r in g)==331
    assert total['spread']['hitGivenAlert'][:2]==[81,331]
    assert total['rescue']['hitGivenAlert'][:2]==[83,331]
    assert total['spread']['yen']==[99300,204570,1100]
    assert total['rescue']['yen']==[99300,207150,1100]
    for d,z in sorted(days.items()):
        emit('day_'+d,count(z))
        audit=[[r['k'],r['minute'],r['min15'],r['pay'],*[r['methods'][m] for m in ('paired3','spread','rescue')]]
            for r in z if r['flag']=='alert']
        emit('rows_'+d,sorted(audit))
    for v,z in sorted(venues.items()):emit('venue_'+v,count(z))
    # Test the distinct denominators and cash accounting without creating new tickets.
    one=next(r for r in g if r['flag']=='alert')
    pending=dict(one,high=None)
    assert count([pending])['spread']['hitGivenAlert']==[0,0,None]
    assert count([])['highGivenAlert']==[0,0,None]
    assert independent(dict(w='123',pay=700,trio=300,pay2=200,refund='6',day='test',v='t'),
             (['123'],['123'],['12']))==[1,1200,0,1,1,1,300]
    assert independent(dict(w='123',pay=700,trio=300,pay2=200,refund='6',day='test',v='t'),
             (['126'],[],[]))==[0,0,100,0,0,0,100]
    emit('complete',True)
if __name__=='__main__':main()
