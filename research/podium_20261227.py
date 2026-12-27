"""Independent 1/2/3 selection and matched-spend X20 research. Virtual only."""
from axis_eight_20261227 import *
from podium_models_20261227 import walk, order, lanes, pairs, triples, prices, normal
from itertools import combinations
PREVIOUS='a79987c2035030a437a9dc992692aa94cf4cef9a'
PAIR='pairs fair market2 free2 fit2'
TRI='short2 fair3 favorite free3 fit3 cross3 pairOnly dest3'
def panel():
    rows,g=dataset()
    delta=subprocess.check_output(['git','-C','live-snapshot','diff','--name-status','--no-renames',PREVIOUS,'HEAD','--','live/'+DAY+'/results/'],text=True).splitlines()
    newkeys={Path(r.split('\t')[1]).stem for r in delta if r.startswith('A\t')}
    for e in rows:
        e['new']=e['day']==DAY and e['k'] in newkeys
        if e['new']:assert e['decision']+420>datetime.fromisoformat('2026-12-27T19:29:00+09:00').timestamp()
    fields=['day','v','k','decision','settled','od2','od3','entry','ex','mode','pairs','t','w','pay','pay2']
    Path('facts.json.gz').write_bytes(gzip.compress(json.dumps([{k:r[k] for k in fields} for r in rows]).encode(),mtime=0))
    base=prepare();extra(base)
    clean=[{k:r[k] for k in ('day','v','k','decision','settled','entry','ex','od2','od3','w')} for r in rows]
    fitted,record=walk(clean)
    emit('training',record)
    for e,p in zip(rows,base):
        assert (e['day'],e['k'])==(p['day'],p['k'])
        est=fitted[e['day'],e['k']]
        for k,(one,q,z) in est.items():
            e[k+'2']=order(q)[:5]
            e[k+'One']=order(one)[0]
            e[k+'Full']=order(z)[:5]
            e[k+'Log']=[-math.log(float(one[e['w'][0]])),-math.log(float(q[e['w'][:2]])),-math.log(float(z[e['w']]))]
        e['fair']=p['orders']['fair'][:5]
        two,three=prices(e['od2'],e['od3'])
        e['market2']=order(three or two)[:5] if (three or two) else []
        e['pure2']=order(two)[:5] if two else []
        for name in ['athlete','display','motor','venue']:e[name]=p['pred'].get(name,[])
        if not e['narrow']:continue
        policies(e)
        e['short2']=majority(e,invert(e),limit=2)
        n=len(e['short2'])
        e['fair3']=allocation(p,'fair',n,'balance')
        e['favorite']=sorted(e['od3'],key=e['od3'].get)[:n] if e['od3'] else []
        e['free3']=e['freeFull'][:n]
        e['fit3']=e['fitFull'][:n]
        t=e['t'][0]
        e['pairOnly']=[xy+t for xy in order(est['fit'][1]) if t not in xy][:n]
        e['skip2']=[xy+t for xy in order(est['fit'][1])[2:] if t not in xy][:n]
        # Keep original five first/second combinations and change only the joint ranking.
        zz=est['fit'][2]
        e['dest3']=[x for x in order(zz) if x[:2] in e['pairs']][:n]
        e['destTail']=[x for x in order(zz) if x[:2] in e['pairs'][2:]][:n]
        # Physical pair ranking, conditional third from the odds-aware stage.
        e['cross3']=order({x:est['free'][1][x[:2]]*zz[x]/est['fit'][1][x[:2]] for x in zz})[:n]
        # Separate production-like cap: no count depends on the original G or X20 ticket list.
        n2=1 if e['low'] else 3 if not e['eligible'] else 2 if e['signal']['F']+int(not e['signal']['E'])+e['signal']['T']>=2 else 1
        e['freshCap']=e['fitFull'][:n2]
        e['freshMarket']=sorted(e['od3'],key=e['od3'].get)[:n2] if e['od3'] else []
        e['fitOneTicket']=e['fitFull'][:1];e['fitTwoTickets']=e['fitFull'][:2]
        e['fitThreeTickets']=e['fitFull'][:3]
        e['fallbackFix']=e['fit3'] if e['saved'] else e['short2']
        e['priceFix']=e['free3'] if e['saved'] else e['short2']
        for m in TRI.split()+['skip2','destTail','fallbackFix']:
            if m=='favorite' and not e['od3']:continue
            assert len(e[m])==len(set(e[m]))==n
    prior=[e for e in g if not e['new']]
    old=[e for e in prior if e['saved'] and e['eligible']]
    emit('checks',[len(rows),len(newkeys),score(prior,'p8 short2'),score(old,'pairs short2 fair3'),dict(Counter(x[0] for x in delta))])
    assert len(rows)-sum(e['new'] for e in rows)==4177
    assert summ(prior,'short2')[:6]==[2439,129,5.29,401100,467720,66620]
    assert summ(old,'fair3')[:6]==[203,32,15.76,23300,22360,-940]
    emit('extra_keys',[[e['k'],datetime.fromtimestamp(e['decision']+420,JP).strftime('%H:%M'),e['eligible'],e['mode'],bool(e['od3'])] for e in rows if e['new']])
    return rows,g
def groups(g):
    return {k:[e for e in g if ok(e)] for k,ok in {
        'all':lambda e:True,'old':lambda e:not e['saved'],'direct':lambda e:e['saved'],
        'active':lambda e:e['saved'] and e['eligible'],'pre':lambda e:e['saved'] and e['eligible'] and not e['new'],
        'later':lambda e:e['new'],'inactive':lambda e:e['saved'] and not e['eligible'],
        'archive':lambda e:not e['saved'] and e['eligible'],'early':lambda e:e['fold']=='early',
        'late':lambda e:e['fold']=='late','odds':lambda e:e['od3'],'missing':lambda e:not e['od3'],
        'today':lambda e:e['day']==DAY,'full':lambda e:e['entry'] and e['ex'] and e['od3']}.items()}
def pair_check(z):
    out={}
    for m in PAIR.split():
        a=[e for e in z if e[m]]
        if not a:continue
        out[m]=[len(a),sum(e['w'][0]=='1' for e in a),sum(any(x[0]=='1' for x in e[m]) for e in a),
          sum(x[0]=='1' for e in a for x in e[m]),sum(e['w'][0]==e[m][0][0] for e in a),
          sum(e['w'][:2] in e[m] for e in a),sum(e['w'][:2] in e[m] and e['w'][0]=='1' for e in a),
          sum(e['w'][:2] in e[m] and e['w'][0]!='1' for e in a)]
    return out
def investigate(rows,g):
    exact=[e for e in rows if e['pairs']]
    emit('counts',[len(rows),len(exact),len(g),len(set(e['v'] for e in g)),sum(e['saved'] for e in exact),sum(e['eligible'] and e['saved'] for e in exact)])
    for k,z in groups(exact).items():
        emit('two_'+k,score(z,PAIR+' pure2 athlete display motor venue'))
    for k,z in groups(g).items():
        emit('three_'+k,score(z,TRI+' skip2 destTail freshCap freshMarket fitOneTicket fitTwoTickets fitThreeTickets fallbackFix priceFix'))
        if k in ['all','direct','active','later','archive','old']:
            emit('pair_'+k,score(z,PAIR))
            emit('shape_'+k,pair_check(z))
        if k in ['all','direct','active','later','old','archive']:
            a=[e for e in z if e['od3']]
            emit('same_'+k,score(a,PAIR+' '+TRI+' freshCap freshMarket'))
            emit('available_'+k,[len(z),dict(Counter(e['mode'] for e in z)),*[sum(bool(e[m]) for e in z) for m in ['ex','entry','od2','od3']]])
    emit('standalone',score(rows,'free2 fit2'))
    for k in ['active','direct','old']:
        a=groups(g)[k]
        emit('day_'+k,{d:score([e for e in a if e['day']==d],'pairs fit2 short2 fair3 fit3 free3') for d in sorted(set(e['day'] for e in a))})
    emit('market_available',score([e for e in exact if e['od2'] and e['od3']],'pairs pure2 market2 fit2 free2 fair'))
    emit('complete',True)
if __name__=='__main__':investigate(*panel())
