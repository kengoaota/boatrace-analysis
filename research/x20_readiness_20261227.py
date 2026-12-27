"""Readiness replay; never sends live data, changes published predictions or places bets."""
from podium_order_20261227 import *
from x20_shadow_direction import direction,self_check
import statistics

PRIOR='449b7e6479256645a9147e23141c0dbbf796e29d'
PUBLISHED=datetime.fromisoformat('2026-12-27T20:29:17+09:00').timestamp()
M2='pairs flip race each lane threshold evens marketgrp2 trained2'
M3='short2 mix3 fair3 trained3 reverse3 race3 each3'
def audit(e,ts):
    cut=datetime.fromtimestamp(e['decision']+420,JP)
    place=Path('ind-snapshot' if e['day']==DAY else 'prior-ind')
    part=e['k']+'/'+cut.strftime('%H%M')+'/'
    path=e['day']+'/exacta_x20_predictions/'+part+'exacta.json'
    x20=place/e['day']/'x20_predictions'/part/'X20_60d_venue_frozen.json'
    e['status']='absent';e['ahead']=None
    if not (place/path).is_file():return
    raw=json.loads((place/path).read_bytes())
    picks=[z['combination'].replace('-','') for z in raw.get('ranked',[])]
    flags=[raw.get('retrospective') is False,raw.get('key')==e['k'],
           datetime.fromisoformat(raw['cutoff'])==cut,
           hashlib.sha256(x20.read_bytes()).hexdigest()==raw.get('source_sha256'),
           picks==e['pairs']]
    e['match']=flags
    if not all(flags):e['status']='mismatch';return
    if path not in ts:e['status']='unknownCommit';return
    saved=max(datetime.fromisoformat(raw['calculated_at']).timestamp(),ts[path])
    e['ahead']=(cut.timestamp()-saved)/60
    e['status']='ready' if saved<=e['decision'] else 'late'
def prepare_data():
    assert self_check()
    rows,g,sample=deep_data()
    diff=subprocess.check_output(['git','-C','live-snapshot','diff','--name-status','--no-renames',PRIOR,'HEAD','--','live/'+DAY+'/results/'],text=True)
    added={Path(x.split('\t')[1]).stem for x in diff.splitlines() if x.startswith('A\t')}
    stamps={}
    for line in Path('side.txt').read_text().splitlines():
        if line.startswith('@'):at=int(line[1:])
        elif line:stamps.setdefault(line,at)
    for e in rows:
        e['plus']=e['day']==DAY and e['k'] in added
        e['post']=e['decision']>PUBLISHED
        e['active']=bool(e['saved'] and e['eligible'] and e['narrow'])
        if e['plus']:assert e['decision']+420>datetime.fromisoformat('2026-12-27T20:12:00+09:00').timestamp()
        if not e['pairs']:continue
        choices,meta=direction(e['pairs'],e['mode'],e['od2'],e['od3'])
        e.update(choices);e['meta']=meta
        if e['narrow']:
            e['patch3']=e['mix3'] if e['active'] else e['short2']
            e['control3']=e['fair3'] if e['active'] else e['short2']
        if not e['saved']:continue
        audit(e,stamps)
        if e['narrow']:
            for m in ['race','each']:
                replace=dict(zip(e['pairs'],e[m]))
                e[m+'3']=[replace[xyz[:2]]+xyz[2] for xyz in e['short2']]
                assert len(set(e[m+'3']))==len(e['short2'])
            assert e['flip']==e['reverse2']
    assert len(rows)-sum(e['plus'] for e in rows)==4184
    active=[e for e in sample if e['active']]
    prev=[e for e in active if not e['plus']]
    expected=score(prev,'pairs reverse2 short2 mix3 fair3')
    emit('reproduced',expected)
    assert expected['reverse2'][:6]==[210,113,53.81,105000,117410,12410]
    assert expected['mix3'][:6]==[210,29,13.81,24100,24610,510]
    assert summ([e for e in g if not e['plus']],'patch3')[:6]==[2446,154,6.3,401900,473290,71390]
    emit('population',[len(rows),sum(e['day']==DAY for e in rows),sum(bool(e['pairs']) for e in rows),len(g),len(sample),len(active),len(stamps),dict(Counter(e['day'] for e in active)),dict(Counter(e['meta']['book'] for e in active))])
    emit('newdata',[[e['k'],datetime.fromtimestamp(e['decision']+420,JP).strftime('%H:%M'),e['post'],e['active'],e.get('status'),e['w'],e['pay2'],e['pay'],[m for m in (M2+' '+M3).split() if e.get(m) and e['w'][:len(e[m][0])] in e[m]]] for e in rows if e['plus']])
    return rows,g,sample,active
def timing(z):
    ok=[e for e in z if e['ahead'] is not None]
    return [len(z),dict(Counter(e['status'] for e in z)),
            [sum(e['ahead']>=n for e in ok) for n in [15,10,8,7,5,2]],
            quant([e['ahead'] for e in ok]),[sum(not e.get('match',[True]*5)[i] for e in z) for i in range(5)]]
def deletion(z,m):
    l=sorted([(b[3],b[2],e['day'],e['k']) for e in z if (b:=settle(e,e[m]))],reverse=True)
    risk=sum(x[1] for x in l);total=sum(x[0] for x in l)
    return [l[:3],*[round((total-sum(x[0] for x in l[:n]))*100/risk,2) for n in [1,3,5]]]
def resolution(z,m):
    ts=[settle(e,e[m]) for e in z];days=defaultdict(int);venues=defaultdict(int);daily=defaultdict(int)
    for dt,v,c,r in ts:days[dt]+=r-c;venues[v]+=r-c;daily[dt,v]+=r-c
    def omit(b,i):
        k=max(b,key=b.get);return [sum(v>0 for v in b.values()),len(b),k,b[k],summary([r for r in ts if r[i]!=k])[6]]
    return [omit(days,0),omit(venues,1),deletion(z,m),compare(z,m)]
def main():
    rows,g,sample,active=prepare_data()
    s=sample;z=active
    def selected(tag,s):
        emit('group_'+tag,score(s,M2+' '+M3))
    for k,f in [('all',lambda e:True),('past',lambda e:not e['plus']),('additional',lambda e:e['plus']),('post',lambda e:e['post']),('today',lambda e:e['day']==DAY),('earlier',lambda e:e['day']<DAY),('ready',lambda e:e['status']=='ready'),('both',lambda e:e['status']=='ready' and e['od2'] and e['od3']),('price2',lambda e:e['od2']),('price3',lambda e:e['od3']),('missing',lambda e:not e['od2'] and not e['od3'])]:
        selected(k,[e for e in z if f(e)])
    emit('status',{'active':timing(z),'x20':timing(s),'perDay':{d:timing([e for e in s if e['day']==d]) for d in sorted(set(e['day'] for e in s))}})
    emit('allDirect',score(s,M2))
    emit('whole',score(g,'short2 patch3 control3'))
    emit('whole2',score([e for e in rows if e['pairs']],'pairs flip race each'))
    emit('whole3Risk',{m:resolution(g,m) for m in ['short2','patch3','control3']})
    emit('coverage27',[sum(1 for e in rows if e['day']==DAY),sum(1 for e in rows if e['day']==DAY and e['pairs']),sum(1 for e in g if e['day']==DAY),sum(1 for e in z if e['day']==DAY)])
    for unit in ['v','day']:
        emit('by_'+unit,{v:score([e for e in z if e[unit]==v],'pairs flip race each short2 mix3 fair3') for v in sorted(set(e[unit] for e in rows))})
    opts=M2+' '+M3
    emit('risk',{m:resolution(z,m) for m in opts.split()})
    emit('paired',{m:compare(z,'flip' if m in M2.split() else 'short2',m) for m in opts.split()})
    emit('orient',{m:[sum(set(e[m])==set(e['pairs']) for e in z),sum(set(e[m])==set(e['flip']) for e in z),sum(e['w'][0]=='1' and e['w'][:2] in e[m] for e in z),sum('1' in [x[0] for x in e[m]] for e in z)] for m in M2.split()})
    emit('power',[len(z),sum(e['w'][0]=='1' for e in z)])
    emit('thresholds',{k:score([e for e in z if e['od2'] and (e['meta']['shortest']>=3.5)==k],'pairs flip race each') for k in [True,False]})
    emit('laneProb',{k:score([e for e in z if e['meta'].get('one') is not None and (e['meta']['one']>=.5)==k],'pairs flip race each') for k in [True,False]})
    emit('complete',True)
def preflight(rows,g,sample,active):
    from x20_preflight import checks,from_x20,score_shadow
    assert checks()
    commits={}
    for repo,glob in [('prior-ind','2026-12-2[4-6]/x20_predictions/*'),('ind-snapshot','2026-12-27/x20_predictions/*')]:
        log=subprocess.check_output(['git','-C',repo,'log','--first-parent','--format=@%ct','--name-only','--no-renames','--',glob],text=True)
        for line in log.splitlines():
            if line.startswith('@'):stamp=int(line[1:])
            elif line:commits.setdefault(line,stamp)
    side_history=defaultdict(list)
    for line in Path('side.txt').read_text().splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:side_history[line].append(stamp)
    exceptions=[];info=Counter()
    for e in sample:
        day=e['day'];rev=datetime.fromtimestamp(e['decision']+420,JP).strftime('%H%M')
        rel=day+'/x20_predictions/'+e['k']+'/'+rev+'/X20_60d_venue_frozen.json'
        side=day+'/exacta_x20_predictions/'+e['k']+'/'+rev+'/exacta.json'
        base=Path('ind-snapshot' if day==DAY else 'prior-ind')
        x=json.loads((base/rel).read_bytes());cut=e['decision']+420
        e['rawLead']=(cut-max(commits.get(rel,0),datetime.fromisoformat(x['calculated_at']).timestamp()))/60
        e['guard']=False
        try:
            p=from_x20(x,e['k'],cut,commits.get(rel,0),e['decision'])
        except (ValueError,KeyError,TypeError) as err:info['reject '+str(err)]+=1
        else:
            assert p==e['pairs']
            e['guard']=True;info['verified']+=1
            if e['narrow']:
                counts={k:e['stats'][k][:2] for k in 'FET'}
                q=score_shadow(p,e['mode'],e['t'][0],counts,e['od2'],e['od3'],e['trained3'][0])
                assert all(q['two'][m]==e[m] for m in q['two'])
                assert q['three_original']==e['short2'] and q['three_mix']==e['patch3'],(e['k'],q,e['short2'],e['patch3'])
                info['tripleParity']+=1
        if e['status']!='ready':
            first=min(side_history.get(side,[0]))
            side_at=datetime.fromisoformat(json.loads((base/side).read_bytes())['calculated_at']).timestamp() if (base/side).is_file() else None
            exceptions.append([day,e['k'],e['active'],e['status'],round(e['rawLead'],2),round((cut-side_at)/60,2) if side_at else None,round((cut-first)/60,2) if first else None,round(e['ahead'],2) if e['ahead'] is not None else None,settle(e,e['flip'])[3],e['guard']])
    today=[e for e in rows if e['day']==DAY]
    gaps=[]
    for e in today:
        if e['pairs'] and e['narrow'] and e['saved']:continue
        t=datetime.fromtimestamp(e['decision']+420,JP)
        f=Path('ind-snapshot')/DAY/'x20_predictions'/e['k']/t.strftime('%H%M')/'X20_60d_venue_frozen.json'
        src=json.loads(f.read_bytes()) if f.exists() else {}
        gaps.append([e['k'],t.strftime('%H:%M'),e['mode'],e.get('kind'),e['t'],bool(e['pairs']),bool(e['narrow']),src.get('calculated_at'),commits.get(str(f.relative_to('ind-snapshot')))])
    emit('parity',[dict(info),gaps])
    emit('exceptions',exceptions)
    for label,z in [('main',active),('all',sample),('d27',[e for e in sample if e['day']==DAY])]:
        emit('mins_'+label,{k:[sum(e['guard'] and e['rawLead']>=k for e in z),sum(e['ahead'] is not None and e['ahead']>=k for e in z)] for k in [15,12,10,8,7,5,2]})
    tests={'withFile':[e for e in active if e['status']=='ready'],'noFile':[e for e in active if e['status']!='ready'],'fallback':[e for e in active if e['guard']],'input2':[e for e in active if e['status']=='ready' and e['od2']],'allReady':[e for e in sample if e['status']=='ready'],'d27':[e for e in sample if e['day']==DAY]}
    for k,z in tests.items():
        emit('subset_'+k,score(z,M2+(' '+M3 if k not in ['allReady','d27'] else '')))
    z=tests['withFile']
    emit('readyRisk',{m:resolution(z,m) for m in ['flip','race','each','mix3','fair3']})
    emit('readyOdds',{k:score([e for e in z if e['od2'] and (e['meta']['shortest']>=3.5)==k],'pairs flip race each') for k in [True,False]})
    emit('readyVenue',{v:score([e for e in z if e['v']==v],'pairs flip race short2 mix3') for v in sorted(set(e['v'] for e in rows))})
    emit('readyDay',{d:score([e for e in z if e['day']==d],'pairs flip race short2 mix3') for d in sorted(set(e['day'] for e in z))})
    for e in g:e['release']=e['patch3'] if e.get('status')=='ready' else e['short2']
    emit('combined',score(g,'short2 patch3 release'))
    emit('wholeStats',{v:score([e for e in g if e['v']==v],'short2 patch3 release') for v in sorted(set(e['v'] for e in g))})
    emit('complete',True)

if __name__=='__main__':preflight(*prepare_data())

