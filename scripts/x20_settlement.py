"""Score immutable X20 predictions against stored official results; never reconstruct picks."""
import argparse,datetime,hashlib,json,re,subprocess,unicodedata,math,itertools
from pathlib import Path
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
def stamp(s):
    x=datetime.datetime.fromisoformat(s)
    if x.tzinfo is None:raise ValueError('timestamp requires timezone')
    return x
def norm(s):return unicodedata.normalize('NFKC',str(s)).strip()
def get(ref,path):
    p=subprocess.run(['git','show',f'{ref}:{path}'],capture_output=True)
    if p.returncode:return None,None
    return json.loads(p.stdout),hashlib.sha256(p.stdout).hexdigest()
def payout(raw):
    wins={'3連単':set(),'3連複':set()}
    for tab in raw.get('tables',[]):
        if not tab or not tab[0] or norm(tab[0][0])!='勝式':continue
        for r in tab[1:]:
            if len(r)<3 or norm(r[0]) not in wins:continue
            market=norm(r[0]);nums=tuple(map(int,re.findall('[1-6]',norm(r[1]))))
            if len(nums)!=3 or len(set(nums))!=3:continue
            yen=re.sub(r'[^0-9]','',norm(r[2]))
            if not yen or int(yen)<=0:continue
            wins[market].add((nums if market=='3連単' else tuple(sorted(nums)),int(yen)))
    if not all(len(v)==1 for v in wins.values()):raise ValueError('ambiguous or missing payouts')
    a,y=next(iter(wins['3連単']));b,z=next(iter(wins['3連複']))
    if tuple(sorted(a))!=b:raise ValueError('payout mismatch')
    return a,y,z
def exclusion24(p,raw,actual,y,z):
    order=list(itertools.permutations(range(1,7),3))
    q=p.get('probabilities')
    if not isinstance(q,list) or len(q)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q) or not math.isclose(sum(q),1,rel_tol=1e-6):raise ValueError('invalid X20 probability distribution')
    if tuple(map(int,p['trifecta'].split('-')))!=order[max(range(120),key=lambda i:q[i])]:raise ValueError('X20 order mismatch')
    probs={k:sum(v for c,v in zip(order,q) if k not in c) for k in range(1,7)}
    excluded=sorted(probs,key=lambda k:(-probs[k],k))[:2]
    if excluded[0]!=int(p['exclusion']['outside_top3']['lane']):raise ValueError('X20 exclusion mismatch')
    remaining=sorted(set(range(1,7))-set(excluded))
    triples=list(itertools.combinations(remaining,3));tickets=list(itertools.permutations(remaining,3))
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for row in tab[1:]:
                for cell in row:
                    refunded.update(map(int,re.findall(r'[1-6]',norm(cell))))
    if refunded.intersection(actual):raise ValueError('refund conflicts with winning lanes')
    a,b=[k not in actual for k in excluded];hit=a and b
    rt=100*sum(bool(refunded.intersection(c)) for c in tickets)
    rf=100*sum(bool(refunded.intersection(c)) for c in triples)
    return dict(excluded=excluded,probabilities=[probs[k] for k in excluded],remaining=remaining,
      combinations=[''.join(map(str,c)) for c in triples],first_hit=a,second_hit=b,hit=hit,
      stake3t=2400,stake3f=400,paid3t=(y if hit else 0)+rt,paid3f=(z if hit else 0)+rf,refund3t=rt,refund3f=rf)

def exclusion_metrics(rows):
    xs=[r['exclusion24'] for r in rows if r.get('exclusion24')]
    n=len(xs)
    out=dict(n=n,hits=sum(x['hit'] for x in xs),first=sum(x['first_hit'] for x in xs),second=sum(x['second_hit'] for x in xs))
    for market in ('3t','3f'):
        stake=sum(x['stake'+market] for x in xs);paid=sum(x['paid'+market] for x in xs)
        out[market]=dict(stake=stake,paid=paid,refund=sum(x['refund'+market] for x in xs),profit=paid-stake,roi=100*paid/stake if stake else None)
    return out

def score(p,raw):
    if p.get('status')!='saved' or p.get('model')!='X20_60d_venue_frozen' or not p.get('virtual_only'):raise ValueError('invalid forecast')
    at,cut,end=map(stamp,[p['calculated_at'],p['cutoff'],raw['fetched_at']])
    if not at<cut<=end<=datetime.datetime.now(JST):raise ValueError('chronology mismatch')
    if raw.get('status')=='cancelled':return {'status':'cancelled'}
    if raw.get('status')!='confirmed':raise ValueError('result not confirmed')
    actual,y,z=payout(raw)
    pick=tuple(map(int,p['trifecta'].split('-')));trio=tuple(map(int,p['trio'].split('-')))
    ex=p['exclusion'];lane=int(ex['outside_top3']['lane']);pos=[int(i['lane']) for i in ex['positions']]
    if len(pos)!=3 or not all(1<=v<=6 for v in [lane,*pos]):raise ValueError('invalid exclusion')
    hits=[pos[j]!=actual[j] for j in range(3)]
    h3=pick==actual;hf=tuple(sorted(trio))==tuple(sorted(actual))
    return dict(status='settled',actual='-'.join(map(str,actual)),trifecta=p['trifecta'],trio=p['trio'],trifecta_hit=h3,trio_hit=hf,
      trifecta_payout=y,trio_payout=z,trifecta_paid=y if h3 else 0,trio_paid=z if hf else 0,stake_each=100,
      outside_top3=ex['outside_top3'],outside_top3_hit=lane not in actual,positions=ex['positions'],position_hits=hits,all_positions_hit=all(hits),exclusion24=exclusion24(p,raw,actual,y,z))
def metrics(rows):
    n=len(rows)
    return dict(n=n,trifecta_hits=sum(r['trifecta_hit'] for r in rows),trio_hits=sum(r['trio_hit'] for r in rows),
      trifecta_paid=sum(r['trifecta_paid'] for r in rows),trio_paid=sum(r['trio_paid'] for r in rows),
      trifecta_roi=sum(r['trifecta_paid'] for r in rows)/n if n else None,trio_roi=sum(r['trio_paid'] for r in rows)/n if n else None,
      outside_top3_hits=sum(r['outside_top3_hit'] for r in rows),outside_top3_pct=100*sum(r['outside_top3_hit'] for r in rows)/n if n else None,
      position_hits=[sum(r['position_hits'][j] for r in rows) for j in range(3)],
      position_pct=[100*sum(r['position_hits'][j] for r in rows)/n if n else None for j in range(3)],
      all_positions_hits=sum(r['all_positions_hit'] for r in rows))
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n')

# Fixed policies for retrospective comparisons. No outcome or payout is used
# to select a ticket. Never publish these replays as live forecasts.
REPLAY_VERSION='axis-candidate-replay-v1'
REPLAY_COUNTS=(1,2,3,4,8)
REPLAY_ORD=tuple(itertools.permutations(range(1,7),3))
REPLAY_SETS=tuple(frozenset(c) for c in REPLAY_ORD)
REPLAY_PAIRS=tuple(itertools.combinations(range(1,7),2))
REPLAY_PAIR_POOLS={p:tuple(i for i,c in enumerate(REPLAY_SETS) if set(p)<=c) for p in REPLAY_PAIRS}
REPLAY_JOINT_POOLS=tuple(tuple(i for i in REPLAY_PAIR_POOLS[p] if not set(e)&REPLAY_SETS[i])
    for p in REPLAY_PAIRS for e in REPLAY_PAIRS if not set(p)&set(e))

def replay_choices(p):
    q=p['probabilities']
    if len(q)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q) or not math.isclose(sum(q),1,rel_tol=1e-6):
        raise ValueError('invalid replay probabilities')
    if tuple(map(int,p['trifecta'].split('-')))!=REPLAY_ORD[max(range(120),key=lambda i:q[i])]:
        raise ValueError('replay order mismatch')
    absent={k:sum(v for c,v in zip(REPLAY_SETS,q) if k not in c) for k in range(1,7)}
    excluded=sorted(absent,key=lambda k:(-absent[k],k))[:2]
    pairs=sorted((pair for pair in REPLAY_PAIRS if not set(pair)&set(excluded)),
        key=lambda pair:(-sum(q[i] for i in REPLAY_PAIR_POOLS[pair]),pair))
    def rank(pool):return sorted(pool,key=lambda i:(-q[i],i))
    pools={}
    for name,k,t in [('A_fixed',1,0),('B_top2',2,0),('B_top3',3,0),('C_top3_70',3,.7),('C_top3_80',3,.8),('C_top3_90',3,.9)]:
        ex={k for k in excluded if absent[k]>=t}
        pool=rank(i for i,c in enumerate(REPLAY_SETS) if not c&ex and any(set(pair)<=c for pair in pairs[:k]))
        pools[name]=pool
    joint=[rank(pool) for pool in REPLAY_JOINT_POOLS]
    unrestricted=rank(range(120))
    choices={}
    for n in REPLAY_COUNTS:
        for name,pool in pools.items():choices[f'{name}_{n}']=pool[:n]
        choices[f'D_joint_{n}']=max(joint,key=lambda pool:sum(q[i] for i in pool[:n]))[:n]
        choices[f'E_unrestricted_{n}']=unrestricted[:n]
    if any(len(v)!=int(k.rsplit('_',1)[1]) or len(set(v))!=len(v) for k,v in choices.items()):
        raise ValueError('replay unequal ticket counts')
    return choices

def replay_row(p,raw,ph,rh,key):
    if p.get('key')!=key or raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):
        raise ValueError('replay race identity mismatch')
    settled=score(p,raw)
    if settled['status']!='settled':return None
    actual=tuple(map(int,settled['actual'].split('-')))
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for line in tab[1:]:
                for cell in line:refunded.update(map(int,re.findall('[1-6]',norm(cell))))
    if refunded.intersection(actual):raise ValueError('replay refund conflict')
    results={}
    for name,indices in replay_choices(p).items():
        tickets=[REPLAY_ORD[i] for i in indices]
        hit=actual in tickets
        refund=100*sum(bool(refunded.intersection(c)) for c in tickets)
        win=settled['trifecta_payout'] if hit else 0
        results[name]=dict(hit=int(hit),stake=100*len(tickets),paid=win+refund,refund=refund,win=win,
            tickets=[''.join(map(str,c)) for c in tickets])
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,results=results,refund_race=bool(refunded))

def replay_metrics(rows):
    out={}
    for name in sorted({k for r in rows for k in r['results']}):
        xs=[r['results'][name] for r in rows if name in r['results']]
        n=len(xs);stake=sum(x['stake'] for x in xs);paid=sum(x['paid'] for x in xs)
        largest=max((x['win'] for x in xs),default=0)
        out[name]=dict(n=n,hits=sum(x['hit'] for x in xs),stake=stake,paid=paid,
            refund=sum(x['refund'] for x in xs),profit=paid-stake,
            hit_pct=100*sum(x['hit'] for x in xs)/n if n else None,
            roi=100*paid/stake if stake else None,
            roi_without_largest_payout=100*(paid-largest)/stake if stake else None)
    return out

def replay_selftest():
    p={'probabilities':[1.0]+[0.0]*119,'trifecta':'1-2-3'}
    choices=replay_choices(p)
    assert len(choices)==40
    assert all(v[0]==0 for v in choices.values())
    assert all(len(v)==int(k.rsplit('_',1)[1]) and len(set(v))==len(v) for k,v in choices.items())
    assert len(REPLAY_JOINT_POOLS)==90 and all(len(v)==12 for v in REPLAY_JOINT_POOLS)
    assert all(not set(REPLAY_ORD[i])&{4,5} for i in choices['A_fixed_8'])
    # Outcome data cannot enter the selection function; changing a payout is
    # irrelevant to selection. The metrics retain gross stake and refunds.
    a={'results':{'A_fixed_2':{'hit':1,'stake':200,'paid':900,'refund':100,'win':800}}}
    m=replay_metrics([a])['A_fixed_2']
    assert m['profit']==700 and m['roi']==450 and m['roi_without_largest_payout']==50



# Use cached per-race settlements for nested tickets. No fresh probability
# reads, outcome-dependent ticket selection, or additional workflow runs.
MIX_POLICY='axis-mixed-variable-v1'
MIX_CAP=3000
MIX_NAMES=('fixed1','fixed2','free2','mixed2','variable_first_disagree','variable_second_disagree')
def mixed_row(row):
    src=row['results']
    a,b,e,f=(src[k] for k in ('A_fixed_1','A_fixed_2','E_unrestricted_1','E_unrestricted_2'))
    if len(a['tickets'])!=1 or len(e['tickets'])!=1 or len(b['tickets'])!=2 or len(f['tickets'])!=2:
        raise ValueError('mixed replay ticket count mismatch')
    if a['tickets'][0]!=b['tickets'][0] or e['tickets'][0]!=f['tickets'][0]:
        raise ValueError('mixed replay nesting mismatch')
    if a['tickets']==e['tickets']:
        m=dict(f)
    else:
        if a['hit']+e['hit']>1:raise ValueError('mutually exclusive tickets both hit')
        m={k:a[k]+e[k] for k in ('hit','stake','paid','refund','win')}
        m['tickets']=a['tickets']+e['tickets']
    if m['stake']!=200 or len(set(m['tickets']))!=2:raise ValueError('mixed replay stake mismatch')
    return dict(day=row['day'],key=row['key'],refund_race=row['refund_race'],results={
        'fixed1':a,'fixed2':b,'free2':f,'mixed2':m,
        'variable_first_disagree':m if a['tickets']!=e['tickets'] else a,
        'variable_second_disagree':m if set(b['tickets'])!=set(f['tickets']) else a})

def mix_metrics(rows):
    result=replay_metrics(rows)
    for name,m in result.items():
        xs=[r['results'][name] for r in rows if name in r['results']]
        wins=sorted((x['win'] for x in xs),reverse=True)
        m['average_tickets']=m['stake']/(100*m['n'])
        m['roi_without_top3_payouts']=100*(m['paid']-sum(wins[:3]))/m['stake']
        m['capped_profit']=sum(min(x['win'],MIX_CAP)+x['refund']-x['stake'] for x in xs)
    return result

def mixed_report(rows):
    rr=[mixed_row(r) for r in rows]
    days=sorted({r['day'] for r in rr})
    daily={d:mix_metrics([r for r in rr if r['day']==d]) for d in days}
    # Expanding-window day holdout. Predeclared fixed candidates, training
    # on strictly earlier days only, objective capped net profit per race.
    # Begin after three complete calendar days of observations.
    selections=[];test=[]
    for d in days[3:]:
        train=[r for r in rr if r['day']<d]
        train_metrics=mix_metrics(train)
        name=max(MIX_NAMES,key=lambda k:(train_metrics[k]['capped_profit']/len(train),-MIX_NAMES.index(k)))
        todays=[r for r in rr if r['day']==d]
        selections.append(dict(date=d,training_dates=[x for x in days if x<d],training_n=len(train),
            chosen=name,training_capped_profit=train_metrics[name]['capped_profit'],test_n=len(todays)))
        for row in todays:
            test.append(dict(row,results={**row['results'],'walk_forward':row['results'][name]}))
    return dict(policy=MIX_POLICY,retrospective=True,research_only=True,virtual_only=True,
        production_eligible=False,odds_used=False,total_n=len(rr),dates=days,
        cap_yen=MIX_CAP,metrics=mix_metrics(rr),daily=daily,
        normal_only_metrics=mix_metrics([r for r in rr if not r['refund_race']]),
        walk_forward=dict(n=len(test),selections=selections,metrics=mix_metrics(test),
            daily={d:mix_metrics([r for r in test if r['day']==d]) for d in days[3:]}))

def mixed_selftest():
    def ticket(t,h=0,win=0,refund=0):
        return dict(tickets=t,stake=100*len(t),hit=h,win=win,refund=refund,paid=win+refund)
    row=dict(day='2026-12-09',key='01-01',refund_race=True,results={
        'A_fixed_1':ticket(['123'],refund=100),'A_fixed_2':ticket(['123','124'],refund=200),
        'E_unrestricted_1':ticket(['456'],1,900),'E_unrestricted_2':ticket(['456','465'],1,900)})
    m=mixed_row(row)['results']
    assert m['mixed2']['tickets']==['123','456'] and m['mixed2']['paid']==1000 and m['mixed2']['stake']==200
    row['results']['E_unrestricted_1']=row['results']['A_fixed_1']
    row['results']['E_unrestricted_2']=row['results']['A_fixed_2']
    m=mixed_row(row)['results']
    assert m['mixed2']['stake']==200 and m['variable_first_disagree']['stake']==100
    assert m['variable_second_disagree']['stake']==100

def replay_long_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/axis_candidate_replay_v1.json')):
        report=json.loads(path.read_text())
        if report.get('policy')!=REPLAY_VERSION or report.get('date')!=path.parent.name:continue
        reports.append(report)
    if not reports:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):
        raise ValueError('duplicate replay race identity')
    names=sorted({k for r in rows for k in r['results'] if k.endswith('_2')})
    baseline='A_fixed_2'
    paired={}
    for name in names:
        rr=[r for r in rows if name in r['results'] and baseline in r['results']]
        n=len(rr)
        a=[r['results'][baseline] for r in rr]
        b=[r['results'][name] for r in rr]
        if any(x['stake']!=y['stake'] for x,y in zip(a,b)):
            raise ValueError('unequal paired stake')
        stake=sum(x['stake'] for x in b);paid=sum(x['paid'] for x in b)
        base_paid=sum(x['paid'] for x in a)
        wins=sorted((x['win'] for x in b),reverse=True)
        daily={d['date']:d['metrics'][name] for d in reports if name in d['metrics']}
        paired[name]=dict(n=n,hit_gain=sum(y['hit'] and not x['hit'] for x,y in zip(a,b)),
            hit_loss=sum(x['hit'] and not y['hit'] for x,y in zip(a,b)),
            different_tickets=sum(set(x['tickets'])!=set(y['tickets']) for x,y in zip(a,b)),
            profit_delta=paid-base_paid,roi_delta=100*(paid-base_paid)/stake if stake else None,
            roi_without_top3_payouts=100*(paid-sum(wins[:3]))/stake if stake else None,
            profitable_days=sum(m['profit']>0 for m in daily.values()),
            days=len(daily),daily=daily)
    summary=dict(policy=REPLAY_VERSION,retrospective=True,research_only=True,virtual_only=True,
        production_eligible=False,dates=[d['date'] for d in reports],
        coverage=[dict(date=d['date'],scheduled=d['scheduled'],saved=d['saved'],settled=d['settled'],
            pending=len(d['pending'])) for d in reports],
        total_n=len(rows),metrics=replay_metrics(rows),
        normal_only_metrics=replay_metrics([r for r in rows if not r['refund_race']]),
        earlier_period_metrics=replay_metrics([r for r in rows if r['day']<'2026-12-12']),
        recent_period_metrics=replay_metrics([r for r in rows if r['day']>='2026-12-12']),
        two_ticket_paired=paired)
    mixed=mixed_report(rows)
    mixed_target=out/'axis_mixed_variable_v1.json'
    mixed_previous=json.loads(mixed_target.read_text()) if mixed_target.exists() else {}
    if mixed!=mixed_previous:write(mixed_target,mixed)
    target=out/'axis_candidate_replay_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if summary!=previous:write(target,summary)
    print(json.dumps({'axis_candidate_replay_days':summary['dates'],'axis_candidate_replay_n':len(rows)},ensure_ascii=False))


# Axis selection audit: compare the same frozen distribution, with and
# without excluding lanes before ranking pairs. No result data enters selection.
AXIS15_POLICY='axis15-before-exclusion-v1'
def axis15_choices(p):
    q=p['probabilities']
    if len(q)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q) or not math.isclose(sum(q),1,rel_tol=1e-6):
        raise ValueError('invalid axis15 probabilities')
    if tuple(map(int,p['trifecta'].split('-')))!=REPLAY_ORD[max(range(120),key=lambda i:q[i])]:
        raise ValueError('axis15 order mismatch')
    absent={k:sum(v for c,v in zip(REPLAY_SETS,q) if k not in c) for k in range(1,7)}
    excluded=sorted(absent,key=lambda k:(-absent[k],k))[:2]
    masses={pair:sum(q[i] for i in pool) for pair,pool in REPLAY_PAIR_POOLS.items()}
    all_pairs=sorted(REPLAY_PAIRS,key=lambda pair:(-masses[pair],pair))
    old_pairs=[p for p in all_pairs if not set(p)&set(excluded)]
    # Alternative objective: the mass of the best two ordered tickets for a pair.
    top2_mass={p:sum(sorted((q[i] for i in REPLAY_PAIR_POOLS[p]),reverse=True)[:2]) for p in all_pairs}
    ticket_pairs=sorted(all_pairs,key=lambda p:(-top2_mass[p],p))
    candidates={'old6':old_pairs,'all15':all_pairs,'ticket_mass15':ticket_pairs}
    output={}
    for name,pairs in candidates.items():
        pair=pairs[0]
        pool=REPLAY_PAIR_POOLS[pair]
        if name=='old6':pool=tuple(i for i in pool if not set(excluded)&REPLAY_SETS[i])
        ranked=sorted(pool,key=lambda i:(-q[i],i))
        output[name]=dict(pairs=[list(p) for p in pairs[:3]],
            probabilities=[masses[p] for p in pairs[:3]],tickets=[REPLAY_ORD[i] for i in ranked[:8]])
    # Isolate the effect of removing the hard exclusion on third-boat choice,
    # while keeping the original first pair.
    p=old_pairs[0]
    ranked=sorted(REPLAY_PAIR_POOLS[p],key=lambda i:(-q[i],i))
    output['old6_soft_third']=dict(pairs=[list(p) for p in old_pairs[:3]],
        probabilities=[masses[p] for p in old_pairs[:3]],tickets=[REPLAY_ORD[i] for i in ranked[:8]])
    return output

def axis15_row(p,raw,ph,rh,key):
    if p.get('key')!=key or raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):
        raise ValueError('axis15 race identity mismatch')
    result=score(p,raw)
    if result['status']!='settled':return None
    actual=tuple(map(int,result['actual'].split('-')))
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for line in tab[1:]:
                for cell in line:refunded.update(map(int,re.findall('[1-6]',norm(cell))))
    if refunded.intersection(actual):raise ValueError('axis15 refund conflict')
    axes={};tickets={}
    for name,c in axis15_choices(p).items():
        hits=[set(pair)<=set(actual) for pair in c['pairs']]
        axes[name]=dict(pairs=c['pairs'],probabilities=c['probabilities'],hits=hits)
        for n in REPLAY_COUNTS:
            chosen=c['tickets'][:n]
            if len(chosen)!=n or len(set(chosen))!=n:raise ValueError('axis15 unequal count')
            h=actual in chosen
            refund=100*sum(bool(refunded.intersection(x)) for x in chosen)
            win=result['trifecta_payout'] if h else 0
            tickets[f'{name}_{n}']=dict(tickets=[''.join(map(str,x)) for x in chosen],hit=int(h),
                stake=n*100,paid=win+refund,refund=refund,win=win)
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,refund_race=bool(refunded),axes=axes,results=tickets)

def axis15_metrics(rows):
    out={}
    for name in sorted({k for r in rows for k in r['axes']}):
        xs=[r['axes'][name] for r in rows if name in r['axes']]
        n=len(xs)
        h=[sum(x['hits'][i] for x in xs) for i in range(3)]
        union=[sum(any(x['hits'][:i]) for x in xs) for i in (1,2,3)]
        out[name]=dict(n=n,hits=h,hit_pct=[100*v/n for v in h],
            cumulative_hits=union,cumulative_pct=[100*v/n for v in union],
            mean_probability=[sum(x['probabilities'][i] for x in xs)/n for i in range(3)],
            first_pair_brier=sum((x['probabilities'][0]-int(x['hits'][0]))**2 for x in xs)/n)
    return out

def axis15_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/axis15_before_exclusion_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==AXIS15_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if not reports:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate axis15 race')
    paired={}
    for name in ('all15','ticket_mass15','old6_soft_third'):
        xs=[r for r in rows if name in r['axes'] and 'old6' in r['axes']]
        a=[r['axes']['old6'] for r in xs];b=[r['axes'][name] for r in xs]
        paired[name]=dict(n=len(xs),changed=sum(x['pairs'][0]!=y['pairs'][0] for x,y in zip(a,b)),
            rescue=sum(not x['hits'][0] and y['hits'][0] for x,y in zip(a,b)),
            loss=sum(x['hits'][0] and not y['hits'][0] for x,y in zip(a,b)))
    result=dict(policy=AXIS15_POLICY,research_only=True,retrospective=True,virtual_only=True,
        production_eligible=False,n=len(rows),dates=[d['date'] for d in reports],
        axes=axis15_metrics(rows),tickets=mix_metrics(rows),paired=paired,
        normal_axes=axis15_metrics([r for r in rows if not r['refund_race']]),
        daily={d['date']:dict(n=len(d['races']),axes=axis15_metrics(d['races']),tickets=replay_metrics(d['races'])) for d in reports},
        coverage=[dict(date=d['date'],saved=d['saved'],settled=len(d['races']),pending=len(d['pending'])) for d in reports])
    target=out/'axis15_before_exclusion_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def axis15_selftest():
    p={'probabilities':[1.0]+[0.0]*119,'trifecta':'1-2-3'}
    c=axis15_choices(p)
    assert set(c)=={'old6','all15','ticket_mass15','old6_soft_third'}
    assert all(x['pairs'][0]==[1,2] and x['tickets'][0]==(1,2,3) for x in c.values())
    assert all(len(x['tickets'])==8 and len(set(x['tickets']))==8 for x in c.values())
    # Synthetic distribution where the best joint pair contains a hard-excluded
    # lane: verify that all15 can retain a pair which old6 cannot.
    q=[0.0]*120
    for ticket,weight in [((1,2,3),.26),((1,2,4),.24),((1,5,6),.25),((2,5,6),.25)]:
        q[REPLAY_ORD.index(ticket)]=weight
    p={'probabilities':q,'trifecta':'1-2-3'}
    c=axis15_choices(p)
    assert c['all15']['probabilities'][0]>=c['old6']['probabilities'][0]
    assert all(len(set(x['tickets']))==8 for x in c.values())


# Strict earlier-day residual calibration of axis-pair probabilities.
# Reuse cached settled pairs; do not re-read full probability distributions.
# This tests pair ranking only, not ticket selection or payouts.
AXIS_CAL_POLICY='axis-pair-prior-day-calibration-v1'
def axis_cal_candidates(row):
    result={}
    for name in ('old6','all15','ticket_mass15'):
        x=row['axes'][name]
        for pair,p,h in zip(x['pairs'],x['probabilities'],x['hits']):
            k=tuple(pair)
            if k in result:
                if abs(result[k][0]-p)>1e-9 or result[k][1]!=h:
                    raise ValueError('inconsistent cached axis candidate')
            result[k]=(p,h)
    return result

def axis_cal_fit(rows):
    # Learn residuals rather than raw rates, with strong fixed shrinkage.
    # A pair is counted once per race, irrespective of how many policies show it.
    stats={}
    for row in rows:
        if row['refund_race']:continue
        venue=row['key'].split('-')[0]
        for pair,(p,h) in axis_cal_candidates(row).items():
            for key in (('pair',pair),('venue',venue,pair),('inside',1 in pair)):
                n,total=stats.get(key,(0,0.0))
                stats[key]=(n+1,total+int(h)-p)
    return stats

def axis_cal_rank(row,stats):
    candidates=axis_cal_candidates(row)
    venue=row['key'].split('-')[0]
    def residual(key,prior):
        n,s=stats.get(key,(0,0.0))
        return s/(n+prior)
    def corrected(pair,mode):
        p=candidates[pair][0]
        a=residual(('pair',pair),80)
        b=residual(('venue',venue,pair),100)
        c=residual(('inside',1 in pair),120)
        adj={'national_pair':a,'venue_pair':.6*a+.4*b,
             'lane_bias':.7*a+.3*c,'combined':.5*a+.3*b+.2*c}[mode]
        return p+max(-.06,min(.06,adj))
    out={}
    for mode in ('national_pair','venue_pair','lane_bias','combined'):
        ranked=sorted(candidates,key=lambda pair:(-corrected(pair,mode),pair))[:3]
        out[mode]=dict(pairs=[list(p) for p in ranked],
            probabilities=[candidates[p][0] for p in ranked],
            hits=[candidates[p][1] for p in ranked])
    out['baseline']=row['axes']['old6']
    return out

def axis_cal_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/axis15_before_exclusion_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==AXIS15_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if len(reports)<4:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate calibration race')
    days=[d['date'] for d in reports]
    test=[];daily={};training={}
    for day in days[3:]:
        earlier=[r for r in rows if r['day']<day and not r['refund_race']]
        stats=axis_cal_fit(earlier)
        current=[dict(r,axes=axis_cal_rank(r,stats)) for r in rows if r['day']==day and not r['refund_race']]
        training[day]=dict(n=len(earlier),dates=[d for d in days if d<day],test_n=len(current))
        daily[day]=axis15_metrics(current)
        test.extend(current)
    paired={}
    for name in ('national_pair','venue_pair','lane_bias','combined'):
        a=[r['axes']['baseline'] for r in test];b=[r['axes'][name] for r in test]
        paired[name]=dict(n=len(test),changed=sum(x['pairs'][0]!=y['pairs'][0] for x,y in zip(a,b)),
            rescue=sum(not x['hits'][0] and y['hits'][0] for x,y in zip(a,b)),
            loss=sum(x['hits'][0] and not y['hits'][0] for x,y in zip(a,b)))
    result=dict(policy=AXIS_CAL_POLICY,research_only=True,retrospective=True,virtual_only=True,
        production_eligible=False,scope='union of cached top3 candidates; excludes refund races',
        training=training,n=len(test),metrics=axis15_metrics(test),paired=paired,daily=daily,
        ticket_roi=None,limitations=['no separate racer or exhibition features in cached rows',
            'pair-ranking audit only; no live or ticket profitability claim'])
    target=out/'axis_pair_prior_day_calibration_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def axis_cal_selftest():
    x=dict(pairs=[[1,2],[1,3],[2,3]],probabilities=[.6,.5,.4],hits=[True,False,False])
    r=dict(key='01-01',refund_race=False,axes={k:x for k in ('old6','all15','ticket_mass15')})
    stats=axis_cal_fit([r])
    assert stats[('pair',(1,2))][0]==1
    assert len(axis_cal_rank(r,stats)['combined']['pairs'])==3
    assert not axis_cal_fit([dict(r,refund_race=True)])


# Extra-feature axis research, independent of the live forecast. All feature
# pages must match the timestamps recorded in the original X20 snapshot.
FEATURE_POLICY='axis-racer-exhibition-residual-v1'
FEATURE_MODES=('baseline','unrestricted','entry','exhibition','racer','combined')
def feature_source(page,day,key,kind,at):
    from urllib.parse import urlsplit,parse_qs
    if not page or page.get('status')!='saved' or stamp(page['fetched_at'])!=at:return False
    u=urlsplit(page['source']);q=parse_qs(u.query)
    return (u.hostname=='www.boatrace.jp' and u.path.endswith('/'+kind)
        and q.get('hd')==[day.replace('-','')] and q.get('jcd')==[key[:2]]
        and q.get('rno')==[str(int(key[3:]))])

def feature_pages(ref,day,key,p):
    cut=stamp(p['cutoff']);at=stamp(p['calculated_at'])
    et=stamp(p['entry_fetched_at']);xt=stamp(p['exhibition_fetched_at'])
    if not max(et,xt)<=at<cut:raise ValueError('feature chronology mismatch')
    root=f'live/{day}';rev=cut.strftime('%H%M')
    entry=None;preview=None;eh=None;xh=None
    for folder in ('morning_entries','recovery_entries'):
        obj,h=get(ref,f'{root}/{folder}/{key}.json')
        if feature_source(obj,day,key,'racelist',et):entry,eh=obj,h;break
    paths=[f'{root}/exhibition_live/{key}/{rev}.json']+[f'{root}/timed/{key}/{rev}-{s:02}.json' for s in (20,15,10,8)]
    for path in paths:
        if entry and preview:break
        obj,h=get(ref,path)
        if not obj:continue
        if obj.get('deadline') and stamp(obj['deadline'])!=cut:continue
        pages=obj.get('pages',{})
        if not entry and feature_source(pages.get('racelist'),day,key,'racelist',et):entry,eh=pages['racelist'],h
        if not preview and feature_source(pages.get('beforeinfo'),day,key,'beforeinfo',xt):preview,xh=pages['beforeinfo'],h
    if not entry or not preview:raise ValueError('exact entry/exhibition snapshot unavailable')
    return entry,preview,eh,xh

def feature_boats(entry,preview,raw):
    boats={}
    for row in entry.get('tables',[[]])[0]:
        if len(row)<8 or not re.fullmatch('[1-6]',norm(row[0])):continue
        m=re.match(r'^(\d{4})\s*/\s*([AB][12])\b',norm(row[2]))
        if not m:continue
        lane=int(norm(row[0]))
        vals=[float(norm(row[k]).split()[2]) for k in (4,5,6,7)]
        if lane in boats or any(not math.isfinite(v) or not 0<=v<=100 for v in vals):
            raise ValueError('invalid entry rates')
        boats[lane]=dict(reg=int(m[1]),grade=m[2],rates=vals)
    finish={}
    for tab in raw.get('tables',[]):
        if not tab or list(map(norm,tab[0][:3]))!=['着','枠','ボートレーサー']:continue
        for line in tab[1:]:
            if len(line)<3:continue
            f,l=map(norm,line[:2]);m=re.match(r'^(\d{4})\b',norm(line[2]))
            if f not in tuple('123456') or l not in tuple('123456') or not m:continue
            lane=int(l)
            if lane in finish:raise ValueError('duplicate result lane')
            finish[lane]=(int(m[1]),int(f))
    if set(boats)!=set(range(1,7)) or set(finish)!=set(boats) or len({v['reg'] for v in boats.values()})!=6 or {v[1] for v in finish.values()}!=set(range(1,7)):
        raise ValueError('six normal finishers and entry identities required')
    if any(boats[l]['reg']!=finish[l][0] for l in boats):raise ValueError('entry/result racer identity mismatch')
    ex={}
    for x in preview['preview']['boats']:
        lane=int(x['boat']);t=float(x['exhibition_time']);course=int(x['exhibition_course'])
        st=norm(x.get('exhibition_st_raw','')).upper()
        if st.startswith('F'):st=-float(st[1:])
        else:st=float(st)
        if lane in ex or not 5<t<9 or not math.isfinite(st) or not -.5<=st<=.5:raise ValueError('invalid exhibition')
        ex[lane]=(t,course,st)
    if set(ex)!=set(boats) or {v[1] for v in ex.values()}!=set(range(1,7)):raise ValueError('invalid exhibition courses')
    for lane,b in boats.items():
        t,c,st=ex[lane]
        b.update(ex_rank=sum(v[0]<t for v in ex.values())+1,course=c,st=st,finish=finish[lane][1])
    return boats

def feature_row(ref,day,key,p,raw,ph,rh):
    settled=score(p,raw)
    if settled['status']!='settled':return None
    # Exclude all refund races from this normal-finisher feature comparison.
    if any(tab and tab[0] and norm(tab[0][0])=='返還' and any(re.search('[1-6]',norm(c)) for line in tab[1:] for c in line) for tab in raw.get('tables',[])):return None
    if raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):raise ValueError('feature race identity mismatch')
    entry,preview,eh,xh=feature_pages(ref,day,key,p)
    boats=feature_boats(entry,preview,raw)
    q=p['probabilities'];actual=tuple(map(int,settled['actual'].split('-')))
    if {l for l,b in boats.items() if b['finish']<=3}!=set(actual):raise ValueError('feature finish/payout mismatch')
    excluded=set(settled['exclusion24']['excluded'])
    pairs=[]
    for pair,pool in REPLAY_PAIR_POOLS.items():
        ranked=sorted(pool,key=lambda i:(-q[i],i))
        xs=[boats[l] for l in pair]
        regs=sorted(b['reg'] for b in xs)
        features=dict(pair=''.join(map(str,pair)),venue_pair=key[:2]+':'+''.join(map(str,pair)),
            national3=int(sum(b['rates'][0] for b in xs)/40),
            local3=int(sum(b['rates'][1] for b in xs)/40),
            motor3=int(sum(b['rates'][2] for b in xs)/40),
            grade=sum(b['grade'].startswith('A') for b in xs),
            exhibition_rank=sum(b['ex_rank'] for b in xs)//3,
            exhibition_course=sum(b['course'] for b in xs)//3,
            exhibition_start=sum(0<=b['st']<=.10 for b in xs),
            racer_pair=':'.join(map(str,regs)))
        pairs.append(dict(lanes=list(pair),p=sum(q[i] for i in pool),hit=set(pair)<=set(actual),
            regs=regs,features=features,allowed=not set(pair)&excluded,
            tickets=[''.join(map(str,REPLAY_ORD[i])) for i in ranked[:2]],
            hard_tickets=[''.join(map(str,REPLAY_ORD[i])) for i in ranked if not REPLAY_SETS[i]&excluded][:2]))
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,entry_sha256=eh,preview_sha256=xh,
        result_at=raw['fetched_at'],actual=''.join(map(str,actual)),payout=settled['trifecta_payout'],pairs=pairs)

FEATURE_GROUPS={'entry':('national3','local3','motor3','grade'),
    'exhibition':('exhibition_rank','exhibition_course','exhibition_start'),
    'racer':('racer_pair','reg'),'base':('pair','venue_pair')}
def feature_fit(rows):
    stats={}
    for row in rows:
        for pair in row['pairs']:
            residual=int(pair['hit'])-pair['p']
            keys=list(pair['features'].items())+[('reg',r) for r in pair['regs']]
            for k in keys:
                n,s=stats.get(k,(0,0.0));stats[k]=(n+1,s+residual)
    return stats

def feature_rank(row,stats):
    def correction(pair,group):
        values=[]
        for name in FEATURE_GROUPS[group]:
            keys=[(name,r) for r in pair['regs']] if name=='reg' else [(name,pair['features'][name])]
            prior=160 if group=='racer' else 100
            for key in keys:
                n,s=stats.get(key,(0,0.0));values.append(s/(n+prior))
        return sum(values)/len(values)
    def value(pair,mode):
        p=pair['p']
        if mode in ('baseline','unrestricted'):return p
        base=correction(pair,'base')
        adj=.35*base+.65*correction(pair,mode) if mode!='combined' else .25*sum(correction(pair,g) for g in FEATURE_GROUPS)
        return p+max(-.06,min(.06,adj))
    axes={};results={}
    for mode in FEATURE_MODES:
        pool=[p for p in row['pairs'] if p['allowed']] if mode=='baseline' else row['pairs']
        ranked=sorted(pool,key=lambda p:(-value(p,mode),p['lanes']))[:3]
        axes[mode]=dict(pairs=[x['lanes'] for x in ranked],probabilities=[x['p'] for x in ranked],hits=[x['hit'] for x in ranked])
        tickets=ranked[0]['hard_tickets' if mode=='baseline' else 'tickets']
        for n in (1,2):
            pick=tickets[:n]
            if len(pick)!=n or len(set(pick))!=n:raise ValueError('feature ticket count')
            hit=row['actual'] in pick;win=row['payout'] if hit else 0
            results[f'{mode}_{n}']=dict(tickets=pick,hit=int(hit),stake=100*n,paid=win,refund=0,win=win)
    return dict(key=row['key'],axes=axes,results=results,refund_race=False)

def feature_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/axis_racer_exhibition_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==FEATURE_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if len(reports)<4:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate feature race')
    days=[d['date'] for d in reports];test=[];daily={};training={}
    for day in days[3:]:
        midnight=stamp(day+'T00:00:00+09:00')
        earlier=[r for r in rows if r['day']<day and stamp(r['result_at'])<midnight]
        stats=feature_fit(earlier)
        current=[feature_rank(r,stats) for r in rows if r['day']==day]
        training[day]=dict(n=len(earlier),dates=[d for d in days if d<day],test_n=len(current))
        daily[day]=dict(axes=axis15_metrics(current),tickets=mix_metrics(current))
        test.extend(current)
    result=dict(policy=FEATURE_POLICY,research_only=True,virtual_only=True,retrospective=True,production_eligible=False,
        source_n=len(rows),test_n=len(test),training=training,axes=axis15_metrics(test),tickets=mix_metrics(test),daily=daily,
        coverage=[dict(date=d['date'],saved=d['saved'],matched=len(d['races']),pending=len(d['pending'])) for d in reports],
        limitations=['exact entry and exhibition timestamps required','normal six-finisher subset only',
            'racer and racer-pair residuals are sparse short-history estimates; no actual course history claim'])
    target=out/'axis_racer_exhibition_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def feature_selftest():
    # Deduplication and outcome-independent ranking on a complete toy field.
    pairs=[]
    for pair in REPLAY_PAIRS:
        f={k:0 for k in ('pair','venue_pair','national3','local3','motor3','grade','exhibition_rank','exhibition_course','exhibition_start','racer_pair')}
        ts=[''.join(map(str,REPLAY_ORD[i])) for i in REPLAY_PAIR_POOLS[pair][:2]]
        pairs.append(dict(lanes=list(pair),p=.2,hit=pair==(1,2),regs=list(pair),features=f,allowed=True,tickets=ts,hard_tickets=ts))
    row=dict(key='01-01',pairs=pairs,actual='123',payout=800)
    ranked=feature_rank(row,feature_fit([]))
    assert len(ranked['axes'])==6 and len(ranked['results'])==12
    assert ranked['axes']['baseline']['pairs'][0]==[1,2]
    assert all(v['stake'] in (100,200) for v in ranked['results'].values())


# Optimize the chance that at least one of three distinct pairs is in the
# actual top three. Overlap is measured exactly over the 20 unordered triples,
# not by adding marginal pair probabilities. No result enters selection.
COVER_POLICY='axis-three-pair-coverage-v1'
COVER_TRIPLES=tuple(itertools.combinations(range(1,7),3))
COVER_SETS=tuple(frozenset(t) for t in COVER_TRIPLES)
COVER_TRIPLE_POOLS=tuple(tuple(i for i,t in enumerate(REPLAY_SETS) if t==s) for s in COVER_SETS)
COVER_MASKS={p:sum(1<<j for j,t in enumerate(COVER_SETS) if set(p)<=t) for p in REPLAY_PAIRS}
COVER_COMBOS=tuple(itertools.combinations(REPLAY_PAIRS,3))
COVER_MODES=('baseline','all15_rank','anchor_greedy','anchor_exact','global_exact')
def cover_choices(p):
    q=p['probabilities']
    if len(q)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q) or not math.isclose(sum(q),1,rel_tol=1e-6):
        raise ValueError('invalid coverage probabilities')
    if tuple(map(int,p['trifecta'].split('-')))!=REPLAY_ORD[max(range(120),key=lambda i:q[i])]:
        raise ValueError('coverage order mismatch')
    weights=[sum(q[i] for i in pool) for pool in COVER_TRIPLE_POOLS]
    cache={0:0.0}
    def mass(mask):
        if mask not in cache:cache[mask]=sum(w for j,w in enumerate(weights) if mask&(1<<j))
        return cache[mask]
    def mask(pairs):
        m=0
        for pair in pairs:m|=COVER_MASKS[pair]
        return m
    def order(pairs,first=None):
        left=set(pairs);chosen=[];m=0
        if first is not None:
            chosen.append(first);left.remove(first);m=COVER_MASKS[first]
        while left:
            pair=min(left,key=lambda x:(-mass(m|COVER_MASKS[x]),x))
            chosen.append(pair);left.remove(pair);m|=COVER_MASKS[pair]
        return chosen
    absent={k:sum(v for t,v in zip(COVER_SETS,weights) if k not in t) for k in range(1,7)}
    excluded=sorted(absent,key=lambda k:(-absent[k],k))[:2]
    all_pairs=sorted(REPLAY_PAIRS,key=lambda pair:(-mass(COVER_MASKS[pair]),pair))
    baseline=[x for x in all_pairs if not set(x)&set(excluded)][:3]
    first=baseline[0]
    greedy=order(REPLAY_PAIRS,first)[:3]
    # For equal union mass keep higher single-pair probability, then
    # deterministic lexicographic tie break.
    def objective(pairs):
        return (-mass(mask(pairs)),-max(mass(COVER_MASKS[x]) for x in pairs),pairs)
    anchor=min((c for c in COVER_COMBOS if first in c),key=objective)
    global_best=min(COVER_COMBOS,key=objective)
    selections={'baseline':baseline,'all15_rank':all_pairs[:3],
        'anchor_greedy':greedy,'anchor_exact':order(anchor,first),
        'global_exact':order(global_best)}
    output={}
    for name,pairs in selections.items():
        if len(set(pairs))!=3:raise ValueError('duplicate coverage pair')
        m=mask(pairs)
        pool=[i for i,t in enumerate(REPLAY_SETS) if any(set(pair)<=t for pair in pairs)]
        if name=='baseline':pool=[i for i in pool if not REPLAY_SETS[i]&set(excluded)]
        tickets=sorted(pool,key=lambda i:(-q[i],i))[:8]
        output[name]=dict(pairs=[list(x) for x in pairs],probabilities=[mass(COVER_MASKS[x]) for x in pairs],
            coverage=[mass(mask(pairs[:k])) for k in (1,2,3)],tickets=[REPLAY_ORD[i] for i in tickets])
    return output

def cover_row(p,raw,ph,rh,key):
    if p.get('key')!=key or raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):
        raise ValueError('coverage race mismatch')
    result=score(p,raw)
    if result['status']!='settled':return None
    actual=tuple(map(int,result['actual'].split('-')))
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for line in tab[1:]:
                for c in line:refunded.update(map(int,re.findall('[1-6]',norm(c))))
    if refunded.intersection(actual):raise ValueError('coverage refund conflict')
    axes={};tickets={}
    for name,c in cover_choices(p).items():
        hits=[set(pair)<=set(actual) for pair in c['pairs']]
        axes[name]=dict(pairs=c['pairs'],probabilities=c['probabilities'],hits=hits,coverage=c['coverage'])
        for n in (2,4,8):
            chosen=c['tickets'][:n]
            if len(chosen)!=n or len(set(chosen))!=n:raise ValueError('coverage ticket count')
            hit=actual in chosen;win=result['trifecta_payout'] if hit else 0
            refund=100*sum(bool(refunded.intersection(t)) for t in chosen)
            tickets[f'{name}_{n}']=dict(tickets=[''.join(map(str,t)) for t in chosen],hit=int(hit),
                stake=n*100,paid=win+refund,refund=refund,win=win)
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,refund_race=bool(refunded),axes=axes,results=tickets)

def cover_metrics(rows):
    out=axis15_metrics(rows)
    for mode,m in out.items():
        xs=[r['axes'][mode] for r in rows]
        m['mean_predicted_coverage']=[100*sum(x['coverage'][i] for x in xs)/len(xs) for i in range(3)]
        m['mean_pairs_with_1']=sum(sum(1 in p for p in x['pairs']) for x in xs)/len(xs)
        m['all_three_include_1_pct']=100*sum(all(1 in p for p in x['pairs']) for x in xs)/len(xs)
    return out

def cover_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/axis_three_pair_coverage_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==COVER_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if not reports:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate coverage race')
    paired={}
    for mode in COVER_MODES:
        a=[r['axes']['baseline'] for r in rows];b=[r['axes'][mode] for r in rows]
        paired[mode]=dict(n=len(rows),first_changed=sum(x['pairs'][0]!=y['pairs'][0] for x,y in zip(a,b)),
            candidate_set_changed=sum({tuple(p) for p in x['pairs']}!={tuple(p) for p in y['pairs']} for x,y in zip(a,b)),
            first_gain=sum(not x['hits'][0] and y['hits'][0] for x,y in zip(a,b)),
            first_loss=sum(x['hits'][0] and not y['hits'][0] for x,y in zip(a,b)),
            cover_gain=sum(not any(x['hits']) and any(y['hits']) for x,y in zip(a,b)),
            cover_loss=sum(any(x['hits']) and not any(y['hits']) for x,y in zip(a,b)))
    result=dict(policy=COVER_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        n=len(rows),dates=[d['date'] for d in reports],axes=cover_metrics(rows),paired=paired,tickets=mix_metrics(rows),
        normal_axes=cover_metrics([r for r in rows if not r['refund_race']]),
        daily={d['date']:dict(n=len(d['races']),axes=cover_metrics(d['races']),tickets=replay_metrics(d['races'])) for d in reports},
        coverage=[dict(date=d['date'],saved=d['saved'],settled=len(d['races']),pending=len(d['pending'])) for d in reports])
    target=out/'axis_three_pair_coverage_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def cover_selftest():
    q=[1/120]*120
    p={'probabilities':q,'trifecta':'1-2-3'}
    c=cover_choices(p)
    assert set(c)==set(COVER_MODES)
    assert all(len(x['tickets'])==8 and len(set(x['tickets']))==8 for x in c.values())
    assert c['anchor_greedy']['pairs'][0]==c['baseline']['pairs'][0]==c['anchor_exact']['pairs'][0]
    assert c['anchor_exact']['coverage'][2]+1e-9>=c['anchor_greedy']['coverage'][2]
    assert c['global_exact']['coverage'][2]+1e-9>=c['anchor_exact']['coverage'][2]
    assert c['global_exact']['coverage'][2]+1e-9>=c['all15_rank']['coverage'][2]
    assert math.isclose(c['global_exact']['coverage'][2],.6)
    for x in c.values():
        assert x['coverage']==sorted(x['coverage']) and all(0<=v<=1+1e-9 for v in x['coverage'])


# Independent full-field research; no axis, exclusion, or market input.
INDEPENDENT_POLICY='independent120-v1'
INDEPENDENT_MODELS=('joint','position_product','blend50')
INDEPENDENT_COUNTS=tuple(range(1,13))
INDEPENDENT_TARGETS=(10,20,30,40)

def independent_choices(q):
    if len(q)!=120 or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in q) or not math.isclose(sum(q),1,rel_tol=1e-6):
        raise ValueError('invalid independent probabilities')
    marg=[[sum(v for order,v in zip(REPLAY_ORD,q) if order[j]==lane) for lane in range(1,7)] for j in range(3)]
    factor=[math.prod(marg[j][lane-1] for j,lane in enumerate(order)) for order in REPLAY_ORD]
    total=sum(factor)
    if total<=0:raise ValueError('invalid position-product distribution')
    product=[v/total for v in factor]
    distributions={'joint':list(q),'position_product':product,'blend50':[(a+b)/2 for a,b in zip(q,product)]}
    result={}
    for name,dist in distributions.items():
        ranked=sorted(range(120),key=lambda i:(-dist[i],i))
        for n in INDEPENDENT_COUNTS:
            result[f'{name}_{n}']=(ranked[:n],sum(dist[i] for i in ranked[:n]))
        for target in INDEPENDENT_TARGETS:
            n=next((n for n in INDEPENDENT_COUNTS if sum(dist[i] for i in ranked[:n])>=target/100),12)
            result[f'{name}_mass{target}']=(ranked[:n],sum(dist[i] for i in ranked[:n]))
    return result,distributions

def independent_row(p,raw,ph,rh,key):
    if p.get('key')!=key or raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):
        raise ValueError('independent race identity mismatch')
    settled=score(p,raw)
    if settled['status']!='settled':return None
    actual=tuple(map(int,settled['actual'].split('-')))
    q=p['probabilities']
    choices,distributions=independent_choices(q)
    if tuple(map(int,p['trifecta'].split('-')))!=REPLAY_ORD[max(range(120),key=lambda i:q[i])]:
        raise ValueError('independent order mismatch')
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for line in tab[1:]:
                for cell in line:refunded.update(map(int,re.findall('[1-6]',norm(cell))))
    if refunded.intersection(actual):raise ValueError('independent refund conflict')
    results={}
    for name,(indices,mass) in choices.items():
        tickets=[REPLAY_ORD[i] for i in indices]
        hit=actual in tickets
        refund=100*sum(bool(refunded.intersection(t)) for t in tickets)
        win=settled['trifecta_payout'] if hit else 0
        results[name]=dict(hit=int(hit),stake=100*len(tickets),paid=win+refund,refund=refund,win=win,
            predicted_mass=mass,tickets=[''.join(map(str,t)) for t in tickets])
    actual_index=REPLAY_ORD.index(actual)
    scores={name:dict(logloss=-math.log(max(1e-15,dist[actual_index])),
        brier=sum((v-int(i==actual_index))**2 for i,v in enumerate(dist)),
        actual_rank=sorted(range(120),key=lambda i:(-dist[i],i)).index(actual_index)+1) for name,dist in distributions.items()}
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,refund_race=bool(refunded),results=results,distribution_scores=scores)

def independent_metrics(rows):
    out=mix_metrics(rows)
    for name,m in out.items():
        xs=[r['results'][name] for r in rows if name in r['results']]
        m['mean_predicted_mass_pct']=100*sum(x['predicted_mass'] for x in xs)/len(xs)
        m['event_brier']=sum((x['predicted_mass']-x['hit'])**2 for x in xs)/len(xs)
    return out

def independent_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/independent120_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==INDEPENDENT_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if not reports:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate independent race')
    days=sorted({r['day'] for r in rows})
    scores={name:{k:sum(r['distribution_scores'][name][k] for r in rows)/len(rows) for k in ('logloss','brier','actual_rank')} for name in INDEPENDENT_MODELS} if rows else {}
    test=[];selections=[]
    for day in days[3:]:
        train=[r for r in rows if r['day']<day]
        tm=independent_metrics(train)
        # Select distribution by strictly prior-day accuracy at each identical count.
        selected={n:max(INDEPENDENT_MODELS,key=lambda m:(tm[f'{m}_{n}']['hit_pct'],-tm[f'{m}_{n}']['event_brier'],-INDEPENDENT_MODELS.index(m))) for n in INDEPENDENT_COUNTS}
        todays=[r for r in rows if r['day']==day]
        selections.append(dict(date=day,training_n=len(train),test_n=len(todays),chosen_by_count=selected))
        for row in todays:
            test.append(dict(row,results={f'walk_accuracy_{n}':row['results'][f'{m}_{n}'] for n,m in selected.items()}))
    result=dict(policy=INDEPENDENT_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        odds_used=False,axis_used=False,exclusion_used=False,n=len(rows),dates=days,
        metrics=independent_metrics(rows),normal_only_metrics=independent_metrics([r for r in rows if not r['refund_race']]),
        distribution_scores=scores,daily={d['date']:independent_metrics(d['races']) for d in reports},
        coverage=[dict(date=d['date'],scheduled=d['scheduled'],saved=d['saved'],settled=len(d['races']),pending=len(d['pending'])) for d in reports],
        walk_forward=dict(n=len(test),selections=selections,metrics=independent_metrics(test)),
        limitations=['same frozen X20 distribution; position product and blend are not independent trained models','all available immutable predictions, missing races reported rather than fabricated','mass policies capped at 12 tickets; no guaranteed coverage','research only, no live predictions or adoption'])
    target=out/'independent120_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def independent_selftest():
    q=[0.0]*120
    q[REPLAY_ORD.index((6,5,4))]=.7
    q[REPLAY_ORD.index((1,2,3))]=.3
    choices,dist=independent_choices(q)
    assert len(choices)==48
    assert all(len(set(v[0]))==len(v[0]) and 1<=len(v[0])<=12 for v in choices.values())
    assert all(math.isclose(sum(v),1) for v in dist.values())
    assert choices['joint_1'][0]==[REPLAY_ORD.index((6,5,4))]
    assert len(choices['joint_mass40'][0])==1
    assert math.isclose(choices['joint_2'][1],1)
    uniform,_=independent_choices([1/120]*120)
    assert len(uniform['joint_mass40'][0])==12
    try:independent_choices([0]*120)
    except ValueError:pass
    else:raise AssertionError('invalid independent distribution accepted')


# Full-field prior-day calibration. No axis, exclusion, or odds in ranking.
RANK_POLICY='independent120-prior-day-residual-v1'
RANK_MODES=('baseline','lane_venue','entry','exhibition','racer','combined')
RANK_GROUPS={'lane_venue':('lane','venue_lane'),'entry':('national3','local3','motor3','boat3','grade'),
    'exhibition':('ex_rank','course','st_bucket'),'racer':('reg',)}

def rank_boats(entry,preview):
    # Prediction inputs only; no result identity or finish used here.
    boats={}
    for row in entry.get('tables',[[]])[0]:
        if len(row)<8 or not re.fullmatch('[1-6]',norm(row[0])):continue
        lane=int(norm(row[0]));m=re.match(r'^(\d{4})\s*/\s*([AB][12])\b',norm(row[2]))
        if not m:continue
        rates=[float(norm(row[k]).split()[2]) for k in (4,5,6,7)]
        if lane in boats or any(not math.isfinite(v) or not 0<=v<=100 for v in rates):raise ValueError('invalid entry rates')
        boats[lane]=dict(reg=int(m[1]),grade=m[2],**{k:int(v//10) for k,v in zip(('national3','local3','motor3','boat3'),rates)})
    if set(boats)!=set(range(1,7)) or len({v['reg'] for v in boats.values()})!=6:raise ValueError('incomplete entry')
    ex={}
    for x in preview['preview']['boats']:
        lane=int(x['boat']);t=float(x['exhibition_time']);c=int(x['exhibition_course'])
        st=norm(x.get('exhibition_st_raw','')).upper()
        st=-float(st[1:]) if st.startswith('F') else float(st)
        if lane in ex or not 5<t<9 or not math.isfinite(st) or not -.5<=st<=.5:raise ValueError('invalid exhibition')
        ex[lane]=(t,c,st)
    if set(ex)!=set(boats) or {v[1] for v in ex.values()}!=set(boats):raise ValueError('incomplete exhibition')
    for lane,b in boats.items():
        t,c,st=ex[lane]
        b.update(ex_rank=sum(v[0]<t for v in ex.values())+1,course=c,st_bucket=max(-5,min(5,math.floor(st/.05))))
    return {str(l):v for l,v in boats.items()}

def rank_source(ref,day,key,p,raw,ph,rh):
    if p.get('key')!=key or raw.get('venue')!=int(key[:2]) or raw.get('race')!=int(key[3:]):raise ValueError('rank identity mismatch')
    settled=score(p,raw)
    if settled['status']!='settled':return None
    q=p['probabilities']
    independent_choices(q)
    if tuple(map(int,p['trifecta'].split('-')))!=REPLAY_ORD[max(range(120),key=lambda i:q[i])]:raise ValueError('rank order mismatch')
    refunded=set()
    for tab in raw.get('tables',[]):
        if tab and tab[0] and norm(tab[0][0])=='返還':
            for line in tab[1:]:
                for cell in line:refunded.update(map(int,re.findall('[1-6]',norm(cell))))
    actual=settled['actual'].replace('-','')
    if refunded.intersection(map(int,actual)):raise ValueError('rank refund conflict')
    boats={};eh=xh=None;status='matched'
    try:
        entry,preview,eh,xh=feature_pages(ref,day,key,p)
        boats=rank_boats(entry,preview)
    except (KeyError,ValueError,TypeError,IndexError,AttributeError) as e:
        status=str(e)
    return dict(key=key,prediction_sha256=ph,result_sha256=rh,result_at=raw['fetched_at'],
        q=q,actual=actual,payout=settled['trifecta_payout'],refunded=sorted(refunded),
        boats=boats,feature_status=status,entry_sha256=eh,preview_sha256=xh)

def rank_keys(row,lane,j,group):
    if group=='lane_venue':
        vals={'lane':lane,'venue_lane':row['key'][:2]+':'+str(lane)}
    else:vals=row['boats'].get(str(lane),{})
    return [(j,k,vals[k]) for k in RANK_GROUPS[group] if k in vals]

def rank_fit(rows):
    stats={}
    for row in rows:
        if row['refunded']:continue
        q=row['q']
        for j in range(3):
            for lane in range(1,7):
                expected=sum(v for order,v in zip(REPLAY_ORD,q) if order[j]==lane)
                observed=int(int(row['actual'][j])==lane)
                for group in RANK_GROUPS:
                    for key in rank_keys(row,lane,j,group):
                        o,e,n=stats.get(key,(0,0.,0))
                        stats[key]=(o+observed,e+expected,n+1)
    return stats

def rank_distribution(row,stats,mode):
    q=row['q']
    if mode=='baseline':return list(q)
    groups=tuple(RANK_GROUPS) if mode=='combined' else (mode,)
    if not row['boats'] and mode in ('entry','exhibition','racer'):return list(q)
    if not row['boats'] and mode=='combined':groups=('lane_venue',)
    adj={}
    for j in range(3):
        for lane in range(1,7):
            corrections=[]
            for group in groups:
                values=[]
                for key in rank_keys(row,lane,j,group):
                    o,e,n=stats.get(key,(0,0.,0))
                    # Shrink toward no correction; sparse categories remain near baseline.
                    prior=40 if group=='racer' else 25
                    values.append(math.log((o+prior)/(e+prior)))
                if values:corrections.append(sum(values)/len(values))
            adj[j,lane]=max(-.35,min(.35,sum(corrections)/len(corrections))) if corrections else 0.
    weighted=[v*math.exp(sum(adj[j,lane] for j,lane in enumerate(order))) for order,v in zip(REPLAY_ORD,q)]
    total=sum(weighted)
    return [v/total for v in weighted]

def rank_evaluate(row,stats):
    results={};scores={}
    actual=tuple(map(int,row['actual']));idx=REPLAY_ORD.index(actual);ref=set(row['refunded'])
    for mode in RANK_MODES:
        q=rank_distribution(row,stats,mode)
        ranked=sorted(range(120),key=lambda i:(-q[i],i))
        scores[mode]=dict(logloss=-math.log(max(1e-15,q[idx])),brier=sum((v-int(i==idx))**2 for i,v in enumerate(q)),
            actual_rank=ranked.index(idx)+1)
        for n in INDEPENDENT_COUNTS:
            chosen=ranked[:n];tickets=[REPLAY_ORD[i] for i in chosen]
            hit=idx in chosen;win=row['payout'] if hit else 0
            refund=100*sum(bool(ref.intersection(t)) for t in tickets)
            results[f'{mode}_{n}']=dict(hit=int(hit),stake=n*100,paid=win+refund,win=win,refund=refund,
                predicted_mass=sum(q[i] for i in chosen),tickets=[''.join(map(str,t)) for t in tickets])
    return dict(key=row['key'],results=results,distribution_scores=scores,matched=bool(row['boats']),refund_race=bool(ref))


# Compact full-field forecast research. Equal-stake virtual evaluation only.
COMPACT_POLICY='independent120-compact-v1'
COMPACT_MODES=('base','racer','exhibition','blend_re','blend_bre')
COMPACT_RULES=('fixed1','fixed2','fixed3','ratio65','ratio80','ratio95','consensus')

def compact_distributions(row,stats):
    b=rank_distribution(row,stats,'baseline')
    r=rank_distribution(row,stats,'racer')
    e=rank_distribution(row,stats,'exhibition')
    return dict(base=b,racer=r,exhibition=e,blend_re=[(x+y)/2 for x,y in zip(r,e)],
        blend_bre=[(x+y+z)/3 for x,y,z in zip(b,r,e)])

def compact_choices(row,stats):
    distributions=compact_distributions(row,stats)
    rankings={k:sorted(range(120),key=lambda i:(-q[i],i)) for k,q in distributions.items()}
    unanimous=len({rankings[m][0] for m in ('base','racer','exhibition')})==1
    out={}
    for mode,q in distributions.items():
        ranked=rankings[mode]
        ratio=q[ranked[1]]/q[ranked[0]] if q[ranked[0]]>0 else 1.
        counts=dict(fixed1=1,fixed2=2,fixed3=3,ratio65=1+int(ratio>=.65),
            ratio80=1+int(ratio>=.80),ratio95=1+int(ratio>=.95),
            consensus=1 if unanimous and ratio<.80 else 2)
        for rule,n in counts.items():
            ids=ranked[:n]
            out[f'{mode}_{rule}']=(ids,sum(q[i] for i in ids))
    return out


# Diagnostic decomposition only: distinguish boat-set errors from order errors.
def order_error_parts(tickets,actual):
    ts=[tuple(map(int,t)) for t in tickets]
    a=tuple(map(int,actual))
    same_set=any(set(t)==set(a) for t in ts)
    hit=a in ts
    return dict(exact=int(hit),same_three=int(same_set),
        order_only_miss=int(same_set and not hit),boat_set_miss=int(not same_set),
        position_covered=[int(any(t[j]==a[j] for t in ts)) for j in range(3)],
        best_overlap=max((len(set(t)&set(a)) for t in ts),default=0))

def order_error_summary(rows,mode):
    rows=[r for r in rows if not r['refund_race']]
    xs=[r['results'][mode]['order_errors'] for r in rows]
    n=len(xs)
    if not n:return dict(n=0)
    same=sum(x['same_three'] for x in xs);exact=sum(x['exact'] for x in xs)
    return dict(n=n,exact=exact,same_three=same,order_only_miss=sum(x['order_only_miss'] for x in xs),
        boat_set_miss=sum(x['boat_set_miss'] for x in xs),
        position_covered=[sum(x['position_covered'][j] for x in xs) for j in range(3)],
        position_coverage_pct=[100*sum(x['position_covered'][j] for x in xs)/n for j in range(3)],
        exact_given_same_three_pct=100*exact/same if same else None,
        overlap_counts={str(i):sum(x['best_overlap']==i for x in xs) for i in range(4)})

def order_error_selftest():
    x=order_error_parts(['123','132'],'213')
    assert x['same_three']==1 and x['order_only_miss']==1 and x['position_covered']==[0,0,1]
    x=order_error_parts(['123','124'],'126')
    assert x['boat_set_miss']==1 and x['best_overlap']==2
    assert order_error_parts(['123','124'],'123')['exact']==1

def compact_evaluate(row,stats):
    idx=REPLAY_ORD.index(tuple(map(int,row['actual'])))
    ref=set(row['refunded'])
    results={}
    for name,(ids,mass) in compact_choices(row,stats).items():
        orders=[REPLAY_ORD[i] for i in ids]
        hit=idx in ids
        win=row['payout'] if hit else 0
        refund=100*sum(bool(ref.intersection(t)) for t in orders)
        results[name]=dict(hit=int(hit),stake=len(ids)*100,paid=win+refund,
            win=win,refund=refund,predicted_mass=mass,tickets=[''.join(map(str,t)) for t in orders],
            order_errors=order_error_parts(orders,row['actual']))
    return dict(key=row['key'],results=results,matched=bool(row['boats']),refund_race=bool(ref))

def compact_report(out,rows,training,coverage):
    if not rows:return
    days=sorted({r['day'] for r in rows})
    daily={d:independent_metrics([r for r in rows if r['day']==d]) for d in days}
    metrics=independent_metrics(rows)
    for name,m in metrics.items():
        xs=[r['results'][name] for r in rows]
        m['one_point_races']=sum(x['stake']==100 for x in xs)
        m['two_point_races']=sum(x['stake']==200 for x in xs)
        m['three_point_races']=sum(x['stake']==300 for x in xs)
        m['incremental_hits_vs_base2']=m['hits']-metrics['base_fixed2']['hits']
        m['incremental_profit_vs_base2']=m['profit']-metrics['base_fixed2']['profit']
    result=dict(policy=COMPACT_POLICY,research_only=True,retrospective=True,virtual_only=True,
        production_eligible=False,axis_used=False,exclusion_used=False,odds_used=False,
        test_n=len(rows),training=training,coverage=coverage,daily=daily,metrics=metrics,
        matched_only_metrics=independent_metrics([r for r in rows if r['matched']]),
        order_errors={m:order_error_summary(rows,m) for m in metrics},
        limitations=['all candidates use a common frozen X20 source, not independent usual forecast models',
            'fixed thresholds predeclared; results exploratory, not proof of future performance',
            'no race filtering, 3-point case is comparison only, no live forecast changes'])
    target=out/'independent120_compact_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def compact_selftest():
    row=dict(key='01-01',q=[1/120]*120,actual='654',payout=800,refunded=[],boats={})
    a=compact_choices(row,{})
    assert len(a)==35
    assert a==compact_choices(dict(row,actual='123',payout=9999),{})
    for name,(ids,mass) in a.items():
        assert len(ids)==len(set(ids)) and 0<mass<=1
        assert len(ids)<= (3 if name.endswith('fixed3') else 2)
    assert len(a['base_ratio95'][0])==2
    q=[0.]*120;q[0]=.9;q[1]=.1
    assert len(compact_choices(dict(row,q=q),{})['base_consensus'][0])==1
    x=compact_evaluate(dict(row,actual='123',refunded=[6]),{})
    assert x['results']['base_fixed1']['paid']==800

def rank_summary(out):
    reports=[]
    for path in sorted(out.glob('20??-??-??/independent120_rank_source_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==RANK_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if len(reports)<4:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    if len({(r['day'],r['key']) for r in rows})!=len(rows):raise ValueError('duplicate rank race')
    days=[d['date'] for d in reports];tests=[];training={};daily={};compact_rows=[]
    for day in days[3:]:
        midnight=stamp(day+'T00:00:00+09:00')
        earlier=[r for r in rows if r['day']<day and stamp(r['result_at'])<midnight]
        stats=rank_fit(earlier)
        today=[rank_evaluate(r,stats) for r in rows if r['day']==day]
        compact_rows.extend(dict(compact_evaluate(r,stats),day=day) for r in rows if r['day']==day)
        tests.extend(today)
        training[day]=dict(n=len(earlier),normal_n=sum(not r['refunded'] for r in earlier),
            matched_n=sum(bool(r['boats']) for r in earlier),test_n=len(today))
        daily[day]=independent_metrics(today)
    matched=[r for r in tests if r['matched']]
    scores={m:{k:sum(r['distribution_scores'][m][k] for r in tests)/len(tests) for k in ('logloss','brier','actual_rank')} for m in RANK_MODES} if tests else {}
    result=dict(policy=RANK_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        axis_used=False,exclusion_used=False,odds_used=False,source_n=len(rows),test_n=len(tests),matched_test_n=len(matched),
        training=training,daily=daily,metrics=independent_metrics(tests),matched_only_metrics=independent_metrics(matched),
        distribution_scores=scores,coverage=[dict(date=d['date'],scheduled=d['scheduled'],saved=d['saved'],settled=len(d['races']),
            matched=sum(bool(r['boats']) for r in d['races']),pending=len(d['pending'])) for d in reports],
        limitations=['same frozen X20 base; not independently trained models','fixed predeclared shrinkage, no same-day labels in training',
            'missing feature data retained; feature modes fall back to base, combined to lane/venue',
            'refund races retained for evaluation, omitted from training','no live prediction changes'])
    target=out/'independent120_rank_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)
    compact_report(out,compact_rows,training,result['coverage'])

def rank_selftest():
    q=[1/120]*120
    row=dict(key='01-01',q=q,actual='654',payout=800,refunded=[],boats={})
    assert rank_distribution(row,{},'baseline')==q
    stats=rank_fit([row])
    for m in RANK_MODES:
        v=rank_distribution(row,stats,m)
        assert math.isclose(sum(v),1)
        assert v==rank_distribution(dict(row,actual='123',payout=9999),stats,m)
    scored=rank_evaluate(row,stats)
    assert len(scored['results'])==72
    assert all(len(set(v['tickets']))*100==v['stake'] for v in scored['results'].values())
    assert rank_distribution(row,stats,'entry')==q


# Retrospective high-payout exposure study; never publishes live selections.
PAYOUT_STUDY_POLICY='independent120-payout-exposure-v1'
PAYOUT_STUDY_MODES=('baseline','band20','band50','band100','mixed20_50','mixed50_100')

def payout_market(ref,day,key,cut,forecast_at,allow_partial=False,earlier_than=None):
    from urllib.parse import urlsplit,parse_qs
    decision=cut-datetime.timedelta(minutes=9)
    if forecast_at>decision:return None
    rev=cut.strftime('%H%M')
    candidates=[]
    for slot in (10,15,20):
        obj,h=get(ref,f'live/{day}/timed/{key}/{rev}-{slot:02}.json')
        try:
            page=obj['pages']['odds3t']
            if page['status']!='saved' or (not allow_partial and page['matrix_complete'] is not True):continue
            if stamp(obj['deadline'])!=cut or stamp(page['deadline'])!=cut:continue
            url=urlsplit(page['source']);query=parse_qs(url.query)
            if url.hostname!='www.boatrace.jp' or not url.path.endswith('/odds3t'):continue
            if query.get('hd')!=[day.replace('-','')] or query.get('jcd')!=[key[:2]] or query.get('rno')!=[str(int(key[3:]))]:continue
            fetched=stamp(page['fetched_at']);published=stamp(page['publisher_at'])
            if earlier_than is not None and fetched>earlier_than:continue
            if not published<=fetched<=decision or published.astimezone(JST).date()!=cut.date():continue
            quotes=[]
            for t in REPLAY_ORD:
                try:
                    v=float(page['odds']['-'.join(map(str,t))]);quotes.append(v if math.isfinite(v) and v>0 else None)
                except (KeyError,TypeError,ValueError):quotes.append(None)
            known=sum(v is not None for v in quotes)
            if not known or (not allow_partial and known!=120):continue
            candidates.append((fetched,published,slot,quotes,h))
        except (KeyError,ValueError,TypeError,AttributeError,IndexError):continue
    if not candidates:return None
    f,p,slot,quotes,h=max(candidates,key=lambda x:x[:2])
    return dict(quotes=quotes,odds_at=f.isoformat(),published_at=p.isoformat(),slot=slot,source_sha256=h)

def payout_exposure_choices(q,odds):
    # Equal two-point budget. Probability ranks within fixed market bands.
    # This measures exposure trade-offs, not a guarantee or an EV estimator.
    ranked=sorted(range(120),key=lambda i:(-q[i],i))
    bands={20:[i for i in ranked if 20<=odds[i]<50],50:[i for i in ranked if 50<=odds[i]<100],
           100:[i for i in ranked if odds[i]>=100]}
    def fill(ids):
        ids=list(dict.fromkeys(ids))
        return (ids+[i for i in ranked if i not in ids])[:2]
    result={'baseline':ranked[:2]}
    for band in (20,50,100):result[f'band{band}']=fill(bands[band][:2])
    result['mixed20_50']=fill(bands[20][:1]+bands[50][:1])
    result['mixed50_100']=fill(bands[50][:1]+bands[100][:1])
    return result


# Paired retrospective comparisons within a fixed pre-cutoff 100x market band.
# All probability variants share the same frozen X20 distribution.
PAYOUT_RANK_POLICY='independent120-payout-rank-v1'
PAYOUT_RANK_MODES=('base','racer','exhibition','blend_re','blend_bre','rank_agreement')

PAYOUT_RANK_BANDS={'20_50':(20,50),'50_100':(50,100),'100_plus':(100,None)}

def payout_rank_choices(distributions,odds,band=(100,None)):
    lo,hi=band
    pool=[i for i in range(120) if odds[i]>=lo and (hi is None or odds[i]<hi)]
    if len(pool)<2:return None
    rankings={m:sorted(pool,key=lambda i:(-q[i],i)) for m,q in distributions.items()}
    ranks={m:{i:j for j,i in enumerate(v)} for m,v in rankings.items()}
    # Fixed ordinal ensemble, not fitted to realized payouts.
    consensus=sorted(pool,key=lambda i:(sum(ranks[m][i] for m in ('base','racer','exhibition')),-distributions['base'][i],i))
    choices={m:v[:2] for m,v in rankings.items()}
    choices['rank_agreement']=consensus[:2]
    return choices

def payout_rank_evaluate(row,stats,market,cutoff,band=(100,None)):
    distributions=compact_distributions(row,stats)
    baseline=sorted(range(120),key=lambda i:(-distributions['racer'][i],i))[:2]
    choices=payout_rank_choices(distributions,market['quotes'],band) if market else None
    qualified=choices is not None
    if not qualified:choices={m:baseline for m in PAYOUT_RANK_MODES}
    ref=set(row['refunded']);idx=REPLAY_ORD.index(tuple(map(int,row['actual'])))
    results={}
    for mode,ids in choices.items():
        hit=idx in ids;win=row['payout'] if hit else 0
        refund=100*sum(bool(ref.intersection(REPLAY_ORD[i])) for i in ids)
        q=distributions['blend_bre' if mode=='rank_agreement' else mode]
        results[mode]=dict(hit=int(hit),stake=200,paid=win+refund,win=win,refund=refund,
            predicted_mass=sum(q[i] for i in ids),tickets=[''.join(map(str,REPLAY_ORD[i])) for i in ids],
            order_errors=order_error_parts([REPLAY_ORD[i] for i in ids],row['actual']))
    actual_in_band=bool(qualified and market['quotes'][idx]>=band[0] and (band[1] is None or market['quotes'][idx]<band[1]))
    return dict(key=row['key'],day=row['day'],cutoff=cutoff,matched=qualified,refund_race=bool(ref),
        actual_in_band=actual_in_band,results=results)

def payout_rank_summary(out,rows,coverage,band=(100,None),filename='independent120_payout_rank_summary_v1.json'):
    if not rows:return
    def summarize(xs):
        metrics=independent_metrics(xs)
        for mode,m in metrics.items():
            rr=[r['results'][mode] for r in xs]
            m['realized_100x_hits']=sum(x['win']>=10000 for x in rr)
            m['realized_50x_hits']=sum(x['win']>=5000 for x in rr)
            m['realized_20x_hits']=sum(x['win']>=2000 for x in rr)
            m['changed_races_vs_racer']=sum(set(r['results'][mode]['tickets'])!=set(r['results']['racer']['tickets']) for r in xs)
            m['paired_gain']=sum(r['results'][mode]['hit'] and not r['results']['racer']['hit'] for r in xs)
            m['paired_loss']=sum(r['results']['racer']['hit'] and not r['results'][mode]['hit'] for r in xs)
        return metrics
    matched=[r for r in rows if r['matched']]
    days=sorted({r['day'] for r in rows})
    # Chronological loss exposure, with simultaneous cutoff races grouped.
    risk={}
    ordered=sorted(matched,key=lambda r:(r['cutoff'],r['key']))
    for mode in PAYOUT_RANK_MODES:
        cumulative=peak=drawdown=streak=max_streak=0
        for _,group in itertools.groupby(ordered,key=lambda r:r['cutoff']):
            xs=[r['results'][mode] for r in group]
            cumulative+=sum(x['paid']-x['stake'] for x in xs)
            peak=max(peak,cumulative);drawdown=max(drawdown,peak-cumulative)
            if any(x['hit'] for x in xs):streak=0
            else:streak+=1
            max_streak=max(max_streak,streak)
        risk[mode]=dict(max_cutoff_group_drawdown_yen=drawdown,max_consecutive_no_hit_cutoff_groups=max_streak)
    result=dict(policy=PAYOUT_RANK_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        market_band=dict(min_inclusive=band[0],max_exclusive=band[1]),
        test_n=len(rows),qualified_n=len(matched),coverage=coverage,metrics=summarize(rows),matched_metrics=summarize(matched),
        matched_risk=risk,daily_matched={d:summarize([r for r in matched if r['day']==d]) for d in days},
        order_errors={m:order_error_summary(matched,m) for m in PAYOUT_RANK_MODES},
        band_actual_n=sum(r['actual_in_band'] and not r['refund_race'] for r in matched),
        order_errors_given_actual_in_band={m:order_error_summary([r for r in matched if r['actual_in_band']],m) for m in PAYOUT_RANK_MODES},
        limitations=['same frozen X20 source; agreement is among related probability variants, not ordinary independent models',
            'fixed pre-cutoff odds band; all races retained via two-point probability fallback when insufficient valid quotes',
            'short retrospective window; no live picks, no tuning against payout, no claim of stable profit',
            'risk uses equal virtual stakes and cutoff-group chronology; matched subset only'])
    target=out/filename
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)
    return result

def payout_rank_selftest():
    q=[1/120]*120;dist={m:q for m in ('base','racer','exhibition','blend_re','blend_bre')}
    odds=[10.]*120;odds[3]=110;odds[7]=150
    assert all(x==[3,7] for x in payout_rank_choices(dist,odds).values())
    odds[7]=10
    assert payout_rank_choices(dist,odds) is None
    odds[0]=20;odds[1]=49.9;odds[2]=50;odds[4]=99.9;odds[5]=100
    assert all(x==[0,1] for x in payout_rank_choices(dist,odds,(20,50)).values())
    assert all(x==[2,4] for x in payout_rank_choices(dist,odds,(50,100)).values())
    assert all(x==[3,5] for x in payout_rank_choices(dist,odds,(100,None)).values())
    row=dict(day='2026-12-12',key='01-01',q=q,actual='123',payout=1000,refunded=[],boats={})
    a=payout_rank_evaluate(row,{},None,'2026-12-12T10:00:00+09:00')
    assert not a['matched'] and all(x['stake']==200 for x in a['results'].values())


# Retrospective set-level residual calibration; no production use.
SET_RESEARCH_POLICY='independent120-set-calibration-v1'
SET_GROUPS=tuple(itertools.combinations(range(1,7),3))
SET_PAIRS=tuple(itertools.combinations(range(1,7),2))
SET_INDEX={t:tuple(i for i,o in enumerate(REPLAY_ORD) if tuple(sorted(o))==t) for t in SET_GROUPS}
SET_PAIR_INDEX={p:tuple(t for t in SET_GROUPS if set(p)<=set(t)) for p in SET_PAIRS}
SET_MODES=('base','racer','exhibition','triple','pair','pair_features','joint')
def set_features(row,p):
    a,b=(row['boats'].get(str(i),{}) for i in p)
    keys=[]
    for field in ('grade','national3','ex_rank','course'):
        if field in a and field in b:
            keys.append(('feature',field,tuple(sorted((a[field],b[field])))))
    return keys

def set_fit(rows):
    stats={}
    def add(key,o,e):
        x,y,n=stats.get(key,(0.,0.,0))
        stats[key]=(x+o,y+e,n+1)
    for row in rows:
        if row['refunded']:continue
        actual=set(map(int,row['actual']));q=row['q'];venue=row['key'][:2]
        mass={t:sum(q[i] for i in SET_INDEX[t]) for t in SET_GROUPS}
        for t,m in mass.items():
            o=int(set(t)==actual)
            add(('triple',t),o,m);add(('venue_triple',venue,t),o,m)
        for p in SET_PAIRS:
            m=sum(mass[t] for t in SET_PAIR_INDEX[p]);o=int(set(p)<=actual)
            add(('pair',p),o,m);add(('venue_pair',venue,p),o,m)
            for key in set_features(row,p):add(key,o,m)
    return stats

def set_distributions(row,stats,rank_stats):
    q=list(row['q']);venue=row['key'][:2]
    def correction(key,prior):
        o,e,_=stats.get(key,(0.,0.,0))
        return math.log((o+prior)/(e+prior))
    groups={}
    for t in SET_GROUPS:
        triple=(correction(('triple',t),25)+correction(('venue_triple',venue,t),40))/2
        ps=list(itertools.combinations(t,2))
        pair=sum((correction(('pair',p),30)+correction(('venue_pair',venue,p),45))/2 for p in ps)/3
        feature_values=[correction(k,40) for p in ps for k in set_features(row,p)]
        feature=sum(feature_values)/len(feature_values) if feature_values else 0.
        groups[t]=dict(triple=triple,pair=pair,pair_features=feature,joint=(triple+pair+feature)/3)
    dist=dict(base=q,racer=rank_distribution(row,rank_stats,'racer'),exhibition=rank_distribution(row,rank_stats,'exhibition'))
    for mode in ('triple','pair','pair_features','joint'):
        weighted=[v*math.exp(max(-.45,min(.45,groups[tuple(sorted(o))][mode]))) for o,v in zip(REPLAY_ORD,q)]
        total=sum(weighted);dist[mode]=[v/total for v in weighted]
    return dist

def set_research_evaluate(row,dist,market,cutoff,band=None,rank_scores=None,require_market=False):
    pool=list(range(120))
    if band is not None:
        lo,hi=band
        pool=[i for i in pool if market and market['quotes'][i] is not None and market['quotes'][i]>=lo and (hi is None or market['quotes'][i]<hi)]
    qualified=len(pool)>=2 and (not require_market or market is not None)
    actual=tuple(map(int,row['actual']));idx=REPLAY_ORD.index(actual);ref=set(row['refunded'])
    results={};scores={}
    for mode,q in dist.items():
        # Unqualified rows retained on the same unrestricted two-point baseline.
        used=q if qualified else dist['base']
        score=rank_scores.get(mode,used) if qualified and rank_scores else used
        ids=sorted(pool if qualified else range(120),key=lambda i:(-score[i],i))[:2]
        orders=[REPLAY_ORD[i] for i in ids];hit=idx in ids;win=row['payout'] if hit else 0
        refund=100*sum(bool(ref.intersection(t)) for t in orders)
        results[mode]=dict(hit=int(hit),stake=200,paid=win+refund,win=win,refund=refund,
            predicted_mass=sum(used[i] for i in ids),tickets=[''.join(map(str,t)) for t in orders],
            order_errors=order_error_parts(orders,row['actual']))
        actual_mass=sum(q[i] for i in SET_INDEX[tuple(sorted(actual))])
        scores[mode]=dict(set_logloss=-math.log(max(1e-15,actual_mass)),exact_logloss=-math.log(max(1e-15,q[idx])))
    actual_in_band=bool(band is not None and qualified and idx in pool)
    return dict(day=row['day'],key=row['key'],cutoff=cutoff,matched=qualified,refund_race=bool(ref),
        actual_in_band=actual_in_band,results=results,scores=scores)

def set_research_report(out,by_band,coverage,modes=SET_MODES,policy=SET_RESEARCH_POLICY,
        filename='independent120_set_calibration_summary_v1.json',score_keys=('set_logloss','exact_logloss'),limitations=None):
    def summarize(rows):
        metrics=independent_metrics(rows)
        clean=[r for r in rows if not r['refund_race']]
        return dict(n=len(rows),metrics=metrics,order_errors={m:order_error_summary(rows,m) for m in modes},
            probability_scores={m:{k:sum(r['scores'][m][k] for r in clean)/len(clean)
                for k in score_keys} for m in modes} if clean else {})
    reports={}
    for band,rows in by_band.items():
        if not rows:continue
        matched=[r for r in rows if r['matched']]
        actual_band=[r for r in matched if r['actual_in_band']]
        risk={}
        for mode in modes:
            peak=cumulative=dd=streak=max_streak=0
            for _,group in itertools.groupby(sorted(matched,key=lambda r:(r['cutoff'],r['key'])),key=lambda r:r['cutoff']):
                rr=[r['results'][mode] for r in group]
                cumulative+=sum(x['paid']-x['stake'] for x in rr);peak=max(peak,cumulative);dd=max(dd,peak-cumulative)
                streak=0 if any(x['hit'] for x in rr) else streak+1;max_streak=max(streak,max_streak)
            risk[mode]=dict(max_cutoff_group_drawdown_yen=dd,max_consecutive_no_hit_cutoff_groups=max_streak)
        reports[band]=dict(all_races=summarize(rows),qualified=summarize(matched),
            actual_in_band_order_errors={m:order_error_summary(actual_band,m) for m in modes},
            daily_qualified={d:summarize([r for r in matched if r['day']==d]) for d in sorted({r['day'] for r in rows})},
            qualified_risk=risk)
    result=dict(policy=policy,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        axis_used=False,exclusion_used=False,coverage=coverage,bands=reports,
        limitations=limitations or ['fixed shrinkage, prior-day settled training only; no same-day result inputs to probability variants',
            'pair features are category co-occurrence, not individual racer matchup history or causal effects',
            'same frozen X20 source; all modes use two equal virtual points, missing odds retained via common baseline',
            'within-band actual result diagnostics are retrospective only, not a race filter',
            'no production or live forecast changes'])
    target=out/filename
    previous=json.loads(target.read_text()) if target.exists() else {}
    if previous!=result:write(target,result)

def set_research_selftest():
    row=dict(day='2026-12-12',key='01-01',q=[1/120]*120,actual='123',payout=800,refunded=[],boats={})
    assert len(SET_INDEX)==20 and all(len(ids)==6 for ids in SET_INDEX.values())
    assert all(len(ts)==4 for ts in SET_PAIR_INDEX.values())
    stats=set_fit([row])
    d=set_distributions(row,stats,{})
    assert set(d)==set(SET_MODES)
    assert all(abs(sum(q)-1)<1e-9 for q in d.values())
    assert d==set_distributions(dict(row,actual='654',payout=9999),stats,{})
    x=set_research_evaluate(row,d,None,'2026-12-12T10:00:00+09:00',(100,None))
    assert not x['matched'] and all(v['stake']==200 for v in x['results'].values())


# Conditional-order retrospective calibration. Training uses realized prefixes
# only on already-settled prior days; inference enumerates every possible prefix.
COND_POLICY='independent120-conditional-order-v1'
COND_MODES=('base','racer','triple','second','third','both','triple_both')
COND_FIRST={a:tuple(i for i,t in enumerate(REPLAY_ORD) if t[0]==a) for a in range(1,7)}
COND_PAIR={(a,b):tuple(i for i in COND_FIRST[a] if REPLAY_ORD[i][1]==b)
           for a in range(1,7) for b in range(1,7) if a!=b}

def cond_keys(row,prefix,lane):
    stage=len(prefix)+1;venue=row['key'][:2]
    keys=[((stage,'prefix',prefix,lane),25),((stage,'venue',venue,prefix,lane),40)]
    if stage==3:
        keys.extend([((stage,'first',prefix[0],lane),25),((stage,'second',prefix[1],lane),25)])
    candidate=row['boats'].get(str(lane),{})
    for j,leader in enumerate(prefix):
        other=row['boats'].get(str(leader),{})
        for field in ('grade','national3','ex_rank','course'):
            if field in candidate and field in other:
                keys.append(((stage,'feature',j,field,other[field],candidate[field]),40))
    return keys

def cond_fit(rows):
    stats={}
    def add(key,observed,expected):
        o,e,n=stats.get(key,(0.,0.,0))
        stats[key]=(o+observed,e+expected,n+1)
    for row in rows:
        if row['refunded']:continue
        q=row['q'];actual=tuple(map(int,row['actual']))
        for length in (1,2):
            prefix=actual[:length]
            ids=COND_FIRST[prefix[0]] if length==1 else COND_PAIR[prefix]
            total=sum(q[i] for i in ids)
            if total<=0:continue
            for lane in range(1,7):
                if lane in prefix:continue
                expected=sum(q[i] for i in ids if REPLAY_ORD[i][length]==lane)/total
                observed=int(lane==actual[length])
                for key,_ in cond_keys(row,prefix,lane):add(key,observed,expected)
    return stats

def cond_distribution(row,stats,q,second=True,third=True):
    def factor(prefix,lane):
        terms=[]
        for key,prior in cond_keys(row,prefix,lane):
            o,e,_=stats.get(key,(0.,0.,0))
            terms.append(math.log((o+prior)/(e+prior)))
        return math.exp(max(-.5,min(.5,sum(terms)/len(terms)))) if terms else 1.
    out=[0.]*120
    for a,first_ids in COND_FIRST.items():
        first_mass=sum(q[i] for i in first_ids)
        if first_mass<=0:continue
        pairs={b:COND_PAIR[a,b] for b in range(1,7) if b!=a}
        raw={b:sum(q[i] for i in ids) for b,ids in pairs.items()}
        weighted={b:m*(factor((a,),b) if second else 1.) for b,m in raw.items()}
        second_total=sum(weighted.values())
        for b,ids in pairs.items():
            if raw[b]<=0:continue
            third_weights=[q[i]*(factor((a,b),REPLAY_ORD[i][2]) if third else 1.) for i in ids]
            third_total=sum(third_weights)
            prefix_mass=first_mass*weighted[b]/second_total
            for i,w in zip(ids,third_weights):out[i]=prefix_mass*w/third_total
    return out

def cond_distributions(row,stats,existing):
    q=existing['base']
    return dict(base=q,racer=existing['racer'],triple=existing['triple'],
        second=cond_distribution(row,stats,q,second=True,third=False),
        third=cond_distribution(row,stats,q,second=False,third=True),
        both=cond_distribution(row,stats,q),
        triple_both=cond_distribution(row,stats,existing['triple']))

def cond_evaluate(row,dist,market,cutoff,band=None):
    x=set_research_evaluate(row,dist,market,cutoff,band)
    actual=tuple(map(int,row['actual']));idx=REPLAY_ORD.index(actual)
    for mode,q in dist.items():
        first=sum(q[i] for i in COND_FIRST[actual[0]])
        pair=sum(q[i] for i in COND_PAIR[actual[:2]])
        safe=lambda v:-math.log(max(1e-15,v))
        x['scores'][mode].update(first_logloss=safe(first),
            second_given_first_logloss=safe(pair/first if first>0 else 0.),
            third_given_first_two_logloss=safe(q[idx]/pair if pair>0 else 0.))
    return x

def cond_selftest():
    row=dict(day='2026-12-12',key='01-01',q=[1/120]*120,actual='123',payout=800,refunded=[],boats={})
    stats=cond_fit([row])
    q=cond_distribution(row,stats,row['q'])
    assert abs(sum(q)-1)<1e-9
    for a,ids in COND_FIRST.items():assert abs(sum(q[i] for i in ids)-1/6)<1e-9
    third=cond_distribution(row,stats,row['q'],second=False,third=True)
    for p,ids in COND_PAIR.items():assert abs(sum(third[i] for i in ids)-1/30)<1e-9
    assert q==cond_distribution(dict(row,actual='654',payout=9999),stats,row['q'])
    assert all(abs(a-b)<1e-12 for a,b in zip(row['q'],cond_distribution(row,{},row['q'])))
    d=cond_distributions(row,stats,set_distributions(row,set_fit([row]),{}))
    x=cond_evaluate(row,d,None,'2026-12-12T10:00:00+09:00')
    assert set(x['results'])==set(COND_MODES)
    for m,v in x['scores'].items():
        assert abs(v['exact_logloss']-sum(v[k] for k in ('first_logloss','second_given_first_logloss','third_given_first_two_logloss')))<1e-9


# Predeclared prospective holdout report. The December 12-13 exploratory
# results are never counted in the holdout. No live or production selection.
HOLDOUT_POLICY='independent120-holdout-20261214-v1'
HOLDOUT_START='2026-12-14'
HOLDOUT_MIN_DAYS=7
HOLDOUT_MIN_N=1000

def holdout_summary(out,conditional,set_rows,coverage,compact_rows):
    compact_index={(r['day'],r['key']):r for r in compact_rows}
    if len(compact_index)!=len(compact_rows):raise ValueError('duplicate compact holdout race')
    def merge(band,mode_map):
        secondary={(r['day'],r['key']):r for r in set_rows[band] if r['day']>=HOLDOUT_START}
        merged=[]
        for r in conditional[band]:
            if r['day']<HOLDOUT_START:continue
            other=secondary.get((r['day'],r['key']))
            if other is None or r['matched']!=other['matched']:raise ValueError('holdout alignment mismatch')
            results={}
            for label,(source,mode) in mode_map.items():
                source_row=r if source=='conditional' else other if source=='set' else compact_index[(r['day'],r['key'])]
                results[label]=source_row['results'][mode]
            merged.append(dict(day=r['day'],key=r['key'],cutoff=r['cutoff'],matched=r['matched'],
                refund_race=r['refund_race'],results=results))
        return merged
    def compare(rows,challenger,reference):
        if not rows:return {}
        gain=sum(r['results'][challenger]['hit'] and not r['results'][reference]['hit'] for r in rows)
        loss=sum(r['results'][reference]['hit'] and not r['results'][challenger]['hit'] for r in rows)
        # Paired exact binomial test (descriptive; ignores dependence across races).
        n=gain+loss
        p=min(1.,2*sum(math.comb(n,k)/2**n for k in range(min(gain,loss)+1))) if n else 1.
        metrics=independent_metrics(rows)
        return dict(n=len(rows),gain=gain,loss=loss,paired_hit_p_value=p,
            roi_difference_pct=metrics[challenger]['roi']-metrics[reference]['roi'],
            profit_difference_yen=metrics[challenger]['profit']-metrics[reference]['profit'])
    def summarize(rows,reference):
        metrics=independent_metrics(rows) if rows else {}
        days=sorted({r['day'] for r in rows})
        return dict(n=len(rows),days=days,metrics=metrics,
            comparisons={k:compare(rows,k,reference) for k in metrics if k!=reference},
            daily={d:independent_metrics([r for r in rows if r['day']==d]) for d in days},
            sample_floor_met=len(days)>=HOLDOUT_MIN_DAYS and len(rows)>=HOLDOUT_MIN_N)
    normal=merge('normal',{'base':('conditional','base'),'racer':('conditional','racer'),'triple':('conditional','triple')})
    variable=merge('normal',{'racer_fixed2':('conditional','racer'),'triple_fixed2':('conditional','triple'),
        'racer_ratio65':('compact','racer_ratio65'),'racer_consensus':('compact','racer_consensus')})
    mid=merge('20_50',{'base':('conditional','base'),'exhibition':('set','exhibition'),'triple_both':('conditional','triple_both')})
    high=[r for r in mid if r['matched']]
    large=merge('50_100',{'base':('conditional','base'),'racer':('conditional','racer'),'both':('conditional','both')})
    longshot=merge('100_plus',{'base':('conditional','base'),'racer':('conditional','racer'),
        'second':('conditional','second'),'both':('conditional','both')})
    def band_report(rows,reference):
        matched=[r for r in rows if r['matched']]
        return dict(objective='hit_pct',reference=reference,qualified=summarize(matched,reference),
            all_races=summarize(rows,reference),missing=len(rows)-len(matched))
    result=dict(policy=HOLDOUT_POLICY,research_only=True,virtual_only=True,production_eligible=False,
        holdout_start=HOLDOUT_START,exploration_end='2026-12-13',minimum_sample=dict(days=HOLDOUT_MIN_DAYS,races=HOLDOUT_MIN_N),
        normal=dict(objective='roi',reference='racer',challenger='triple',**summarize(normal,'racer')),
        mid=dict(objective='hit_pct',reference='exhibition',challenger='triple_both',
            qualified=summarize(high,'exhibition'),all_races=summarize(mid,'exhibition'),missing=len(mid)-len(high)),
        variable=dict(objective='roi',reference='racer_fixed2',**summarize(variable,'racer_fixed2')),
        large=band_report(large,'base'),longshot=band_report(longshot,'base'),
        coverage=[c for c in coverage if c['date']>=HOLDOUT_START],
        limitations=['fixed candidates, no use of exploratory dates in holdout totals',
            'prior-day expanding training remains unchanged; no same-day labels',
            'sample floor is necessary for review, not sufficient evidence for adoption',
            'paired hit test is descriptive; races may be dependent; no production or live forecast changes',
            'variable-point ROI uses actual virtual stake; payout-band accuracy compared only on common qualified races',
            'large and longshot comparisons are fixed before holdout starts; no automatic adoption'])
    target=out/'independent120_holdout_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)


# Fixed normal-band market study. All policies are retrospective virtual
# comparisons, not wagering instructions, and are kept out of live predictions.
NORMAL_MARKET_POLICY='independent120-normal-market-v2'
NORMAL_MARKET_MODES=('base','racer','triple','market_only','market_blend25','market_blend50',
    'market_blend75','model_market_rank','model_quote_product',
    'triple_market05','triple_market10','triple_market15','triple_market20',
    'racer_market05','racer_market10','racer_market15','racer_market20')
def normal_market_inputs(distribution,market):
    base=distribution['base'];model=distribution['triple']
    dist={k:distribution[k] for k in ('base','racer','triple')}
    scores={}
    if market is None:
        for k in NORMAL_MARKET_MODES[3:]:dist[k]=base
        return dist,scores
    quotes=market['quotes']
    if len(quotes)!=120 or not all(math.isfinite(v) and v>0 for v in quotes):
        raise ValueError('normal market requires verified complete quotes')
    inv=[1/v for v in quotes];total=sum(inv);implied=[v/total for v in inv]
    dist['market_only']=implied
    for name,w in (('market_blend25',.25),('market_blend50',.5),('market_blend75',.75)):
        dist[name]=[(1-w)*p+w*m for p,m in zip(model,implied)]
    # Predeclared small-weight calibration comparisons, no outcome-based per-race selection.
    for source in ('triple','racer'):
        for pct in (5,10,15,20):
            w=pct/100
            dist[f'{source}_market{pct:02}']=[(1-w)*p+w*m for p,m in zip(distribution[source],implied)]
    dist['model_market_rank']=dist['market_blend50']
    dist['model_quote_product']=model
    scores['model_market_rank']=[p*math.sqrt(o) for p,o in zip(dist['model_market_rank'],quotes)]
    scores['model_quote_product']=[p*o for p,o in zip(model,quotes)]
    return dist,scores

def normal_market_evaluate(row,distribution,market,cutoff):
    dist,scores=normal_market_inputs(distribution,market)
    return set_research_evaluate(row,dist,market,cutoff,rank_scores=scores,require_market=True)

def normal_market_selftest():
    row=dict(day='2026-12-12',key='01-01',q=[1/120]*120,actual='123',payout=800,refunded=[],boats={})
    existing=set_distributions(row,{}, {})
    quotes=[10.]*120;quotes[119]=50.
    market=dict(quotes=quotes)
    d,s=normal_market_inputs(existing,market)
    assert set(d)==set(NORMAL_MARKET_MODES)
    assert all(abs(sum(q)-1)<1e-9 for q in d.values())
    x=normal_market_evaluate(row,existing,market,'2026-12-12T10:00:00+09:00')
    assert x['matched'] and all(v['stake']==200 for v in x['results'].values())
    y=normal_market_evaluate(row,existing,None,'2026-12-12T10:00:00+09:00')
    assert not y['matched'] and len({tuple(v['tickets']) for v in y['results'].values()})==1
    z=normal_market_evaluate(dict(row,actual='654',payout=9999),existing,market,'2026-12-12T10:00:00+09:00')
    assert all(x['results'][k]['tickets']==z['results'][k]['tickets'] for k in NORMAL_MARKET_MODES)


# Statistical evidence audit, no new selections. Resample calendar-day
# blocks, preserving within-day race dependence and stake weighting.
STABILITY_POLICY='independent120-stability-audit-v1'
STABILITY_MIN_DAYS=30
STABILITY_MIN_RACES=5000
def stability_audit(out,groups,coverage):
    import random
    def summarize(rows):
        metrics=independent_metrics(rows) if rows else {}
        days=sorted({r['day'] for r in rows})
        by_day={d:[r for r in rows if r['day']==d] for d in days}
        monthly={m:independent_metrics([r for r in rows if r['day'][:7]==m]) for m in sorted({d[:7] for d in days})}
        weekly={w:independent_metrics([r for r in rows if datetime.date.fromisoformat(r['day']).isocalendar()[:2]==w])
            for w in sorted({datetime.date.fromisoformat(d).isocalendar()[:2] for d in days})}
        venue={v:independent_metrics([r for r in rows if r['key'][:2]==v]) for v in sorted({r['key'][:2] for r in rows})}
        # Identical block draws for every mode, deterministic reproducibility.
        rng=random.Random(20261213)
        draws=[[rng.randrange(len(days)) for _ in days] for _ in range(1000)] if len(days)>=7 else []
        evidence={}
        for mode,m in metrics.items():
            totals=[(sum(r['results'][mode]['stake'] for r in by_day[d]),sum(r['results'][mode]['paid'] for r in by_day[d])) for d in days]
            samples=sorted(100*sum(totals[i][1] for i in draw)/sum(totals[i][0] for i in draw) for draw in draws)
            ci=[samples[24],samples[974]] if samples else None
            floor=len(days)>=STABILITY_MIN_DAYS and len(rows)>=STABILITY_MIN_RACES
            evidence[mode]=dict(roi_day_block_95_pct=ci,positive_day_n=sum(p>s for s,p in totals),
                positive_week_n=sum(x[mode]['profit']>0 for x in weekly.values()),
                daily_roi_min=min(100*p/s for s,p in totals),daily_roi_max=max(100*p/s for s,p in totals),
                sample_floor_met=floor,lower_bound_above_100=bool(ci and ci[0]>100),
                sufficient_for_review=bool(floor and ci and ci[0]>100 and m['roi_without_top3_payouts']>100),
                milestones={str(n):len(rows)>=n for n in (1000,5000,10000)})
        return dict(n=len(rows),days=len(days),first_day=days[0] if days else None,last_day=days[-1] if days else None,
            metrics=metrics,evidence=evidence,monthly=monthly,weekly={f'{y}-W{w:02}':v for (y,w),v in weekly.items()},venue=venue)
    result=dict(policy=STABILITY_POLICY,research_only=True,virtual_only=True,production_eligible=False,
        coverage=coverage,review_floor=dict(days=STABILITY_MIN_DAYS,races=STABILITY_MIN_RACES),
        groups={name:dict(exploratory=summarize(rows),holdout=summarize([r for r in rows if r['day']>=HOLDOUT_START]))
            for name,rows in groups.items()},
        limitations=['1000 deterministic day-block bootstrap draws; approximate pointwise intervals, not multiplicity adjusted',
            'fewer than seven observed days: no interval reported; 30 days and 5000 races are a review floor, not proof',
            'calendar days may still be dependent, incomplete days retained, coverage reported separately',
            'all modes already explored before holdout; no automatic selection or live changes',
            'November replay not yet compatible with these frozen full-120 inputs; never backfill missing odds with final odds'])
    target=out/'independent120_stability_audit_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def stability_selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        rows=[dict(day=f'2026-12-{i:02}',key='01-01',results={'base':dict(stake=200,paid=200,win=200,refund=0,hit=1,predicted_mass=.2)}) for i in range(14,21)]
        stability_audit(out,{'sample':rows},[])
        x=json.loads((out/'independent120_stability_audit_v1.json').read_text())
        e=x['groups']['sample']['holdout']['evidence']['base']
        assert e['roi_day_block_95_pct']==[100.,100.] and not e['sufficient_for_review']
        stability_audit(out,{'empty':[]},[])
        assert json.loads((out/'independent120_stability_audit_v1.json').read_text())['groups']['empty']['holdout']['n']==0


# Flexible coverage audit. Partial observations are not a full market distribution;
# retain unknowns as None, and never normalize partial odds or substitute final odds.
FLEX_COVERAGE_POLICY='independent120-flexible-coverage-v1'
def flexible_market_quality(market):
    if market is None:return 'no_verified_odds'
    known=sum(v is not None for v in market['quotes'])
    return 'complete120' if known==120 else 'partial' if known else 'no_verified_odds'

def flexible_coverage_report(out,rows,coverage):
    def summarize(rs):
        metrics=independent_metrics(rs) if rs else {}
        return dict(n=len(rs),metrics=metrics,
            observed_quote_cells=sum(r['known_quotes'] for r in rs),
            total_possible_quote_cells=120*len(rs),
            both_baseline_quotes_known_n=sum(r['baseline_quotes_known']==2 for r in rs),
            feature_missing_n=sum(not r['features_available'] for r in rs),
            daily={d:len([r for r in rs if r['day']==d]) for d in sorted({r['day'] for r in rs})})
    quality=('complete120','partial','no_verified_odds')
    result=dict(policy=FLEX_COVERAGE_POLICY,research_only=True,virtual_only=True,production_eligible=False,
        coverage=coverage,all_races=summarize(rows),by_quality={q:summarize([r for r in rows if r['quality']==q]) for q in quality},
        holdout_by_quality={q:summarize([r for r in rows if r['quality']==q and r['day']>=HOLDOUT_START]) for q in quality},
        limitations=['all settled saved full-120 forecasts retained, even without observed odds or optional features',
            'partial official timestamped quotes used only for coverage diagnostics, no unknown odds imputed',
            'complete/partial/missing quality strata are observational, not comparable randomized groups',
            'relative-label historical sources require separate replay and are not counted as verified timestamps',
            'no November full-120 reconstruction, no live or production changes'])
    target=out/'independent120_flexible_coverage_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def flexible_coverage_selftest():
    assert flexible_market_quality(None)=='no_verified_odds'
    assert flexible_market_quality({'quotes':[None]*119+[8.]})=='partial'
    assert flexible_market_quality({'quotes':[8.]*120})=='complete120'
    row=dict(day='2026-12-12',key='01-01',q=[1/120]*120,actual='123',payout=800,refunded=[],boats={})
    existing=set_distributions(row,{}, {})
    p={'quotes':[25.,30.]+[None]*118}
    x=set_research_evaluate(row,existing,p,'2026-12-12T10:00:00+09:00',(20,50))
    assert x['matched']
    y=set_research_evaluate(row,existing,{'quotes':[25.]+[None]*119},'2026-12-12T10:00:00+09:00',(20,50))
    assert not y['matched']


# Diagnose predictive probability quality against the observed market proxy.
# No ticket selection, odds-derived target, or production modification.
MARKET_CALIBRATION_POLICY='independent120-market-calibration-v1'
MARKET_CALIBRATION_MODES=('base','racer','triple','exhibition','triple_both','market_proxy')
def market_calibration_row(row,distribution,conditional,market):
    if not market or row['refunded']:return None
    quotes=market['quotes']
    if len(quotes)!=120 or any(v is None or not math.isfinite(v) or v<=0 for v in quotes):return None
    inv=[1/v for v in quotes];total=sum(inv);proxy=[v/total for v in inv]
    probs={m:distribution[m] for m in MARKET_CALIBRATION_MODES[:4]}
    probs['triple_both']=conditional['triple_both'];probs['market_proxy']=proxy
    idx=REPLAY_ORD.index(tuple(map(int,row['actual'])))
    actual_odds=quotes[idx]
    band='under20' if actual_odds<20 else '20_50' if actual_odds<50 else '50_100' if actual_odds<100 else '100_plus'
    actual_set=tuple(sorted(REPLAY_ORD[idx]))
    scores={}
    for mode,q in probs.items():
        rank=1+sum(v>q[idx] for v in q)
        scores[mode]=dict(order_logloss=-math.log(max(1e-15,q[idx])),
            order_brier=sum((v-int(i==idx))**2 for i,v in enumerate(q)),
            set_logloss=-math.log(max(1e-15,sum(q[i] for i in SET_INDEX[actual_set]))),
            actual_rank=rank)
    return dict(day=row['day'],key=row['key'],actual_band=band,scores=scores)

def paired_market_day_evidence(rows):
    import random
    days=sorted({r['day'] for r in rows})
    by_day={d:[r for r in rows if r['day']==d] for d in days}
    rng=random.Random(20261214)
    draws=[[rng.randrange(len(days)) for _ in days] for _ in range(1000)] if len(days)>=7 else []
    counts=[len(by_day[d]) for d in days]
    result={}
    for mode in MARKET_CALIBRATION_MODES:
        if mode=='market_proxy':continue
        metrics={}
        for score in ('order_logloss','set_logloss','order_brier'):
            deltas=[sum(r['scores'][mode][score]-r['scores']['market_proxy'][score] for r in by_day[d]) for d in days]
            samples=sorted(sum(deltas[i] for i in draw)/sum(counts[i] for i in draw) for draw in draws)
            ci=[samples[24],samples[974]] if samples else None
            metrics[score]=dict(delta=sum(deltas)/len(rows) if rows else None,
                day_block_ci95=ci,days_better=sum(x<0 for x in deltas),
                interval_below_zero=bool(ci and ci[1]<0))
        result[mode]=metrics
    return dict(n=len(rows),days=len(days),minimum_days_for_interval=7,
        review_floor_met=len(days)>=STABILITY_MIN_DAYS and len(rows)>=STABILITY_MIN_RACES,
        metrics=result,interpretation='negative paired difference favors model for this probability score only')

def market_calibration_report(out,rows,coverage):
    def summarize(rs):
        if not rs:return dict(n=0)
        by_day={d:[r for r in rs if r['day']==d] for d in sorted({r['day'] for r in rs})}
        metric={}
        for m in MARKET_CALIBRATION_MODES:
            a={k:sum(r['scores'][m][k] for r in rs)/len(rs) for k in rs[0]['scores'][m]}
            a['order_logloss_delta_vs_market']=a['order_logloss']-sum(r['scores']['market_proxy']['order_logloss'] for r in rs)/len(rs)
            a['days_better_than_market']=sum(sum(r['scores'][m]['order_logloss']-r['scores']['market_proxy']['order_logloss'] for r in d)<0 for d in by_day.values())
            metric[m]=a
        return dict(n=len(rs),days=len(by_day),metrics=metric)
    def cohort(rs):
        return dict(overall=summarize(rs),
            actual_preclose_odds_band={b:summarize([r for r in rs if r['actual_band']==b]) for b in ('under20','20_50','50_100','100_plus')},
            monthly={m:summarize([r for r in rs if r['day'][:7]==m]) for m in sorted({r['day'][:7] for r in rs})},
            venue={v:summarize([r for r in rs if r['key'][:2]==v]) for v in sorted({r['key'][:2] for r in rs})})
    result=dict(policy=MARKET_CALIBRATION_POLICY,research_only=True,production_eligible=False,
        coverage=coverage,all_available=cohort(rows),holdout=cohort([r for r in rows if r['day']>=HOLDOUT_START]),
        paired_day_evidence=dict(all_available=paired_market_day_evidence(rows),
            holdout=paired_market_day_evidence([r for r in rows if r['day']>=HOLDOUT_START])),
        limitations=['complete verified preclose quotes only; missing odds remain included in separate coverage audit',
            'inverse odds normalized as a proxy, not true market probabilities',
            'actual-outcome quote bands are post-outcome diagnostics, not pre-race selection rules',
            'logloss and Brier are probability scores, not evidence of profitable wagering',
            'paired day-block bootstrap intervals are approximate pointwise intervals, not adjusted for multiple models; no interval before seven days',
            'outcome-band diagnostics are conditional on the realized outcome and cannot establish prospective market superiority',
            'no ticket selection, no new ROI calculation, no production changes'])
    target=out/'independent120_market_calibration_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)

def market_calibration_selftest():
    row=dict(day='2026-12-12',key='01-01',q=[1/120]*120,actual='123',payout=800,refunded=[],boats={})
    d=set_distributions(row,{}, {});c=cond_distributions(row,{},d)
    x=market_calibration_row(row,d,c,{'quotes':[10.]*120})
    assert x['actual_band']=='under20'
    assert abs(x['scores']['market_proxy']['order_logloss']-math.log(120))<1e-9
    assert market_calibration_row(row,d,c,{'quotes':[None]+[10.]*119}) is None
    assert market_calibration_row(dict(row,refunded=[6]),d,c,{'quotes':[10.]*120}) is None
    assert paired_market_day_evidence([])['n']==0
    assert paired_market_day_evidence([x])['metrics']['base']['order_logloss']['day_block_ci95'] is None
    repeat=[dict(x,day=f'2026-12-{i:02}') for i in range(1,8)]
    ci=paired_market_day_evidence(repeat)['metrics']['base']['order_logloss']['day_block_ci95']
    assert ci is not None and max(abs(v) for v in ci)<1e-9

def payout_exposure_report(out,live,forecasts):
    reports=[]
    for path in sorted(out.glob('20??-??-??/independent120_rank_source_v1.json')):
        d=json.loads(path.read_text())
        if d.get('policy')==RANK_POLICY and d.get('date')==path.parent.name:reports.append(d)
    if len(reports)<4:return
    rows=[dict(r,day=d['date']) for d in reports for r in d['races']]
    days=[d['date'] for d in reports]
    tests=[];coverage=[];rank_tests={name:[] for name in PAYOUT_RANK_BANDS};set_tests={name:[] for name in ('normal',*PAYOUT_RANK_BANDS)};cond_tests={name:[] for name in set_tests};holdout_compact=[];normal_market_tests=[];flex_rows=[];market_calibration_rows=[]
    for day in days[3:]:
        current=[r for r in rows if r['day']==day]
        midnight=stamp(day+'T00:00:00+09:00')
        earlier=[r for r in rows if r['day']<day and stamp(r['result_at'])<midnight]
        stats=rank_fit(earlier)
        set_stats=set_fit(earlier)
        cond_stats=cond_fit(earlier)
        latest,_=get(forecasts,f'{day}/x20_latest.json')
        meta={r['key']:r for r in (latest or {}).get('races',[]) if r.get('status')=='saved'}
        target=out/day/'independent120_market_cache_v1.json'
        previous=json.loads(target.read_text()) if target.exists() else {}
        cache=previous.get('races',{}) if previous.get('policy')==PAYOUT_STUDY_POLICY else {}
        next_cache=dict(cache);matched=0
        flex_target=out/day/'independent120_partial_market_cache_v1.json'
        flex_prev=json.loads(flex_target.read_text()) if flex_target.exists() else {}
        flex_cache=dict(flex_prev.get('races',{})) if flex_prev.get('policy')==FLEX_COVERAGE_POLICY else {}
        for row in current:
            key=row['key'];p=meta.get(key);market=None
            if p:
                cut=stamp(p['cutoff']);at=stamp(p['calculated_at'])
                old=cache.get(key,{})
                if old.get('prediction_sha256')==row['prediction_sha256'] and old.get('cutoff')==p['cutoff'] and old.get('forecast_at')==p['calculated_at']:
                    market=old.get('market')
                else:
                    market=payout_market(live,day,key,cut,at)
                    next_cache[key]=dict(prediction_sha256=row['prediction_sha256'],cutoff=p['cutoff'],forecast_at=p['calculated_at'],market=market)
            matched+=bool(market)
            distribution=set_distributions(row,set_stats,stats)
            cutoff=p['cutoff'] if p else day
            observed=market
            if observed is None and p:
                identity=[row['prediction_sha256'],p['cutoff'],p['calculated_at']]
                old_flex=flex_cache.get(key,{})
                if old_flex.get('identity')==identity:
                    observed=old_flex.get('market')
                else:
                    observed=payout_market(live,day,key,cut,at,allow_partial=True)
                    flex_cache[key]=dict(identity=identity,market=observed)
            audit=set_research_evaluate(row,{k:distribution[k] for k in ('base','racer','triple')},None,cutoff)
            quotes=observed['quotes'] if observed else [None]*120
            ids=[REPLAY_ORD.index(tuple(map(int,t))) for t in audit['results']['racer']['tickets']]
            flex_rows.append(dict(audit,quality=flexible_market_quality(observed),known_quotes=sum(v is not None for v in quotes),
                baseline_quotes_known=sum(quotes[i] is not None for i in ids),features_available=bool(row.get('boats'))))
            conditional=cond_distributions(row,cond_stats,distribution)
            calibration=market_calibration_row(row,distribution,conditional,market)
            if calibration is not None:market_calibration_rows.append(calibration)
            normal_market_tests.append(normal_market_evaluate(row,distribution,market,cutoff))
            set_tests['normal'].append(set_research_evaluate(row,distribution,market,cutoff))
            cond_tests['normal'].append(cond_evaluate(row,conditional,market,cutoff))
            if day>=HOLDOUT_START:
                holdout_compact.append(dict(compact_evaluate(row,stats),day=day))
            for band_name,band in PAYOUT_RANK_BANDS.items():
                set_tests[band_name].append(set_research_evaluate(row,distribution,market,cutoff,band))
                cond_tests[band_name].append(cond_evaluate(row,conditional,market,cutoff,band))
                rank_tests[band_name].append(payout_rank_evaluate(row,stats,market,p['cutoff'] if p else day,band))
            q=rank_distribution(row,stats,'racer')
            idx=REPLAY_ORD.index(tuple(map(int,row['actual'])));ref=set(row['refunded'])
            baseline=sorted(range(120),key=lambda i:(-q[i],i))[:2]
            choices=payout_exposure_choices(q,market['quotes']) if market else {m:baseline for m in PAYOUT_STUDY_MODES}
            results={}
            for mode,ids in choices.items():
                hit=idx in ids;win=row['payout'] if hit else 0
                refund=100*sum(bool(ref.intersection(REPLAY_ORD[i])) for i in ids)
                quotes=[market['quotes'][i] for i in ids] if market else []
                results[mode]=dict(hit=int(hit),stake=200,paid=win+refund,win=win,refund=refund,
                    predicted_mass=sum(q[i] for i in ids),market_odds=quotes,
                    tickets=[''.join(map(str,REPLAY_ORD[i])) for i in ids])
            tests.append(dict(day=day,key=key,matched=bool(market),refund_race=bool(ref),results=results))
        cache_report=dict(policy=PAYOUT_STUDY_POLICY,races=next_cache)
        if cache_report!=previous:write(target,cache_report)
        flex_report=dict(policy=FLEX_COVERAGE_POLICY,races=flex_cache)
        if flex_report!=flex_prev:write(flex_target,flex_report)
        coverage.append(dict(date=day,n=len(current),market_matched=matched,market_missing=len(current)-matched,training_n=len(earlier)))
    if not tests:return
    def summarize(xs):
        m=independent_metrics(xs)
        for mode,v in m.items():
            rs=[r['results'][mode] for r in xs]
            quotes=[o for r in rs for o in r['market_odds']]
            v.update(realized_20x_hits=sum(r['win']>=2000 for r in rs),
                realized_50x_hits=sum(r['win']>=5000 for r in rs),
                realized_100x_hits=sum(r['win']>=10000 for r in rs),
                market_odds_ge50_tickets=sum(o>=50 for o in quotes),
                market_odds_ge100_tickets=sum(o>=100 for o in quotes),
                quoted_tickets=len(quotes))
        return m
    result=dict(policy=PAYOUT_STUDY_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        test_n=len(tests),coverage=coverage,metrics=summarize(tests),matched_metrics=summarize([r for r in tests if r['matched']]),
        daily={day:summarize([r for r in tests if r['day']==day]) for day in days[3:]},
        limitations=['two equal virtual points for every evaluated race; missing market or empty band falls back to probability ranking',
            'source must be published and fetched at least nine minutes before cutoff; no final odds used for selection',
            'payout buckets are observed settlement outcomes, not future probabilities',
            'same frozen X20 racer-corrected distribution; exploratory retrospective only; no live use'])
    target=out/'independent120_payout_exposure_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)
    band_results={}
    for band_name,band in PAYOUT_RANK_BANDS.items():
        rows=rank_tests[band_name]
        band_coverage=[dict(c,qualified_n=sum(r['matched'] and r['day']==c['date'] for r in rows)) for c in coverage]
        filename='independent120_payout_rank_summary_v1.json' if band_name=='100_plus' else f'independent120_payout_rank_{band_name}_v1.json'
        band_results[band_name]=payout_rank_summary(out,rows,band_coverage,band,filename)
    band_report=dict(policy='independent120-payout-bands-v1',research_only=True,retrospective=True,virtual_only=True,
        production_eligible=False,comparison='within each band on identical qualified races',bands=band_results)
    target=out/'independent120_payout_bands_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if band_report!=previous:write(target,band_report)
    set_research_report(out,set_tests,coverage)
    set_research_report(out,cond_tests,coverage,modes=COND_MODES,policy=COND_POLICY,
        filename='independent120_conditional_order_summary_v1.json',
        score_keys=('set_logloss','exact_logloss','first_logloss','second_given_first_logloss','third_given_first_two_logloss'),
        limitations=['prior-day settled training, observed prefixes used only for training or diagnostic scoring',
            'inference enumerates all possible prefixes; conditional correction preserves first-place mass of input distribution',
            'triple_both uses set-corrected input; related frozen X20 variants, fixed shrinkage',
            'two equal virtual points, same-band matched comparisons, missing odds use common unrestricted baseline',
            'no production or live forecast changes'])
    holdout_summary(out,cond_tests,set_tests,coverage,holdout_compact)
    set_research_report(out,{'all_available':normal_market_tests,
        'holdout_from_dec14':[r for r in normal_market_tests if r['day']>=HOLDOUT_START]},coverage,
        modes=NORMAL_MARKET_MODES,policy=NORMAL_MARKET_POLICY,filename='independent120_normal_market_summary_v2.json',
        limitations=['fixed research variants on the same two-point virtual stakes; no race filtering',
            'verified predecision full 120 market only; missing quotes use common baseline and are reported separately',
            'normalized inverse quotes are a market proxy, not calibrated true probabilities',
            'quote-product ranking uses observed predecision odds, not settlement odds or guaranteed expected return',
            'December 14 onward is a separate fixed-policy holdout; historical November inputs not yet verified',
            'small blend weights are predeclared and compared to each unblended source; no automatic adoption',
            'no live or production forecast changes'])
    flexible_coverage_report(out,flex_rows,coverage)
    market_calibration_report(out,market_calibration_rows,coverage)
    stability_audit(out,{'normal_all':cond_tests['normal'],
        'normal_market_matched':[r for r in normal_market_tests if r['matched']],
        'mid_matched':[r for r in cond_tests['20_50'] if r['matched']],
        'large_matched':[r for r in cond_tests['50_100'] if r['matched']],
        'longshot_matched':[r for r in cond_tests['100_plus'] if r['matched']]},coverage)

def payout_exposure_selftest():
    q=[1/120]*120;odds=[10.]*120
    odds[1]=25;odds[2]=35;odds[3]=55;odds[4]=70;odds[5]=110;odds[6]=150
    c=payout_exposure_choices(q,odds)
    assert c['baseline']==[0,1] and c['band100']==[5,6]
    assert c['mixed20_50']==[1,3] and c['mixed50_100']==[3,5]
    assert all(len(v)==len(set(v))==2 for v in c.values())
    assert payout_exposure_choices(q,[10.]*120)['band100']==[0,1]


# Separate descriptive research leaderboards. Never use these in live picks.
DUAL_EVAL_POLICY='independent120-dual-objective-v1'
def dual_eval_report(out):
    def load(name):
        path=out/name
        return json.loads(path.read_text()) if path.exists() else {}
    normal=load('independent120_compact_summary_v1.json')
    high=load('independent120_payout_rank_summary_v1.json')
    bands=load('independent120_payout_bands_summary_v1.json')
    if not normal or not high:return
    if normal.get('policy')!=COMPACT_POLICY or high.get('policy')!=PAYOUT_RANK_POLICY:return
    def record(name,m):
        return dict(mode=name,n=m['n'],hits=m['hits'],hit_pct=m['hit_pct'],roi=m['roi'],profit=m['profit'],
            average_tickets=m['average_tickets'],roi_without_largest_payout=m['roi_without_largest_payout'],
            roi_without_top3_payouts=m['roi_without_top3_payouts'],
            realized_100x_hits=m.get('realized_100x_hits'),changed_races_vs_racer=m.get('changed_races_vs_racer'))
    # Exclude comparison-only fixed3 from the compact leaderboard.
    nm=[record(k,v) for k,v in normal['metrics'].items() if not k.endswith('_fixed3') and v['average_tickets']<=2]
    hm=[record(k,v) for k,v in high['matched_metrics'].items()]
    if not nm or not hm:return
    if len({v['n'] for v in nm})!=1 or len({v['n'] for v in hm})!=1:raise ValueError('unequal comparison coverage')
    nm.sort(key=lambda v:(-v['roi'],-v['profit'],-v['hit_pct'],v['mode']))
    hm.sort(key=lambda v:(-v['hit_pct'],-v['roi'],-v['profit'],v['mode']))
    def leaders(xs,keys):
        return [v['mode'] for v in xs if all(v[k]==xs[0][k] for k in keys)]
    band_leaderboards={}
    for name,report in bands.get('bands',{}).items():
        if not report:continue
        items=[record(k,v) for k,v in report.get('matched_metrics',{}).items()]
        if not items:continue
        if len({v['n'] for v in items})!=1:raise ValueError('unequal within-band coverage')
        items.sort(key=lambda v:(-v['hit_pct'],-v['roi'],-v['profit'],v['mode']))
        band_leaderboards[name]=dict(market_band=report['market_band'],n=items[0]['n'],leaderboard=items,
            tied_leaders=leaders(items,('hit_pct','roi','profit')),risk=report.get('matched_risk'),coverage=report.get('coverage'))
    result=dict(policy=DUAL_EVAL_POLICY,research_only=True,retrospective=True,virtual_only=True,production_eligible=False,
        high_by_band=band_leaderboards,
        normal=dict(objective=['roi','profit','hit_pct'],n=nm[0]['n'],leaderboard=nm,
            tied_leaders=leaders(nm,('roi','profit','hit_pct')),coverage=normal.get('coverage'),daily=normal.get('daily')),
        high=dict(objective=['hit_pct','roi','profit'],band='pre-cutoff >=100x',n=hm[0]['n'],
            leaderboard=hm,tied_leaders=leaders(hm,('hit_pct','roi','profit')),coverage=high.get('coverage'),
            daily_matched=high.get('daily_matched'),risk=high.get('matched_risk')),
        limitations=['descriptive comparison only; no winner selection for production',
            'normal and high have different eligible samples; high excludes market-missing rows from its within-band leaderboard',
            'compare accuracy within the same odds band; band coverage may differ',
            'all results are retrospective, short-history and use related model variants'])
    target=out/'independent120_dual_objective_summary_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    if result!=previous:write(target,result)


# Quality-only audit: preserves every scheduled record and separates timing
# coverage from retrospective model scores. No production selection changes.
def forecast_quality_day(day,latest,settled,rank_rows,now):
    from collections import Counter
    counts=Counter()
    by_venue={}
    status=Counter()
    seen=set()
    for p in latest.get('races',[]):
        key=p.get('key','')
        v=key[:2] if isinstance(key,str) and len(key)>=2 else 'unknown'
        c=by_venue.setdefault(v,Counter())
        def add(k):
            counts[k]+=1;c[k]+=1
        add('scheduled_records')
        if key in seen:add('duplicate_records')
        seen.add(key)
        state=str(p.get('status','unknown'))
        status[state]+=1
        try:cut=stamp(p['cutoff'])
        except (KeyError,ValueError,TypeError,AttributeError):
            cut=None
        if state!='saved':
            add('not_saved')
            add('not_saved_cutoff_unknown' if cut is None else 'not_saved_upcoming' if now<cut else 'not_saved_after_cutoff')
            continue
        add('saved')
        try:
            at=stamp(p['calculated_at'])
            if cut is None or cut.astimezone(JST).date().isoformat()!=day:raise ValueError('invalid cutoff')
            lead=(cut-at).total_seconds()
            add('at_least_10min' if lead>=600 else '9_to_10min' if lead>=540 else 'under_9min_preclose' if lead>0 else 'at_or_after_cutoff')
        except (KeyError,ValueError,TypeError,AttributeError):
            add('invalid_saved_timestamp')
        actual=settled.get(key)
        if actual and actual.get('status')=='cancelled':add('cancelled')
        elif actual and actual.get('status')=='settled':
            add('settled')
            if actual.get('calculated_at')!=p.get('calculated_at') or actual.get('cutoff')!=p.get('cutoff'):
                add('settled_metadata_mismatch')
        else:add('saved_not_settled')
        if key in rank_rows:add('rank_research_available')
    keys=('scheduled_records','duplicate_records','saved','not_saved','not_saved_upcoming',
        'not_saved_after_cutoff','not_saved_cutoff_unknown','at_least_10min','9_to_10min',
        'under_9min_preclose','at_or_after_cutoff','invalid_saved_timestamp','settled','cancelled',
        'saved_not_settled','settled_metadata_mismatch','rank_research_available')
    normalize=lambda c:{k:c[k] for k in keys}
    return dict(policy='forecast-quality-v1',date=day,research_only=True,production_eligible=False,
        totals=normalize(counts),venues={v:normalize(c) for v,c in sorted(by_venue.items())},
        metadata_status_counts=dict(sorted(status.items())),
        limitations=['counts describe saved metadata records; no assertion of commit publication time',
            'unsaved after cutoff includes cancellation or collection issues; cause not inferred',
            'missing and late records retained; retrospective evaluation unchanged'])

def forecast_quality_selftest():
    day='2026-12-13';cut=day+'T12:00:00+09:00'
    rows=[dict(key=f'01-{i:02}',status='saved',cutoff=cut,calculated_at=day+'T'+t+'+09:00')
        for i,t in enumerate(('11:50:00','11:50:30','11:56:00','12:00:00'),1)]
    rows.append(dict(key='01-05',status='pending',cutoff=cut))
    x=forecast_quality_day(day,{'races':rows},{},{},stamp(day+'T12:01:00+09:00'))['totals']
    assert x['saved']==4 and x['at_least_10min']==1 and x['9_to_10min']==1
    assert x['under_9min_preclose']==1 and x['at_or_after_cutoff']==1
    assert x['not_saved_after_cutoff']==1 and x['saved_not_settled']==4

FORWARD_POLICY='x20-forward-daily-v1'
BANDS={'20_50':(20,50),'50_100':(50,100),'100_plus':(100,math.inf)}

def forward_metrics(rows):
    n=len(rows)
    hits=[r['key'] for r in rows if r['hit']]
    stake=sum(r['stake'] for r in rows)
    paid=sum(r['paid'] for r in rows)
    wins=sorted((r['paid']-r['refund'] for r in rows),reverse=True)
    return dict(n=n,hits=len(hits),hit_races=hits,stake=stake,paid=paid,profit=paid-stake,
        hit_pct=round(100*len(hits)/n,2) if n else None,
        roi_pct=round(100*paid/stake,2) if stake else None,
        stress_roi_pct={str(i):round(100*(paid-sum(wins[:i]))/stake,2) if stake else None for i in (1,3)})

def forward_score(day,p,name,s,raw,rh,now):
    key=p['key']
    cut=stamp(p['cutoff'])
    at=stamp(s['calculated_at'])
    if (s['key']!=key or stamp(s['cutoff'])!=cut or str(cut.astimezone(JST).date())!=day
        or s['retrospective'] is not False or s['virtual_only'] is not True or not at<cut or at>now):
        raise ValueError('invalid forward identity or time')
    if name=='tail_split':
        tickets=s['tickets']
        if (s['policy']!='tail-split-v1' or s['model_sha256']!='efe8a429d4b93bdee07eb948e3b4004abf65c5622cdf44bdb202358b4fbb9b25'
            or s['status']!='saved' or not 540<=(cut-at).total_seconds()<660 or stamp(s['entry_fetched_at'])>at
            or len(tickets)!=2 or not all(tickets) or tickets[0][0]==tickets[1][0]):raise ValueError('invalid tail')
    elif name=='axis8':
        if s['policy']!='venue-2pp-zero-excluded-high-odds-v2' or len(s['tickets'])!=8:
            raise ValueError('invalid axis8 policy or count')
        tickets=s['tickets']
    elif name.startswith('exacta_x20_top'):
        count=int(name.removeprefix('exacta_x20_top'))
        if (s['policy']!='exacta-x20-marginal-v1' or count not in (1,3,5)
            or stamp(s['source_calculated_at'])>at or len(s['ranked'])<count):
            raise ValueError('invalid exacta X20')
        tickets=[t['combination'].replace('-','') for t in s['ranked'][:count]]
    elif name=='normal':
        if s['policy']!='axis-mixed-forward-v1' or s['method']!='variable_second_disagree':
            raise ValueError('wrong normal policy')
        tickets=s['tickets']
        if len(tickets) not in (1,2):raise ValueError('normal count')
    else:
        if s['policy']!='high-payout-band-base-forward-v1' or not (
            stamp(s['market']['publisher_at'])<=stamp(s['market']['odds_at'])<=at
            and stamp(s['source_calculated_at'])<=at):raise ValueError('invalid market')
        b=s['bands'][name]
        lo,hi=BANDS[name]
        if b['status']!='saved' or len(b['tickets'])!=2 or not all(lo<=t['odds']<hi for t in b['tickets']):
            raise ValueError('band unavailable or invalid')
        tickets=[t['combination'] for t in b['tickets']]
    size=2 if name.startswith('exacta_x20_top') else 3
    if len(set(tickets))!=len(tickets) or any(not re.fullmatch('[1-6]{'+str(size)+'}',t) or len(set(t))!=size for t in tickets):
        raise ValueError('invalid tickets')
    if not raw:raise ValueError('before cutoff' if now<cut else 'awaiting result')
    if raw['status']!='confirmed':raise ValueError(raw['status'])
    if (key!=f"{int(raw['venue']):02}-{int(raw['race']):02}" or not cut<=stamp(raw['fetched_at'])<=now):
        raise ValueError('result identity or time')
    actual,y,_=payout(raw)
    refunds={v for tab in raw['tables'] if tab and tab[0] and norm(tab[0][0])=='返還'
             for line in tab[1:] for cell in line for v in re.findall('[1-6]',norm(cell))}
    win=''.join(map(str,actual))
    if refunds.intersection(win):raise ValueError('refund conflict')
    if size==2:
        win=win[:2]
        pairs=set()
        for tab in raw.get('tables',[]):
            if not tab or not tab[0] or norm(tab[0][0])!='勝式':continue
            for row in tab[1:]:
                if len(row)<3 or norm(row[0])!='2連単':continue
                order=''.join(re.findall('[1-6]',norm(row[1])))
                yen=re.sub(r'[^0-9]','',norm(row[2]))
                if len(order)==2 and len(set(order))==2 and yen and int(yen)>0:
                    pairs.add((order,int(yen)))
        if len(pairs)!=1 or next(iter(pairs))[0]!=win:
            raise ValueError('ambiguous or missing exacta payout')
        y=next(iter(pairs))[1]
    refund=100*sum(bool(refunds.intersection(t)) for t in tickets)
    return dict(key=key,cutoff=p['cutoff'],calculated_at=s['calculated_at'],tickets=tickets,
        official=540<=(cut-at).total_seconds()<660,actual=win,stake=100*len(tickets),
        hit=win in tickets,refund=refund,paid=refund+(y if win in tickets else 0),result_sha256=rh)

def forward_daily(folder,day,latest,inputs,now,shadow=False):
    policy='position-shadow-v1' if shadow else FORWARD_POLICY
    target=folder/('x20_position_forward_v1.json' if shadow else 'x20_forward_daily_v1.json')
    old=json.loads(target.read_text()) if target.exists() else {}
    report=dict(policy=policy,date=day,virtual_only=True,research_only=True,
        retrospective=False,production_eligible=False,scheduled=len(latest['races']),methods={})
    for name in (('50_100','100_plus') if shadow else (('normal',*BANDS,'tail_split','axis8','exacta_x20_top1','exacta_x20_top3','exacta_x20_top5') if day>='2026-12-14' else ('normal',*BANDS))):
        cache={r['key']:r for r in old.get('methods',{}).get(name,{}).get('races',[]) if old.get('policy')==policy}
        rows=[];pending=[]
        for p in latest['races']:
            s=p.get('production_variable2' if name=='normal' else 'research_high_forward')
            if name=='tail_split':
                s=p.get('production_tail')
                if not s or s.get('status')!='saved':continue
            elif name=='axis8':
                ax=p.get('production_axis8')
                if not ax or p.get('status')!='saved' or p.get('virtual_only') is not True:continue
                s=dict(ax,key=p['key'],cutoff=p['cutoff'],retrospective=False,virtual_only=True)
            elif name.startswith('exacta_x20_top'):
                s=p.get('research_exacta_x20')
                if not s or p.get('status')!='saved':continue
            elif not s or p.get('status')!='saved':continue
            if shadow:
                study=s.get('position_shadow') or {}
                if study.get('policy')!=policy:continue
                s=dict(s,bands=study.get('bands',{}))
            key=p['key']
            raw,rh=inputs.get(key,(None,None))
            digest=hashlib.sha256(json.dumps([day,key,p['cutoff'],s,rh],sort_keys=True).encode()).hexdigest()
            try:
                if cache.get(key,{}).get('input_sha256')==digest:
                    rows.append(cache[key])
                else:
                    rows.append(dict(forward_score(day,p,name,s,raw,rh,now),input_sha256=digest))
            except (KeyError,ValueError,TypeError,OverflowError) as exc:
                pending.append(dict(key=key,reason=str(exc)))
        rows.sort(key=lambda r:(r['cutoff'],r['key']))
        report['methods'][name]=dict(preclose=forward_metrics(rows),official=forward_metrics([r for r in rows if r['official']]),
            pending=pending,races=rows,without_snapshot=len(latest['races'])-len(rows)-len(pending))
    if report!=old:write(target,report)
    return report

def run(a):
    now=datetime.datetime.now(JST)
    # Backfill the available earlier immutable X20 days once. Daily
    # settlement continues only for yesterday and today.
    recent=[now.date()-datetime.timedelta(days=1),now.date()]
    archive=sorted({datetime.date(2026,12,k) for k in (9,10,11)} | {datetime.date.fromisoformat(p.parent.name) for p in a.out.glob('20??-??-??/axis15_before_exclusion_v1.json')})
    historical=[d for d in archive if d<recent[0] and (not (a.out/str(d)/'axis_candidate_replay_v1.json').exists() or not (a.out/str(d)/'axis15_before_exclusion_v1.json').exists() or not (a.out/str(d)/'axis_racer_exhibition_v1.json').exists() or not (a.out/str(d)/'axis_three_pair_coverage_v1.json').exists() or not (a.out/str(d)/'independent120_v1.json').exists() or not (a.out/str(d)/'independent120_rank_source_v1.json').exists())]
    for d in historical+recent:
        historical_only=d in historical
        day=str(d);latest,_=get(a.forecasts,f'{day}/x20_latest.json')
        if not latest or latest.get('date')!=day:continue
        folder=a.out/day;target=folder/'x20_settlement.json'
        previous=json.loads(target.read_text()) if target.exists() else {}
        rows={r['key']:r for r in previous.get('races',[]) if r.get('status') in ('settled','cancelled')}
        pending=[]
        replay_target=folder/'axis_candidate_replay_v1.json'
        replay_previous=json.loads(replay_target.read_text()) if replay_target.exists() else {}
        replay_cache={r['key']:r for r in replay_previous.get('races',[]) if replay_previous.get('policy')==REPLAY_VERSION}
        replay_rows={}
        replay_pending=[]
        axis15_target=folder/'axis15_before_exclusion_v1.json'
        axis15_previous=json.loads(axis15_target.read_text()) if axis15_target.exists() else {}
        axis15_cache={r['key']:r for r in axis15_previous.get('races',[]) if axis15_previous.get('policy')==AXIS15_POLICY}
        axis15_rows={};axis15_pending=[]
        feature_target=folder/'axis_racer_exhibition_v1.json'
        feature_previous=json.loads(feature_target.read_text()) if feature_target.exists() else {}
        feature_cache={r['key']:r for r in feature_previous.get('races',[]) if feature_previous.get('policy')==FEATURE_POLICY}
        feature_rows={};feature_pending=[]
        cover_target=folder/'axis_three_pair_coverage_v1.json'
        cover_previous=json.loads(cover_target.read_text()) if cover_target.exists() else {}
        cover_cache={r['key']:r for r in cover_previous.get('races',[]) if cover_previous.get('policy')==COVER_POLICY}
        cover_rows={};cover_pending=[]
        independent_target=folder/'independent120_v1.json'
        independent_previous=json.loads(independent_target.read_text()) if independent_target.exists() else {}
        independent_cache={r['key']:r for r in independent_previous.get('races',[]) if independent_previous.get('policy')==INDEPENDENT_POLICY}
        independent_rows={};independent_pending=[]
        rank_target=folder/'independent120_rank_source_v1.json'
        rank_previous=json.loads(rank_target.read_text()) if rank_target.exists() else {}
        rank_cache={r['key']:r for r in rank_previous.get('races',[]) if rank_previous.get('policy')==RANK_POLICY}
        rank_rows={};rank_pending=[];forward_inputs={}
        for p in latest['races']:
            if p.get('status')!='saved':
                if (p.get('production_tail') or {}).get('status')=='saved':
                    forward_inputs[p['key']]=get(a.live,f"live/{day}/results/{p['key']}.json")
                continue
            key=p['key'];cut=stamp(p['cutoff']);rev=cut.strftime('%H%M')
            try:
                full,ph=get(a.forecasts,f'{day}/x20_predictions/{key}/{rev}/X20_60d_venue_frozen.json')
                raw,rh=get(a.live,f'live/{day}/results/{key}.json')
                forward_inputs[key]=(raw,rh)
                if not full:raise ValueError('immutable prediction file missing')
                if not raw:
                    schedule,_=get(a.live,f'live/{day}/schedule.json')
                    race=(schedule or {}).get('races',{}).get(key,{})
                    if now<cut:reason='before cutoff'
                    elif race.get('status')=='result_posted':reason='official index posted; detail not yet verified'
                    else:reason='awaiting official result publication'
                    raise ValueError(reason)
                if full['key']!=key or full['cutoff']!=p['cutoff'] or cut.date()!=d:raise ValueError('race identity mismatch')
                # Research replay uses the same immutable inputs, not new
                # predictions. Reuse unchanged source/result SHA pairs.
                try:
                    cached=replay_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        replay_rows[key]=cached
                    else:
                        trial=replay_row(full,raw,ph,rh,key)
                        if trial is not None:replay_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError) as e:
                    replay_pending.append({'key':key,'reason':str(e)})
                try:
                    cached=axis15_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        axis15_rows[key]=cached
                    else:
                        trial=axis15_row(full,raw,ph,rh,key)
                        if trial is not None:axis15_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError) as e:
                    axis15_pending.append({'key':key,'reason':str(e)})
                try:
                    cached=feature_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        feature_rows[key]=cached
                    else:
                        trial=feature_row(a.live,day,key,full,raw,ph,rh)
                        if trial is not None:feature_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError,IndexError,AttributeError) as e:
                    feature_pending.append({'key':key,'reason':str(e)})
                try:
                    cached=cover_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        cover_rows[key]=cached
                    else:
                        trial=cover_row(full,raw,ph,rh,key)
                        if trial is not None:cover_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError) as e:
                    cover_pending.append({'key':key,'reason':str(e)})
                try:
                    cached=independent_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        independent_rows[key]=cached
                    else:
                        trial=independent_row(full,raw,ph,rh,key)
                        if trial is not None:independent_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError) as e:
                    independent_pending.append({'key':key,'reason':str(e)})
                try:
                    cached=rank_cache.get(key)
                    if cached and cached['prediction_sha256']==ph and cached['result_sha256']==rh:
                        rank_rows[key]=cached
                    else:
                        trial=rank_source(a.live,day,key,full,raw,ph,rh)
                        if trial is not None:rank_rows[key]=trial
                except (KeyError,ValueError,TypeError,AssertionError) as e:
                    rank_pending.append({'key':key,'reason':str(e)})
                if historical_only:continue
                old=rows.get(key)
                if old and old['prediction_sha256']==ph and old['result_sha256']==rh and (old.get('exclusion24') or old.get('status')=='cancelled'):continue
                q=score(full,raw);row=dict(key=key,cutoff=full['cutoff'],calculated_at=full['calculated_at'],result_at=raw['fetched_at'],history_status=full['history_status'],prediction_sha256=ph,result_sha256=rh,**q)
                version=folder/'generations'/key/f'{ph[:16]}-{rh[:16]}-v2.json'
                if not version.exists():write(version,row)
                rows[key]=row
            except (KeyError,ValueError,TypeError) as e:pending.append({'key':key,'reason':str(e)})
        settled=[r for r in rows.values() if r['status']=='settled']
        out=dict(date=day,research_only=True,virtual_only=True,scheduled=len(latest['races']),saved=sum(p['status']=='saved' for p in latest['races']),
          metrics=metrics(settled),exclusion24=exclusion_metrics(settled),exclusion24_venue={v:exclusion_metrics([r for r in settled if r['key'].split('-')[0]==v]) for v in sorted({r['key'].split('-')[0] for r in settled})},verified_history=metrics([r for r in settled if r['history_status']=='verified_prior_day_reference']),
          coverage_limited=metrics([r for r in settled if r['history_status']!='verified_prior_day_reference']),
          pending=pending,races=sorted(rows.values(),key=lambda r:r['cutoff']))
        if not historical_only:
            forward_daily(folder,day,latest,forward_inputs,now)
            if day>="2026-12-14":forward_daily(folder,day,latest,forward_inputs,now,shadow=True)
            if out!=previous:write(target,out)
        replay_list=sorted(replay_rows.values(),key=lambda r:r['key'])
        replay_report=dict(date=day,policy=REPLAY_VERSION,research_only=True,virtual_only=True,
            retrospective=True,production_eligible=False,odds_used=False,scheduled=len(latest['races']),
            saved=out['saved'],settled=len(replay_list),pending=pending+replay_pending,
            metrics=replay_metrics(replay_list),normal_only_metrics=replay_metrics([r for r in replay_list if not r['refund_race']]),
            races=replay_list)
        if replay_report!=replay_previous:write(replay_target,replay_report)
        axis_list=sorted(axis15_rows.values(),key=lambda r:r['key'])
        axis_report=dict(date=day,policy=AXIS15_POLICY,research_only=True,retrospective=True,
            virtual_only=True,production_eligible=False,saved=out['saved'],pending=pending+axis15_pending,
            axes=axis15_metrics(axis_list),tickets=replay_metrics(axis_list),races=axis_list)
        if axis_report!=axis15_previous:write(axis15_target,axis_report)
        feature_report=dict(date=day,policy=FEATURE_POLICY,research_only=True,retrospective=True,virtual_only=True,
            production_eligible=False,saved=out['saved'],pending=pending+feature_pending,
            races=sorted(feature_rows.values(),key=lambda r:r['key']))
        if feature_report!=feature_previous:write(feature_target,feature_report)
        cover_list=sorted(cover_rows.values(),key=lambda r:r['key'])
        cover_report=dict(date=day,policy=COVER_POLICY,research_only=True,retrospective=True,virtual_only=True,
            production_eligible=False,saved=out['saved'],pending=pending+cover_pending,
            axes=cover_metrics(cover_list),tickets=replay_metrics(cover_list),races=cover_list)
        if cover_report!=cover_previous:write(cover_target,cover_report)
        independent_list=sorted(independent_rows.values(),key=lambda r:r['key'])
        independent_report=dict(date=day,policy=INDEPENDENT_POLICY,research_only=True,retrospective=True,virtual_only=True,
            production_eligible=False,scheduled=len(latest['races']),saved=out['saved'],pending=pending+independent_pending,
            metrics=independent_metrics(independent_list),races=independent_list)
        if independent_report!=independent_previous:write(independent_target,independent_report)
        rank_report=dict(date=day,policy=RANK_POLICY,research_only=True,retrospective=True,virtual_only=True,
            production_eligible=False,scheduled=len(latest['races']),saved=out['saved'],pending=pending+rank_pending,
            races=sorted(rank_rows.values(),key=lambda r:r['key']))
        if rank_report!=rank_previous:write(rank_target,rank_report)
        if not historical_only:
            quality_target=folder/'forecast_quality_v1.json'
            quality=forecast_quality_day(day,latest,rows,rank_rows,now)
            quality_previous=json.loads(quality_target.read_text()) if quality_target.exists() else {}
            if quality!=quality_previous:write(quality_target,quality)
        print(json.dumps({'date':day,'axis_candidate_replay_n':len(replay_list),
            'axis_candidate_replay_policy':REPLAY_VERSION},ensure_ascii=False))
        if not historical_only:print(json.dumps({'date':day,'saved':out['saved'],'pending':len(pending),'metrics':out['metrics']},ensure_ascii=False))
    replay_long_summary(a.out)
    axis15_summary(a.out)
    axis_cal_summary(a.out)
    feature_summary(a.out)
    cover_summary(a.out)
    independent_summary(a.out)
    rank_summary(a.out)
    payout_exposure_report(a.out,a.live,a.forecasts)
    dual_eval_report(a.out)
    import x20_position_market
    x20_position_market.report(a.out,write)
    import x20_paired_risk
    x20_paired_risk.run(a.out,write)
    import x20_shadow_audit
    x20_shadow_audit.run(a.out,write)
    import x20_context_trial
    x20_context_trial.run(a.out,write)
    import x20_expansion_trial
    x20_expansion_trial.run(a.out,write)
    import specialist_trial
    specialist_trial.run(a.out,a.live,payout_market,write)
    import payout_gate_trial
    payout_gate_trial.run(a.out,write)
def forward_selftest():
    day='2026-12-13'
    cut=stamp(day+'T12:00:00+09:00')
    p=dict(key='01-01',cutoff=cut.isoformat())
    s=dict(p,calculated_at=(cut-datetime.timedelta(seconds=540)).isoformat(),retrospective=False,
        virtual_only=True,policy='axis-mixed-forward-v1',method='variable_second_disagree',tickets=['123','126'])
    raw=dict(venue=1,race=1,fetched_at=cut.isoformat(),status='confirmed',
        tables=[[['勝式'],['3連単','123','520'],['3連複','123','200']],[['返還'],['6']]])
    row=forward_score(day,p,'normal',s,raw,'test',cut)
    assert row['official'] and row['paid']==620 and forward_metrics([row])['profit']==420
    assert forward_metrics([])['roi_pct'] is None
    for bad in (dict(s,retrospective=True),dict(s,calculated_at=cut.isoformat()),dict(s,tickets=['123','123'])):
        try:forward_score(day,p,'normal',bad,raw,'test',cut)
        except ValueError:continue
        raise AssertionError('invalid forward accepted')
    high=dict(s,policy='high-payout-band-base-forward-v1',source_calculated_at=s['calculated_at'],
        market=dict(publisher_at=s['calculated_at'],odds_at=s['calculated_at']),
        bands={'50_100':dict(status='saved',tickets=[dict(combination='126',odds=50),dict(combination='456',odds=99)])})
    r=forward_score(day,p,'50_100',high,raw,'test',cut)
    assert not r['hit'] and r['refund']==200 and r['paid']==200
    raw['tables'][0].append(['2連単','1 - 2','310'])
    ex=dict(s,policy='exacta-x20-marginal-v1',source_calculated_at=s['calculated_at'],
        ranked=[dict(combination=t) for t in ('1-2','1-6','2-1','2-3','3-1')])
    r=forward_score(day,p,'exacta_x20_top5',ex,raw,'test',cut)
    assert r['hit'] and r['stake']==500 and r['refund']==100 and r['paid']==410
    ax=dict(s,policy='venue-2pp-zero-excluded-high-odds-v2',
        tickets=['123','132','213','231','312','321','126','162'])
    r=forward_score(day,p,'axis8',ax,raw,'test',cut)
    assert r['hit'] and r['stake']==800 and r['refund']==200 and r['paid']==720

def selftest():
    forward_selftest()
    import x20_position_market
    x20_position_market.selftest()
    import x20_paired_risk
    x20_paired_risk.selftest()
    import x20_shadow_audit
    x20_shadow_audit.selftest()
    import x20_context_trial
    x20_context_trial.selftest()
    import x20_expansion_trial
    x20_expansion_trial.selftest()
    import specialist_trial
    specialist_trial.selftest()
    import payout_gate_trial
    payout_gate_trial.selftest()
    p={'status':'saved','model':'X20_60d_venue_frozen','virtual_only':True,'calculated_at':'2026-12-01T09:00:00+09:00','cutoff':'2026-12-01T09:10:00+09:00','trifecta':'1-2-3','trio':'1-2-3','exclusion':{'outside_top3':{'lane':6},'positions':[{'lane':6},{'lane':2},{'lane':1}]}}
    raw={'status':'confirmed','fetched_at':'2026-12-01T09:20:00+09:00','tables':[[['勝式','組番','払戻金'],['3連単','1 - 2 - 3','¥800'],['3連複','1 = 2 = 3','¥390']]]}
    p['probabilities']=[1.0]+[0.0]*119
    # Ties are ranked by lane number. For certain 123, exclude 4 and 5.
    p['exclusion']['outside_top3']['lane']=4
    r=score(p,raw);assert r['exclusion24']['excluded']==[4,5] and r['exclusion24']['paid3t']==800
    raw['tables'].append([['返還'],['6']])
    ref=score(p,raw)['exclusion24'];assert ref['refund3t']==1800 and ref['refund3f']==300 and ref['paid3t']==2600
    assert exclusion_metrics([dict(exclusion24=ref)])['3t']['profit']==200
    raw['tables'].pop()
    r=score(p,raw);assert r['trifecta_paid']==800 and r['trio_paid']==390 and r['outside_top3_hit'] and r['position_hits']==[True,False,True]
    assert metrics([r])['trifecta_roi']==800
    p['calculated_at']=p['cutoff']
    try:score(p,raw)
    except ValueError:pass
    else:raise AssertionError('late prediction accepted')
    replay_selftest()
    mixed_selftest()
    axis15_selftest()
    axis_cal_selftest()
    feature_selftest()
    cover_selftest()
    independent_selftest()
    rank_selftest()
    compact_selftest()
    order_error_selftest()
    payout_exposure_selftest()
    payout_rank_selftest()
    set_research_selftest()
    cond_selftest()
    normal_market_selftest()
    stability_selftest()
    flexible_coverage_selftest()
    market_calibration_selftest()
    forecast_quality_selftest()
    print('X20 settlement and axis candidate replay tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--forecasts');p.add_argument('--live');p.add_argument('--out',type=Path);a=p.parse_args()
    if a.self_test:selftest()
    else:run(a)
