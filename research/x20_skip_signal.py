"""Exploratory v1. Label definition: a settled 100-yen trifecta returning >=3000.
The decision function receives neither results nor prices nor candidate tickets.
"""
from collections import Counter
import hashlib, json
from x20_skip_weather import latest
from x20_replay_cash import settle,summary
START='2026-12-30'
METHODS=('protect','K3','pairs')
STATUS={'skip':'見送り推奨','normal':'警戒条件なし','unknown':'判定保留'}
def decide(entry,water):
    facts={}
    tags=[]
    try:
        rates=[float(entry[str(i)][0]) for i in range(1,7)]
        motor=float(entry['1'][3])
        if any(not 0<n<=10 for n in rates) or not 0<motor<=100:raise ValueError()
        gap=round(max(rates[1:])-rates[0],2)
        facts.update(win=rates[0],gap=gap,motor=motor)
        if rates[0]<5.5:tags.append('win')
        if gap>=1:tags.append('gap')
        if motor<30:tags.append('motor')
    except (KeyError,TypeError,ValueError,IndexError):
        facts['noCard']=True
    if water:
        _,_,_,wind,wave,mark,verified=water
        facts.update(wind=wind,wave=wave,mark=mark,verified=verified)
        if wind>=5 or wave>=5:tags.append('water')
    else:facts['noWater']=True
    status='unknown' if 'noCard' in facts or 'noWater' in facts else ('skip' if len(tags)>=2 else 'normal')
    return dict(status=status,tags=tags,**facts)

def assess(entry,archive,cut,minute):
    assert minute in (8,5)
    return decide(entry,latest(archive,cut,cut-60*minute))

def percent(n,d):
    return round(100*n/d,2) if d else None

def incidence(rows):
    n=len(rows)
    hits=sum(e['pay']>=3000 for e in rows)
    return [n,hits,percent(hits,n)]

def details(group):
    result={'rough':incidence(group)}
    for m in METHODS:
        rows=[settle(e,e[m]) for e in group]
        assert all(rows)
        result[m]=summary(rows)
        result[m+'HighHits']=sum(r[4]>=3000 for r in rows)
    return result

def report(rows):
    g={k:[e for e in rows if e['risk']['status']==k] for k in STATUS}
    known=g['skip']+g['normal']
    assert len(known)+len(g['unknown'])==len(rows)
    g.update(all=rows,known=known,retained=g['normal']+g['unknown'])
    scores={k:details(v) for k,v in g.items()}
    for m in METHODS:
        for i in [0,1,3,4,5,9]:
            assert scores['all'][m][i]==scores['retained'][m][i]+scores['skip'][m][i]
    scores['recall']=percent(scores['skip']['rough'][1],scores['known']['rough'][1])
    scores['missing']=dict(Counter('/'.join(f for f in ['noCard','noWater'] if e['risk'].get(f)) for e in g['unknown']))
    scores['timeLabels']=dict(Counter('priorRace' if e['risk']['mark'].endswith('R') else 'clock' for e in known))
    scores['sourceVerified']=sum(e['risk']['verified'] for e in known)
    def count(e):return len(set(e['risk']['tags'])-{'water'})
    if any('prob' in e['risk'] for e in rows):return scores
    scores['control']={k:incidence([e for e in known if pred(e)]) for k,pred in {
        'cardOnly':lambda e:count(e)>=2,'weatherOnly':lambda e:'water' in e['risk']['tags'],
        'addedByWeather':lambda e:count(e)==1 and 'water' in e['risk']['tags'],
        'sameCardCountCalm':lambda e:count(e)==1 and 'water' not in e['risk']['tags'],
        'threePlus':lambda e:len(e['risk']['tags'])>=3}.items()}
    return scores

def panel(e):
    a=e['risk']
    return [e['k'],e['minute'],a['status'],a['tags'],*[a.get(k) for k in
            ('win','gap','motor','wind','wave','mark')]]+([a['prob']] if 'prob' in a else [])
def digest(group):
    return hashlib.sha256(json.dumps(sorted(map(panel,group)),separators=(',',':')).encode()).hexdigest()

def compact(group):
    return {k:[v['rough'],*[v[m][1] for m in METHODS],*[v[m][5] for m in METHODS]] for k in STATUS
            for v in [details([e for e in group if e['risk']['status']==k])]}

def display(rows):
    a=report(rows)
    n,h,p=a['skip']['rough']
    def show(p):return '未評価' if p is None else f'{p:.2f}%'
    return {'見送り推奨の的中率':f'{show(p)}（{h}/{n}R）' if n else '該当なし',
        '判定保留R':a['unknown']['rough'][0],
        '警戒条件なしの3連単的中率':show(a['normal']['protect'][2]),
        '推奨時の3連単的中率':show(a['skip']['protect'][2]),
        '見送りによる収支差円':-a['skip']['protect'][5]}

def models():
    from pathlib import Path
    return json.loads(Path(__file__).with_name('x20_skip_fit_20261229.json').read_bytes())

def classify(entry,archive,cut,minute,frozen):
    """No settlement fields. Call with only the observation at the chosen minute."""
    from x20_skip_model import assign
    base=assess(entry,archive,cut,minute)
    return {'rule':base,**{k:assign(base,entry,frozen[k]) for k in ('card','weather')}}

def forward(controls,rows,manifest,emit):
    from pathlib import Path
    import os
    if not any(d>=START for d in manifest):return
    frozen=models()
    sources={(r['day'],r['k']):r for r in rows if r['day']>=START}
    total=[];base=[];card=[]
    for d in sorted(manifest):
        if d<START:continue
        side=json.loads(Path(manifest[d]['path']+'.audit.json').read_bytes())
        weather=side.get('surface',{})
        group=[]
        for e,b in controls.get(d,[]):
            r=sources[d,e['k']]
            obs=r['windows'][str(e['minute'])]
            assert obs['decision']==r['cut']-60*e['minute']
            a=classify(obs.get('entry'),weather.get(e['k'],[]),r['cut'],e['minute'],frozen)
            for key,bucket in [('weather',group),('card',card),('rule',base)]:
                bucket.append(dict(e,risk=a[key],protect=b['protect']))
        total+=group
        emit('skipHash_'+d,digest(group))
        emit('skipView_'+d,display(group))
        emit('skip_'+d,report(group))
        emit('skipByVenue_'+d,{v:compact([e for e in group if e['v']==v]) for v in sorted({e['v'] for e in group})})
        emit('skipLabels_'+d,[[e['k'],e['minute'],STATUS[e['risk']['status']],e['risk']['prob']] for e in group])
        if d==max(manifest) and os.getenv('GITHUB_STEP_SUMMARY'):
            from x20_skip_summary import make_summary,percent
            with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as output:
                past=report(total)
                n,h,_=past['skip']['rough']
                output.write('### '+START+'開催分以降の累積（研究専用）\n\n')
                output.write('見送り推奨の的中率　'+percent(h,n)+'　｜　判定保留 '+str(past['unknown']['rough'][0])+'R\n\n')
                output.write(make_summary(d,group,manifest[d]['stats']['scheduled']))
    emit('skip_since_20261230',report(total))
    emit('skip_current_since_20261230',report([e for e in total if e['source']=='third_place_marginal_fallback']))
    emit('skip_card_since_20261230',report(card))
    emit('skip_rule_since_20261230',report(base))
    # Additional controls are diagnostic only. They cannot change a wager or an alert.
    from x20_skip_matched import report as matched_report
    matched_report(total,sources,frozen,emit)
