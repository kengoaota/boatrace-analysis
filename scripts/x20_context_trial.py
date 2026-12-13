"""Frozen, paired X20 selector trial. No live actions or ticket publication."""
import hashlib,json,math
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from x20_position_market import T,metrics

TRAIN=('2026-12-09','2026-12-10','2026-12-11')
TEST='2026-12-12'
FUTURE='2026-12-14'
MODES=('x20','fixed','free','joint','form','position')
RULE=dict(strong1='fixed',open='free',shift='joint',conflict1='form',missing='x20')
FILES=('independent120_rank_source_v1.json','axis_candidate_replay_v1.json','x20_settlement.json')
stamp=datetime.fromisoformat

def sha(data):
    return hashlib.sha256(data).hexdigest()

def predict(q,boats,lists):
    """Inputs are restricted to saved probabilities, pre-race features and ranked tickets."""
    fixed,free,joint=lists
    base=fixed[:1] if set(fixed[:2])==set(free[:2]) else free[:2] if fixed[0]==free[0] else [fixed[0],free[0]]
    n=len(base)
    mass=defaultdict(float)
    for t,p in zip(T,q):
        for j,lane in enumerate(t):mass[j,lane]+=p
    if not boats:context='missing'
    elif any(b['course']!=int(k) for k,b in boats.items()):context='shift'
    elif mass[0,'1']>=.5:context='strong1' if boats['1']['ex_rank']<=3 else 'conflict1'
    else:context='open'
    boost={l:.08*(3.5-b['ex_rank'])+.06*(b['national3']-5)+.03*(b['motor3']-5)-.025*b['st_bucket'] for l,b in boats.items()}
    form=[p*math.exp(sum(w*boost.get(l,0) for l,w in zip(t,(1,.7,.4)))) for t,p in zip(T,q)]
    pos=[math.prod(mass[j,l] for j,l in enumerate(t)) for t in T]
    def ranked(weights):
        return [T[i] for i in sorted(range(120),key=lambda i:-weights[i])[:8]]
    full=dict(fixed=fixed,free=free,joint=joint,form=ranked(form),position=ranked(pos))
    votes=Counter()
    for tickets in full.values():
        for i,t in enumerate(tickets):votes[t]+=8-i
    order=sorted(votes,key=lambda t:(-votes[t],-q[T.index(t)],t))
    picks={k:v[:n] for k,v in full.items()}
    picks.update(x20=base,ensemble=order[:n])
    return context,picks

def score(picks,actual,payout,refunded):
    ref=set(map(str,refunded))
    return {name:[100*len(ts),payout if actual in ts else 0,100*sum(bool(set(t)&ref) for t in ts),
                  set(ts)!=set(picks['x20'])] for name,ts in picks.items()}

def load_day(folder,write,version):
    target=folder/'x20_context_cache_v1.json'
    previous=json.loads(target.read_text()) if target.exists() else {}
    signature=[sha((folder/f).read_bytes()) for f in FILES]
    if previous.get('version')!=version:previous={}
    if previous.get('signature')==signature:return previous
    rows,axes,results=[json.loads((folder/f).read_text())['races'] for f in FILES]
    by_key={a['key']:a for a in axes}
    timing={r['key']:r for r in results if r['status']=='settled'}
    data={};missing=Counter()
    for row in rows:
        k=row['key'];a=by_key.get(k);r=timing.get(k)
        if not a or not r or any(row[h]!=a[h] or row[h]!=r[h] for h in ('prediction_sha256','result_sha256')):
            missing['unpaired']+=1
            continue
        cut=stamp(r['cutoff'])
        seconds=(cut-stamp(r['calculated_at'])).total_seconds()
        if seconds<=0 or stamp(row['result_at'])<cut or str(cut.date())!=folder.name:
            missing['time']+=1
            continue
        source=[row['prediction_sha256'],row['result_sha256'],row['entry_sha256'],row['preview_sha256'],r['cutoff'],seconds,row['result_at']]
        lists=[a['results'][m+'_8']['tickets'] for m in ('A_fixed','E_unrestricted','D_joint')]
        fingerprint=sha(json.dumps([source,lists,row['boats'],row['q'],row['actual'],row['payout'],row['refunded']],sort_keys=True).encode())
        prior=previous.get('data',{}).get(k,{})
        if prior.get('hash')==fingerprint:
            data[k]=prior
            continue
        context,picks=predict(row['q'],row['boats'],lists)
        if any(len(p)!=len(set(p)) or len(p)!=len(picks['x20']) for p in picks.values()):
            raise ValueError('ticket count mismatch')
        scores=score(picks,row['actual'],row['payout'],row['refunded'])
        data[k]=dict(hash=fingerprint,context=context,scores=scores,cutoff=r['cutoff'],strict=seconds>=540,
                     result_at=row['result_at'],refund=bool(row['refunded']))
    cache=dict(signature=signature,version=version,data=data,missing=dict(missing),available=len(rows))
    write(target,cache)
    return cache

def choose(training):
    # Cap winning payout at 3,000 yen per hit for fitting only.
    def utility(rows,m):
        return sum(min(3000,r['scores'][m][1])-r['scores'][m][0] for r in rows)/len(rows)
    global_scores={m:utility(training,m) for m in MODES}
    winner=max(MODES,key=global_scores.get)
    mapping={}
    for c in ('strong1','conflict1','shift','open','missing'):
        local=[r for r in training if r['context']==c]
        if len(local)<25:best=winner
        else:
            best=max(MODES,key=lambda m:len(local)*utility(local,m)+40*global_scores[m])
        mapping[c]=dict(n=len(local),method=best)
    return winner,mapping

def summarize(rows):
    details={m:metrics([r['scores'][m] for r in rows]) for m in ('x20','adaptive','ensemble','global','rule')}
    counts=Counter(r['method'] for r in rows)
    return dict(metrics=details,selection=dict(counts))

def run(root,write):
    version=sha(Path(__file__).read_bytes())
    days={};coverage={}
    for f in sorted(root.glob('20??-??-??/'+FILES[0])):
        day=f.parent.name
        if not all((f.parent/n).exists() for n in FILES):
            coverage[day]={'missing_file':True}
            continue
        cache=load_day(f.parent,write,version)
        days[day]=list(cache['data'].values())
        coverage[day]=dict(available=cache['available'],paired=len(days[day]),skipped=cache['missing'])
    training=[r for day in TRAIN for r in days.get(day,[]) if not r['refund'] and stamp(r['result_at'])<stamp(TEST+'T00:00:00+09:00')]
    report=dict(research_only=True,retrospective=True,production_eligible=False,policy='context-trial-v1',version=version,
                coverage=coverage,training_dates=list(TRAIN),training_n=len(training),holdout_start=FUTURE)
    if all(days.get(d) for d in TRAIN) and training:
        winner,mapping=choose(training)
        report.update(global_method=winner,mapping=mapping,rule=RULE)
        groups=defaultdict(list)
        for day,rows in days.items():
            if day<TEST:continue
            phase='exploration' if day<FUTURE else 'holdout'
            for r in rows:
                m=mapping[r['context']]['method']
                scores=dict(r['scores'],adaptive=r['scores'][m])
                scores['global']=r['scores'][winner]
                scores['rule']=r['scores'][RULE[r['context']]]
                trial=dict(r,method=m,scores=scores)
                for key in (day,phase,phase+'/'+r['context']):groups[key].append(trial)
                if r['strict']:groups[phase+'/at_least_9min'].append(trial)
        report['groups']={k:summarize(sorted(v,key=lambda r:r['cutoff'])) for k,v in groups.items()}
    target=root/'x20_context_trial_v1.json'
    if not target.exists() or json.loads(target.read_text())!=report:write(target,report)
    return report

def selftest():
    q=[1/120]*120
    for free,n in [(T[:8],1),(T[1:9],2),([T[0]]+T[2:9],2)]:
        c,p=predict(q,{},[T[:8],free,T[:8]])
        assert c=='missing' and all(len(set(x))==n for x in p.values())
        s=score(p,'123',420,[4])
        assert s['x20'][1]==420 and s['x20'][0]==100*n
    assert score({'x20':['123','124']},'123',420,[4])['x20']==[200,420,100,False]
