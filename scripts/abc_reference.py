"""Untimed annual scenario and separate frozen 5-method evaluation."""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
import hashlib, gzip, itertools, json, math

D='123456'
PARAM={'A':(.45,.70,.45,.55),'B':(.55,.75,.45,.55),'C':(.55,.75,.50,.70)}
def read(path):return json.loads(Path(path).read_bytes())
def gz(path):return json.loads(gzip.decompress(next(Path(path).rglob('rows.json.gz')).read_bytes()))
def rid(r):return r['day'],f"{int(r['venue']):02}-{int(r['race']):02}"
axes={rid(r):r for r in gz('axis')}
mass={rid(r):r for r in gz('confidence') if r['group']=='baseline_12_to_8'}
stats=defaultdict(lambda:defaultdict(Counter))
counts=Counter()
monthly=defaultdict(Counter)
root=Path('abc-2026')
root.mkdir(exist_ok=True)
out=gzip.open(root/'trace.jsonl.gz','wt')
def test(group,day,key,p,b,bp,bi,e,ep,ei,win,pay,old=None):
    picks={'all':sorted(t+l for t in p for l in D if l not in t)}
    for name,(a,i,c,j) in PARAM.items():
        picks[name]=[t for t in picks['all'] if
            all(l in t[:2] or (bp<a and bi[l]<i) for l in b)
            and all(l not in t or (ep<c and ei[l]<j) for l in e)]
    if old:picks['saved8']=old
    for name,ts in picks.items():
        assert len(ts)==len(set(ts))
        hit=win in ts
        for part in ('total',day[:7],'venue'+key[:2]):
            s=stats[group+'/'+name][part]
            s.update(n=1,bet=int(bool(ts)),hits=int(hit),stake=len(ts)*100,paid=pay*hit,big_hit=int(hit and pay>=10000))
            s['largest']=max(s['largest'],pay*hit)
    out.write(json.dumps([group,day,key,p,b,bp,bi,e,ep,ei,picks,win,pay],separators=(',',':'))+'\n')

def result(stadiums,day,key):
    v,n=map(int,key.split('-'))
    try:
        r=stadiums[str(v)]['races'][str(n)]['result']
        if (r['date'],r['stadium_number'],r['race_number'])!=(day,v,n):return
        if r['refunds'] or len(r['payouts']['trifecta'])!=1:return
        po=r['payouts']['trifecta'][0]
        win=po['combination'].replace('-','')
        pay=po['amount']
        racers=r['racers']
        if sorted(int(x['place_number']) for x in racers.values())!=list(range(1,7)):return
        if sorted(int(x['entry_number']) for x in racers.values())!=list(range(1,7)):return
        actual=''.join(str(x['entry_number']) for x in sorted(racers.values(),key=lambda x:int(x['place_number']))[:3])
        if actual==win and type(pay)==int and pay>0:return win,pay
    except (AttributeError,IndexError,KeyError,TypeError,ValueError):return

def top(d):return sorted(d,key=lambda t:(-d[t],t))[:5]
manifest=read('reference-books/supplement-2026/manifest.json')
for day,info in sorted(manifest.items()):
    races={}
    for folder,k in [('2026','base_sha256'),('supplement-2026','extra_sha256')]:
        if not info.get(k):continue
        raw=Path(f'reference-books/{folder}/{day}.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==info[k]
        races.update(json.loads(raw)['races'])
    file=Path('results/docs/v1/2026/'+day.replace('-','')+'.json')
    stadiums=read(file)['programs']['stadiums'] if file.exists() else {}
    for key,o in races.items():
        if not all(o['complete'].values()):continue
        counts['complete']+=1
        outcome=result(stadiums,day,key)
        if not outcome:
            counts['missing_result_file' if not file.exists() else 'unverified_or_nonstandard']+=1
            continue
        win,pay=outcome
        counts['settled']+=1
        q={t.replace('-',''):1/v for t,v in o['trifecta'].items()}
        norm=sum(q.values())
        pair=defaultdict(float)
        inside={l:0. for l in D}
        joint=defaultdict(float)
        for t,v in q.items():
            w=v/norm
            pair[t[:2]]+=w
            for l in t:inside[l]+=w
            for z in itertools.combinations(sorted(t),2):joint[''.join(z)]+=w
        outside={l:1-inside[l] for l in D}
        p=sorted(set(top(pair))&set(top({t.replace('-',''):1/v for t,v in o['exacta'].items()})))
        counts['pair_in_top5_intersection']+=int(win[:2] in p)
        e=top(outside)[:2]
        b=list(top({z:v for z,v in joint.items() if not set(e)&set(z)})[0])
        bp=joint[''.join(b)]
        ep=1-sum(inside[l] for l in e)+joint[''.join(sorted(e))]
        test('market',day,key,p,b,bp,inside,e,ep,outside,win,pay)
        row=axes.get((day,key))
        m=mass.get((day,key))
        if row and m:
            if ''.join(map(str,row['actual']))!=win:
                counts['history_mismatch']+=1
                continue
            saved=row['variants']['baseline']
            b=list(map(str,saved['axis']))
            e=list(map(str,saved['excluded']))
            old=[''.join(map(str,t)) for t in saved['tickets8']]
            test('historical',day,key,p,b,m['axis_mass'],inside,e,m['exclusion_mass'],outside,win,pay,old)
assert counts['complete']==52184 and counts['settled']>0
day='2026-12-14'
live=Path('live-data/live')/day
xs={x['key']:x for x in read('x20/'+day+'/x20_latest.json')['races']}
for a in read(live/'exacta_latest.json')['races']:
    key=a['key']
    x=xs.get(key,{})
    b=x.get('production_axis8')
    e=x.get('exclusion24')
    methods=list(a['methods'].values())+[x.get('research_exacta_x20')]
    if not b or not e or len(methods)!=5 or x.get('status')!='saved' or a['cutoff']!=x['cutoff']:continue
    if any(not y or y.get('retrospective') or len(y.get('ranked',[]))<5 for y in methods):continue
    if not all(datetime.fromisoformat(y['calculated_at'])<datetime.fromisoformat(a['cutoff']) for y in methods+[x,b]):continue
    counts['live_five']+=1
    file=live/'results'/(key+'.json')
    if not file.exists():continue
    resultrow=read(file)
    if resultrow['status']!='confirmed':continue
    tables=resultrow['tables']
    if any(any(r) for r in tables[3][1:]):continue
    row=tables[2][1]
    if row[0]!='3連単':continue
    win=''.join(i for i in row[1] if i in D)
    pay=int(''.join(i for i in row[2] if i.isdigit()))
    if len(set(win))!=3 or len(win)!=3:continue
    vs=Counter(t for y in methods for t in set(z['combination'].replace('-','') for z in y['ranked'][:5]))
    p=sorted(t for t,n in vs.items() if n>=4)
    ei={str(y['lane']):y['probability'] for y in e['excluded']}
    subset='fit8' if key in '02-10 06-12 03-12 20-03 22-12 12-05 15-06 20-09'.split() else 'later'
    for group in ('live',subset):
        test(group,day,key,p,list(map(str,b['lanes'])),b['probability'],b['individual_top3'],list(ei),e['joint_probability'],ei,win,pay,b['tickets'])
out.close()
for parts in stats.values():
    for s in parts.values():
        s['profit']=s['paid']-s['stake']
        s['roi']=round(100*s['paid']/s['stake'],2) if s['stake'] else None
        s['hit_pct']=round(100*s['hits']/s['bet'],2) if s['bet'] else None
report=dict(parameters=PARAM,counts=counts,summary={k:v['total'] for k,v in stats.items()},
 notes=['Reference market: one untimed snapshot, direct and trifecta marginal top-five intersection. Joint and individual probabilities from normalized inverse trifecta quotes.',
 'Historical comparison: stored baseline pairs, six-model diagnostic joint masses, market individual probabilities. Neither proxy reproduces X20 or two distinct timestamps.',
 'Turnmark identity checked six normal finishers with one verified trifecta payout, no refunds. Missing outcomes excluded. Empty ticket sets cost zero. Hit rate per bet race.',
 'Live: 4/5 saved methods before cutoff. fit8 is development data. Later means outside fit8, not proof of prospective publication. No production changes.'])
for name,data in [('summary',report),('breakdown',stats)]:
    (root/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2))
print(counts)
