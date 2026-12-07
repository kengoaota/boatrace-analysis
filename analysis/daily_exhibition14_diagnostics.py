import sys,json,re,unicodedata
from pathlib import Path
from collections import Counter,defaultdict
d=json.loads(Path(sys.argv[1]).read_text());live=Path(sys.argv[2]);assert d['total']['n']==883
def nums(x):return tuple(map(int,re.findall('[1-6]',unicodedata.normalize('NFKC',str(x)))))
def actual(raw):
    a=set()
    for table in raw.get('tables',[]):
        active=False
        for r in table:
            if len(r)<3:continue
            if r[0]:active=unicodedata.normalize('NFKC',r[0]).strip()=='3連単'
            if active:
                n=nums(r[1])
                if len(n)==len(set(n))==3:a.add(n)
    return next(iter(a)) if len(a)==1 else None
rows=[];excluded=Counter()
for r in d['rows']:
    raw=json.loads((live/r['day']/'results'/f"{r['venue']:02}-{r['race']:02}.json").read_text())
    p=nums(r['prediction']);a=actual(raw)
    if r['refunds']:excluded['refund']+=1;continue
    if not a:excluded['ambiguous_result']+=1;continue
    assert int(p==a)==r['hit3t'] and int(set(p)==set(a))==r['hit3f']
    rows.append(dict(**r,p=p,a=a,overlap=len(set(p)&set(a)),first=p[0]==a[0]))
def stats(rr):
    n=len(rr);t=sum(r['paid3t'] for r in rr);f=sum(r['paid3f'] for r in rr)
    return dict(n=n,first_hits=sum(r['first'] for r in rr),hits3t=sum(r['hit3t'] for r in rr),hits3f=sum(r['hit3f'] for r in rr),overlap=dict(Counter(r['overlap'] for r in rr)),stake=n*200,paid=t+f,profit=t+f-n*200,roi=round((t+f)/(2*n),2) if n else None,roi3t=round(t/n,2) if n else None,roi3f=round(f/n,2) if n else None)
def group(key):
    g=defaultdict(list)
    for r in rows:g[key(r)].append(r)
    return {str(k):stats(v) for k,v in sorted(g.items())}
lanes={str(l):dict(predicted_first=sum(r['p'][0]==l for r in rows),actual_first=sum(r['a'][0]==l for r in rows),first_correct=sum(r['p'][0]==r['a'][0]==l for r in rows),predicted_top3=sum(l in r['p'] for r in rows),actual_top3=sum(l in r['a'] for r in rows),top3_correct=sum(l in r['p'] and l in r['a'] for r in rows)) for l in range(1,7)}
pairs=Counter((next(iter(set(r['p'])-set(r['a']))),next(iter(set(r['a'])-set(r['p'])))) for r in rows if r['overlap']==2)
patterns=Counter('exact' if r['p']==r['a'] else 'all_three_wrong_order' if r['overlap']==3 else 'two_match_first_correct' if r['overlap']==2 and r['first'] else 'two_match_first_wrong' if r['overlap']==2 else 'at_most_one_match' for r in rows)
out=dict(original=d['total'],diagnosed=stats(rows),excluded=dict(excluded),daily=group(lambda r:r['day']),venues=group(lambda r:r['venue']),lane_first=lanes,first_confusion=[[sum(r['p'][0]==p and r['a'][0]==a for r in rows) for a in range(1,7)] for p in range(1,7)],patterns=dict(patterns),swap_counts=[dict(excluded_lane=p,missing_lane=a,n=n) for (p,a),n in pairs.most_common()],limitations=['descriptive only; not causal','refund and ambiguous results excluded','cannot isolate exhibition effect from stored predictions alone'])
Path('daily-exhibition14-diagnostics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
