"""Settle only after the retrospective tickets have been frozen."""
from pathlib import Path
import json,re,hashlib,csv
from datetime import datetime
from collections import Counter,defaultdict
D=Path('sidecar');D.mkdir(exist_ok=True)
tot=Counter();checks=Counter();hashes={};pays=defaultdict(list);mrows=0;scheduled=0;daycounts={}
names='桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村'.split()
def read(p):return json.loads(p.read_bytes()) if p.exists() else {}
for i in range(1,13):
    day='2026-12-%02d'%i
    f=D/(day+'.json')
    doc=read(f);assert doc['retrospective'] and not doc['production_eligible'] and doc['date']==day
    root=Path('cache/boatrace-live/live')/day
    sch=read(root/'schedule.json')['races'];scheduled+=len(sch)
    research=Path('cache/research-independent-live')/day
    orig={r['key']:r['methods'] for r in read(research/'latest.json').get('races',[])}
    x20={r['key']:r for r in read(research/'x20_latest.json').get('races',[])}
    checks.update(doc['checks'])
    mrows+=len(doc['rows']);daycounts[day]=len(doc['rows'])
    for k,x in doc['rows'].items():
        cut=datetime.fromisoformat(x['cutoff'])
        assert cut.strftime('%Y-%m-%d %H:%M')==day+' '+sch[k]['deadline_jst']
        for key in ('entry_at','ex_at','odds_at','x_at','q_at'):
            if key in x and x[key]!='replay':assert datetime.fromisoformat(x[key])<cut
        raw=read(root/'results'/(k+'.json'))
        if raw:assert (raw['venue'],raw['race'])==tuple(map(int,k.split('-')))
        tables=raw.get('tables',[])
        valid=raw.get('status')=='confirmed' and not any(any(row) for t in tables if t and t[0]==['返還'] for row in t[1:])
        for m,t in x['add'].items():
            assert orig.get(k,{}).get(m,{}).get('status')!='saved'
            a=x20.get(k,{})
            if m=='I':assert not a.get('optimized_i')
            if m in ('8old','8high'):
                old=a.get('production_axis8') or {}
                assert not old or bool(old.get('odds_used'))!=(m=='8high')
                assert len(t)==len(set(t))==8
                if m=='8high':assert min(x['odds'][z] for z in t)>=max(x['odds'][z] for z in x['odds'] if z not in t)
            else:t=[t]
            assert all(re.fullmatch('[1-6]{3}',z) and len(set(z))==3 for z in t)
            tot[m]+=1
            if not valid:continue
            for market in ['3連単']+(['3連複'] if m not in ('8old','8high','I','QX') else []):
                win=[z for tab in tables for z in tab if len(z)>=3 and z[0]==market]
                if len(win)!=1:continue
                w=re.sub(r'\D','',win[0][1]);p=int(re.sub(r'\D','',win[0][2]))
                if len(w)!=3 or p<100:continue
                hit=w in t if market=='3連単' else sorted(w)==sorted(t[0])
                for v in ['全国',names[int(k[:2])-1]]:pays[v,market,m].append(p if hit else 0)
    hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    out=D/f.name
    if out.exists():assert out.read_bytes()==f.read_bytes()
    else:out.write_bytes(f.read_bytes())
with (D/'scores.csv').open('w',encoding='utf-8-sig') as fh:
    writer=csv.writer(fh);writer.writerow(['会場','券種','方式','精算R','的中','的中率%','仮想購入','払戻','純損益','回収率%','最高払戻1件除外後%'])
    for (v,market,m),a in sorted(pays.items(),key=lambda x:(x[0][0]!='全国',x[0])):
        n=len(a);cost=800 if m.startswith('8') else 100
        h=sum(p>0 for p in a)
        row=[v,market,m,n,h,round(100*h/n,2),n*cost,sum(a),sum(a)-n*cost,round(100*sum(a)/(n*cost),2),round(100*(sum(a)-max(a))/((n-1)*cost),2) if n>1 else '']
        writer.writerow(row)
        if v=='全国' and market=='3連単':print(row)
meta=dict(races_with_additions=mrows,scheduled=scheduled,daycounts=daycounts,total=sum(tot.values()),counts=tot,checks=checks,sha256=hashes)
(D/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
print(mrows,scheduled,sum(tot.values()),tot,daycounts,sum(checks.values()),{k:v for k,v in checks.items() if 'different'in k})
