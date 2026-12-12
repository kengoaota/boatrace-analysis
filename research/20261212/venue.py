"""Run beside boatrace-live/ and research-independent-live/ checkouts. Python 3.10+."""
import sys
plain='--plain' in sys.argv
import json,re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
def read(p):
    if p.exists(): return json.loads(p.read_bytes())
    return {}
def clean(t):
    t=(t or '').replace('-','')
    return t if re.fullmatch('[1-6]{3}',t) and len(set(t))==3 else ''
def trio(t):return ''.join(sorted(t))
def stats(a,cost=100):
    n=len(a)
    if not n:return {}
    return dict(n=n,hits=sum(x>0 for x in a),hit=round(sum(x>0 for x in a)*100/n,2),roi=round(100*sum(a)/cost/n,2),net=sum(a)-n*cost,trim=round(100*(sum(a)-max(a))/cost/(n-1),2) if n>1 else 0)
rows=[]
for i in range(5,13):
    day=f'2026-12-{i:02}'
    b=Path('boatrace-live/live')/day
    r=Path('research-independent-live')/day
    sched=read(b/'schedule.json')['races']
    data=defaultdict(dict)
    for name,path in [('base',b/'trifecta_latest.json'),('flex',b/'flexible_market_trifecta_latest.json'),('free',b/'odds_free_trifecta_latest.json'),('ex14',b/'exhibition14_dual_latest.json'),('X20',r/'x20_latest.json'),('research',r/'latest.json')]:
        src=read(path)
        if not src:continue
        assert src['date']==day
        for x in src['races']:
            k=x['key']
            cut=datetime.fromisoformat(x['cutoff'])
            if cut.date().isoformat()!=day or sched[k]['deadline_jst']!=cut.strftime('%H:%M'):continue
            def add(m,v,t,u=None):
                if not v.get('calculated_at') or v.get('status','saved')!='saved':return
                at=datetime.fromisoformat(v['calculated_at'])
                if at.date()!=cut.date() or at>=cut:return
                if clean(t):data[k][m]=clean(t)
                if clean(u):data[k]['3F/'+m]=trio(clean(u))
            if name=='research':
                for m,v in x['methods'].items():add(m,v,v.get('trifecta'),v.get('trio'))
            elif name in ('ex14','X20'):
                add(name,x,x.get('trifecta'),x.get('trio'))
                for m in ['optimized_i','adaptive_one']:
                    v=x.get(m) or {}
                    add(m,v,v.get('ticket'))
                a=x.get('production_axis8') or {}
                if a and datetime.fromisoformat(a['calculated_at'])<cut:data[k]['basket']=a
            else:
                for m,v in x.get('methods',{}).items():add(name+'/'+m,x,v.get('combination'),v.get('trio_combination'))
    for k in sched:
        res=read(b/'results'/(k+'.json'))
        if res.get('status')!='confirmed':continue
        assert (int(res['venue']),int(res['race']))==tuple(map(int,k.split('-')))
        tables=res['tables']
        if any(any(row) for t in tables if t and t[0]==['返還'] for row in t[1:]):continue
        def payout(kind):
            a=[z for t in tables for z in t if z and z[0]==kind]
            if len(a)==1:return re.sub(r'\D','',a[0][1]),int(re.sub(r'\D','',a[0][2]))
            return '',0
        w,p=payout('3連単')
        u,q=payout('3連複')
        if clean(w) and p:rows.append((i,k,data[k],w,p,trio(u),q))
names='桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村'.split()
def metrics(a,cost=100):
    return stats(a,cost) or dict(n=0,hits=0,roi=None,net=0,trim=None)
def score(v,kind):
    rs=[]
    for i,k,d,w,p,u,q in rows:
        if k[:2]!=v:continue
        if kind=='3F' and not q:continue
        f=kind=='3F'
        m={key[3:] if f else key:val for key,val in d.items() if key.startswith('3F/')==f and key not in ['basket','adaptive_one','optimized_i']}
        if not m:continue
        if 'Q' in m:
            t=m['Q']
            z=m.get('X20',t)
            m['QX']=z if (len(set(z)&set(t))>=2 if f else z[0]==t[0]) else t
        default=next((m[key] for key in ['Q' if plain else 'QX','ex14','base/current','free/current','flex/current','E_venue','X20'] if key in m),None)
        if not default:continue
        m['national']=default
        y,c=(u,q) if f else (w,p)
        rs.append((i,k,{key:c if t==y else 0 for key,t in m.items()}))
    def pick(day):
        hist=[r for r in rs if r[0]<day]
        cand={}
        for key in sorted({k for i,k,d in hist for k in d}-{'national','QX'}):
            shared=[(i,d[key],d['national']) for i,k,d in hist if key in d]
            if len(shared)<16 or len(set(i for i,x,y in shared))<2:continue
            a=metrics([x for i,x,y in shared])
            b=metrics([y for i,x,y in shared])
            if a['hits']<3 or any(a[j]<=b[j] for j in ['hits','roi','trim']):continue
            gain=sum(min(x,1500)-min(y,1500) for i,x,y in shared)/(len(shared)+24)
            if gain>0:cand[key]=dict(gain=round(gain,4),local=a,reference=b)
        return max(cand,key=lambda k:cand[k]['gain'],default='national'),cand
    choices={i:pick(i)[0] for i in range(6,14)}
    out={}
    for label,start in [('rolling',6),('last',12)]:
        a=[];b=[];active=[]
        for i,k,d in rs:
            if i<start:continue
            s=choices[i]
            a.append(d.get(s,d['national']))
            b.append(d['national'])
            if s!='national' and s in d:active.append((i,s,a[-1],b[-1]))
        out[label]=dict(local=metrics(a),reference=metrics(b),active=len(active),changed_only=metrics([r[2] for r in active]),matched=metrics([r[3] for r in active]))
    out.update(choices=choices,fit=pick(13)[1],all_methods={k:metrics([d[k] for _,_,d in rs if k in d]) for k in sorted({k for _,_,d in rs for k in d})})
    return out
out={}
for j,name in enumerate(names,1):
    v=f'{j:02}'
    rec=out[name]={kind:score(v,kind) for kind in ['3T','3F']}
    bs=[(d['basket'],w,p) for i,k,d,w,p,u,q in rows if k[:2]==v and 'basket' in d and d['basket'].get('odds_used')]
    rec['8']={str(n):metrics([p if w in (a['tickets12'][:8-n]+a['tickets12'][12-n:]) else 0 for a,w,p in bs],800) for n in range(9)}
    a=rec['3T'];z=a['rolling'];l=a['last']
    print(name,a['all_methods'].get('national',{}).get('n'),z['active'],z['reference']['roi'],z['local']['roi'],a['choices'][12],l['local']['n'],l['reference']['roi'],l['local']['roi'],a['choices'][13],rec['3F']['choices'][13])
for kind in ('3T','3F'):
    for label in ('rolling','last'):
        for col in ('local','reference','changed_only','matched'):
            s=[r[kind][label][col] for r in out.values()]
            n,h,p=[sum(x[k] for x in s) for k in ('n','hits','net')]
            print(kind,label,col,n,h,p,round(100+p/n,2) if n else None)
json.dump(out,open('venues_plain.json' if plain else 'venues.json','w'),ensure_ascii=False,indent=1)
def fmt(x):
    return '—' if x==None else f'{x:.1f}%'
def method(key):
    return {'national':'共通','free/current':'オッズなし現行','base/previous':'従来','ex14':'展示14'}.get(key,key.split('_')[0])
with open('plain.md' if plain else 'venue.md','w') as file:
    def line(s=''): print(s,file=file)
    line('# 2026年12月 会場別の仮想購入検証　'+('通常Q基準' if plain else 'Q＋X20基準'))
    line()
    line('12月5日からの保存予想を使用。6〜12日の各日について前日までの同じ会場で2日以上、共通16レース以上、3的中以上の方式から選択。的中数、回収率、最高払戻1件を除いた回収率のすべてが共通方式を上回り、1件の払戻を1,500円に制限した場合も改善する方式を候補とした。順位は制限後の差額÷（件数＋24）。成績は実際の払戻で集計。1点100円。返還あり、未確定、予想未保存は対象外。')
    line()
    line('共通方式は'+('通常Q。' if plain else 'QとX20の1着予想が一致した場合はX20、それ以外はQ。3連複では2艇以上の一致でX20。Q＋X20の組み合わせ自体は9〜11日のデータを参照しているため期間全体の結果は参考値。')+'Q欠測時は展示14、現行、オッズなし現行、柔軟現行、E、X20の順で補完。会場別の候補が未保存の場合も共通方式を使用。候補列は12日終了時に選定した次回検証用で、過去の成績とは区別する。')
    for kind,title in [('3T','3連単'),('3F','3連複')]:
        for label,period in [('rolling','6〜12日'),('last','12日単日')]:
            line();line('## '+title+'　'+period);line()
            line('|会場|対象R|会場別方式使用R|共通回収率|切替後回収率|的中|純損益 円|最高払戻除外|次回候補|')
            line('|---|---:|---:|---:|---:|---:|---:|---:|---|')
            for n,r in out.items():
                a=r[kind][label];s=a['local'];m=method(r[kind]['choices'][13]) if r[kind]['all_methods'] else '資料なし'
                line(f"|{n}|{s['n']}|{a['active']}|{fmt(a['reference']['roi'])}|{fmt(s['roi'])}|{s['hits']}|{s['net']:+,}|{fmt(s['trim'])}|{m}|")
    line();line('## 本番8点　12日高オッズ版のみ');line()
    line('1レース800円。高4低4と低8は同じ12候補から選び直した参考値。翌日の検証は未実施。')
    line();line('|会場|対象R|本番的中|高8|高4低4|低8|');line('|---|---:|---:|---:|---:|---:|')
    for n,r in out.items():
        a=r['8'];s=a['0']
        line(f"|{n}|{s['n']}|{s['hits']}|{fmt(s['roi'])}|{fmt(a['4']['roi'])}|{fmt(a['8']['roi'])}|")
