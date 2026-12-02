import json, re, sys
from pathlib import Path
from datetime import datetime

root=Path(sys.argv[1])
result={}
for f in sorted((root/'results').glob('*.json')):
    x=json.loads(f.read_text())
    if x.get('status')!='confirmed':continue
    refund=next((t for t in x.get('tables',[]) if t and t[0] and t[0][0]=='返還'),[])
    if any(str(v).strip() for r in refund[1:] for v in r):continue
    rows=next((t for t in x.get('tables',[]) if t and t[0] and t[0][0]=='勝式'),[])
    kinds={}; last=''
    for row in rows[1:]:
        if len(row)<3:continue
        if row[0]:last=row[0]
        if not row[1] or not row[2]:continue
        combo='-'.join(re.findall(r'[1-6]',row[1]))
        pay=re.sub(r'\D','',row[2])
        if combo and pay:
            kinds.setdefault(last,[]).append({'combo':combo,'pay':int(pay),'pop':row[3] if len(row)>3 else ''})
    result[f.stem]=kinds
def summarize(kind,select,keys):
    n=h=p=0
    for key in keys:
        rows=result.get(key,{}).get(kind,[])
        ticket=select(key,rows) if rows else None
        if ticket is None:continue
        n+=1
        amount=sum(r['pay'] for r in rows if r['combo']==ticket)
        h+=bool(amount);p+=amount
    return {'n':n,'hits':h,'stake':100*n,'payout':p,'profit':p-100*n,'hit_rate':h/n if n else None,'roi':p/(100*n) if n else None}
baseline={}
for kind,ticket in [('単勝','1'),('2連複','1-2'),('2連単','1-2'),('3連複','1-2-3'),('3連単','1-2-3')]:
    baseline[kind+' '+ticket]=summarize(kind,lambda k,r,t=ticket:t,result)
def favorite(o):
    return min(((float(v),k) for k,v in o.items() if isinstance(v,(int,float)) and v>0),default=(0,None))[1]
closing={}
for f in (root/'closing').glob('*/odds3f.json'):
    x=json.loads(f.read_text())
    if x.get('status')=='saved':
        closing[f.parent.name]=favorite(x.get('odds',{}))
pre={}
for f in (root/'snapshots').glob('*.json'):
    for x in json.loads(f.read_text()).get('races',[]):
        o=x.get('odds_2f',{})
        if not o.get('pairs') or not x.get('deadline_jst') or not o.get('fetched_at'):continue
        if datetime.fromisoformat(o['fetched_at'])>=datetime.fromisoformat(root.name+'T'+x['deadline_jst']+':00+09:00'):continue
        pre[f"{x['venue']:02}-{x['race']:02}"]=favorite(o['pairs'])
out={'date':root.name,'input_commit':'90f8b9f83ac1a88c0555507eb882b60c5e5ee173','result_files':len(list((root/'results').glob('*.json'))),'eligible_results':len(result),'baseline':baseline,'closing_favorite':summarize('3連複',lambda k,r:closing[k],closing),'closing_fixed123':summarize('3連複',lambda k,r:'1-2-3',closing),'predeadline_2f_favorite':summarize('2連複',lambda k,r:pre[k],pre),'predeadline_2f_fixed12':summarize('2連複',lambda k,r:'1-2',pre),'predeadline_selected':pre,'warning':'Closing odds comparison is retrospective only; not a pre-deadline model. No training on same-day outcomes. Exclude refunds and missing results.'}
out['by_venue']={}
names=['桐生','戸田','江戸川','平和島','多摩川','浜名湖','蒲郡','常滑','津','三国','びわこ','住之江','尼崎','鳴門','丸亀','児島','宮島','徳山','下関','若松','芦屋','福岡','唐津','大村']
schedule=json.loads((root/'schedule.json').read_text())['races']
for code in sorted({k[:2] for k in schedule}):
    keys=[k for k in result if k.startswith(code+'-')]
    ck=[k for k in closing if k.startswith(code+'-')]
    pk=[k for k in pre if k.startswith(code+'-')]
    out['by_venue'][code]={'name':names[int(code)-1],'scheduled':sum(k.startswith(code+'-') for k in schedule),'eligible':len(keys),'baseline':{kind+' '+ticket:summarize(kind,lambda k,r,t=ticket:t,keys) for kind,ticket in [('単勝','1'),('2連複','1-2'),('2連単','1-2'),('3連複','1-2-3'),('3連単','1-2-3')]},'closing_favorite':summarize('3連複',lambda k,r:closing[k],ck),'predeadline_2f_favorite':summarize('2連複',lambda k,r:pre[k],pk)}
out['source_recovery']=json.loads((root/'result_recovery.json').read_text())
out['excluded_confirmed']=out['source_recovery']['confirmed']-len(result)
Path('day-backtest-20261202.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
