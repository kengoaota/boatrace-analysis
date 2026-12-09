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
def run(a):
    now=datetime.datetime.now(JST)
    for d in [now.date()-datetime.timedelta(days=1),now.date()]:
        day=str(d);latest,_=get(a.forecasts,f'{day}/x20_latest.json')
        if not latest or latest.get('date')!=day:continue
        folder=a.out/day;target=folder/'x20_settlement.json'
        previous=json.loads(target.read_text()) if target.exists() else {}
        rows={r['key']:r for r in previous.get('races',[]) if r.get('status') in ('settled','cancelled')}
        pending=[]
        for p in latest['races']:
            if p.get('status')!='saved':continue
            key=p['key'];cut=stamp(p['cutoff']);rev=cut.strftime('%H%M')
            try:
                full,ph=get(a.forecasts,f'{day}/x20_predictions/{key}/{rev}/X20_60d_venue_frozen.json')
                raw,rh=get(a.live,f'live/{day}/results/{key}.json')
                if not full:raise ValueError('immutable prediction file missing')
                if not raw:
                    schedule,_=get(a.live,f'live/{day}/schedule.json')
                    race=(schedule or {}).get('races',{}).get(key,{})
                    if now<cut:reason='before cutoff'
                    elif race.get('status')=='result_posted':reason='official index posted; detail not yet verified'
                    else:reason='awaiting official result publication'
                    raise ValueError(reason)
                if full['key']!=key or full['cutoff']!=p['cutoff'] or cut.date()!=d:raise ValueError('race identity mismatch')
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
        if out!=previous:write(target,out)
        print(json.dumps({'date':day,'saved':out['saved'],'pending':len(pending),'metrics':out['metrics']},ensure_ascii=False))
def selftest():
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
    print('X20 settlement tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--forecasts');p.add_argument('--live');p.add_argument('--out',type=Path);a=p.parse_args()
    if a.self_test:selftest()
    else:run(a)
