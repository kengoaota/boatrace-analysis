"""Limited two-race personal research sample. No bulk harvesting or invented values."""
import json,time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError,URLError
from datetime import datetime, timezone

out={'scope':'two races only; actual public odds sample, no bulk collection','checks':[]}
dest=Path('odds-source-sample')
dest.mkdir(exist_ok=True)
expected={'tanpuku':6,'huku':6,'wide':15,'umaren':15,'umatan':30,'trio':20,'tierce':120}
for day in ('2026-09-01','2026-12-01'):
    params={'race_kind':'br','race_date':day,'race_track':'下関','race_no':1,'page':1,'display_times':24,'date_limit':4}
    url='https://kyoteiodds.com/odds?'+urlencode(params)
    c={'date':day,'track':'下関','race':1}
    try:
        with urlopen(Request(url,headers={'Accept':'application/json','Referer':'https://kyoteiodds.com/br?'+urlencode(params),'User-Agent':'OddsSourceAvailabilityCheck/1.0'}),timeout=20) as r:
            c['status']=r.status
            data=json.loads(r.read(10000000))
        races=data.get('br_info',{}).get('race_info',[])
        race=next(x for x in races if x['race_info']['race_date']==day and x['race_info']['track']=='下関' and int(x['race_info']['race'])==1)
        oi=race['odds_info']
        identity={k:race['race_info'].get(k) for k in ('race_date','track','race','race_time')}
        payload={'source':url,'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'identity':identity,'warning':'race_time is source race time, not independently verified betting cutoff. Final is not a pre-race observation. Missing odds not imputed.','series':{}}
        c.update(race_time=identity['race_time'],series={})
        for kind,total in expected.items():
            times=oi.get('time_odds_times',{}).get(kind,[])
            odds=oi.get('time_pops',{}).get(kind,[])
            if not isinstance(times,list) or not isinstance(odds,list) or len(times)!=len(odds):
                c['series'][kind]={'status':'inconsistent_or_missing'}
                continue
            observations=[]
            for label,values in zip(times,odds):
                observations.append({'source_time':label,'is_final':label=='最終','odds_as_reported':values,'observed_count':len(values) if isinstance(values,(dict,list)) else 0,'expected_combination_count':total})
            payload['series'][kind]=observations
            c['series'][kind]={'observations':len(observations),'counts':[o['observed_count'] for o in observations],'times':times,'expected_per_time':total,'latest_pre_race_example':next((list(o['odds_as_reported'].items())[:3] if isinstance(o['odds_as_reported'],dict) else o['odds_as_reported'][:3] for o in observations if not o['is_final'] and isinstance(o['odds_as_reported'],(dict,list))),None)}
        path=dest/(day+'-19-01.json')
        path.write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        c['saved_path']=str(path)
        c['bytes']=path.stat().st_size
        c['saved']=True
    except (HTTPError,URLError,TimeoutError,OSError,ValueError,TypeError,AttributeError,KeyError,StopIteration) as e:
        c.update(saved=False,error=type(e).__name__,detail=str(e),status=getattr(e,'code',c.get('status')))
    out['checks'].append(c)
    if c.get('status') in (401,403,429):break
    time.sleep(2)
(dest/'README.txt').write_text('Limited sample for personal research. Not a complete dataset. No inferred odds or inferred cutoff times. Bulk acquisition and redistribution not authorized by this sample.',encoding='utf-8')
Path('odds-source-probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
