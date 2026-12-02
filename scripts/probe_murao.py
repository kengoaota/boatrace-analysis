"""Two public UI data requests only. Store diagnostic counts, not the historical database."""
import json,time
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError,URLError

out={'scope':'two dates, public page data, diagnostic metadata only','checks':[]}
for day in ('2026-09-01','2026-12-01'):
    url='https://kyoteiodds.com/odds?'+urlencode({'race_kind':'br','race_date':day,'race_no':1,'page':1,'display_times':24,'date_limit':4})
    c={'requested_date':day,'url':url}
    try:
        with urlopen(Request(url,headers={'Accept':'application/json','Referer':'https://kyoteiodds.com/br?race_date='+day,'User-Agent':'OddsSourceAvailabilityCheck/1.0'}),timeout=20) as r:
            c.update(status=r.status,content_type=r.headers.get('Content-Type'))
            data=json.loads(r.read(10_000_000))
        c['top_keys']=list(data) if isinstance(data,dict) else []
        c['br_info']= {k:v for k,v in data.get('br_info',{}).items() if k in ('race_date','races','track_info')}
        c['race_container_keys']=list(data.get('race',{})) if isinstance(data.get('race'),dict) else []
        races=data.get('race',{}).get('race_info',[]) or data.get('race_info',[])
        c['race_count']=len(races)
        c['races']=[]
        for race in races[:2]:
            oi=race.get('odds_info',{})
            ri=race.get('race_info',{})
            q={'identity':{k:ri.get(k) for k in ('race_date','track','race','race_time')},'odds_keys':list(oi),'types':oi.get('sikis'),'series':{}}
            for kind,times in oi.get('time_odds_times',{}).items():
                pops=oi.get('time_pops',{}).get(kind,[])
                q['series'][kind]={'times':times,'counts':[len(p) if isinstance(p,(dict,list)) else None for p in pops] if isinstance(pops,list) else None,'pops_type':type(pops).__name__}
            c['races'].append(q)
    except (HTTPError,URLError,TimeoutError,OSError,ValueError,TypeError,AttributeError) as e:
        c.update(error=type(e).__name__,detail=str(e),status=getattr(e,'code',c.get('status')))
    out['checks'].append(c)
    if c.get('status') in (401,403,429):break
    time.sleep(2)
with open('odds-source-probe.json','w',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False))
