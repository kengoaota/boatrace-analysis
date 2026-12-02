"""Two public page-data requests. Save counts and dates only."""
import json,time
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError,URLError

def inspect(obj,path,c):
    if isinstance(obj,dict):
        if 'odds_info' in obj and isinstance(obj['odds_info'],dict):
            oi=obj['odds_info']
            ri=obj.get('race_info',{})
            q={'path':path,'identity':{k:ri.get(k) for k in ('race_date','track','race','race_time')} if isinstance(ri,dict) else str(ri)[:100],'odds_keys':list(oi),'types':oi.get('sikis'),'series':{}}
            for kind,times in (oi.get('time_odds_times') or {}).items():
                pops=(oi.get('time_pops') or {}).get(kind,[])
                q['series'][kind]={'times':times,'counts':[len(p) if isinstance(p,(dict,list)) else None for p in pops] if isinstance(pops,list) else None,'pops_type':type(pops).__name__}
            c['races'].append(q)
            return
        for k,v in obj.items():
            if isinstance(v,(dict,list)):inspect(v,path+'/'+k,c)
    elif isinstance(obj,list):
        for i,v in enumerate(obj):
            if isinstance(v,(dict,list)):inspect(v,path+'/'+str(i),c)
out={'scope':'two specific historical race requests; diagnostic counts only','checks':[]}
for day in ('2026-09-01','2026-12-01'):
    params={'race_kind':'br','race_date':day,'race_track':'下関','race_no':1,'page':1,'display_times':24,'date_limit':4}
    url='https://kyoteiodds.com/odds?'+urlencode(params)
    c={'requested_date':day,'requested_track':'下関','requested_race':1,'races':[]}
    try:
        with urlopen(Request(url,headers={'Accept':'application/json','Referer':'https://kyoteiodds.com/br?'+urlencode(params),'User-Agent':'OddsSourceAvailabilityCheck/1.0'}),timeout=20) as r:
            c.update(status=r.status,content_type=r.headers.get('Content-Type'))
            data=json.loads(r.read(10000000))
        c['top_keys']=list(data)
        c['br_info_shape']={k:{'type':type(v).__name__,'size':len(v) if isinstance(v,(list,dict,str)) else None} for k,v in data.get('br_info',{}).items()}
        c['race_date']=data.get('race_date')
        c['total_count']=data.get('total_count')
        inspect(data,'',c)
    except (HTTPError,URLError,TimeoutError,OSError,ValueError,TypeError,AttributeError) as e:
        c.update(error=type(e).__name__,detail=str(e),status=getattr(e,'code',c.get('status')))
    out['checks'].append(c)
    if c.get('status') in (401,403,429):break
    time.sleep(2)
with open('odds-source-probe.json','w',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False))
