"""Inspect public web application metadata; no logins or bulk requests."""
import json,re
from urllib.request import Request,urlopen
from urllib.parse import urljoin
from urllib.error import HTTPError,URLError
from html.parser import HTMLParser
url='https://kyoteiodds.com/'
out={'url':url,'test_scope':'public page and its referenced first-party controller script'}
def get(u):
    with urlopen(Request(u,headers={'User-Agent':'OddsSourceAvailabilityCheck/1.0'}),timeout=20) as r:
        return r.read(4000000).decode('utf-8',errors='replace')
try:
    page=get(url)
    scripts=re.findall(r'<script[^>]+src=["\']([^"\']+)["\']',page)
    candidates=[s for s in scripts if '/packs/controllers/home-' in s]
    out['scripts']=candidates
    out['public_page_context']=[m.group(0)[:300] for m in re.finditer(r'.{0,80}(?:race_date|br_race|time_odds_times|開催日|時系列).{0,140}',page,re.I)][:20]
    if candidates:
        js=get(urljoin(url,candidates[0]))
        out['controller_bytes']=len(js)
        patterns=r'.{0,100}(?:axios|fetch\(|\.ajax\(|\.getJSON\(|race_date|time_odds_times|/api/|/odds|race_info).{0,180}'
        out['controller_context']=[m.group(0) for m in re.finditer(patterns,js,re.I)][:65]
except (HTTPError,URLError,TimeoutError,OSError) as e:
    out.update(error=type(e).__name__,detail=str(e),status=getattr(e,'code',None))
with open('odds-source-probe.json','w',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False))
