"""One public GET only; inspect controls, not personal data or race records."""
import json,re
from html.parser import HTMLParser
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError

URL='https://kyotei.murao111.net/oddses'
class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms=[];self.fields=[];self.scripts=[];self.select=None
        self.title='';self.in_title=False;self.option=None
    def handle_starttag(self,t,attrs):
        a=dict(attrs)
        if t=='title':self.in_title=True
        if t=='form':self.forms.append({k:a.get(k) for k in ('action','method')})
        if t in ('input','select','textarea'):
            v={k:a.get(k) for k in ('name','id','type','placeholder')}
            if a.get('type') in ('date','radio','checkbox','submit'):v['value']=a.get('value')
            self.fields.append(v)
            if t=='select':self.select=v;v['options']=[]
        if t=='option' and self.select is not None:
            self.option={'value':a.get('value'),'label':''};self.select['options'].append(self.option)
        if t=='script' and a.get('src'):self.scripts.append(a['src'].split('?')[0])
    def handle_endtag(self,t):
        if t=='title':self.in_title=False
        if t=='select':self.select=None
        if t=='option':self.option=None
    def handle_data(self,d):
        if self.in_title:self.title+=d
        if self.option is not None:self.option['label']+=d.strip()
out={'url':URL,'test_scope':'single page GET, no form submission or bulk data'}
try:
    with urlopen(Request(URL,headers={'User-Agent':'OddsSourceAvailabilityCheck/1.0'}),timeout=20) as r:
        body=r.read(2_000_000).decode(r.headers.get_content_charset() or 'utf-8',errors='replace')
        p=Inspect();p.feed(body)
        out.update(status=r.status,final_url=r.url,title=p.title.strip(),forms=p.forms,fields=p.fields[:100],scripts=p.scripts[:30],
                   time_series_words=[w for w in ('時系列','変動','推移','締切前','中間オッズ','最終オッズ','確定オッズ') if w in body])
except (HTTPError,URLError,TimeoutError,OSError) as e:
    out.update(error=type(e).__name__,detail=str(e),status=getattr(e,'code',None))
with open('odds-source-probe.json','w',encoding='utf-8') as f:
    json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False))
