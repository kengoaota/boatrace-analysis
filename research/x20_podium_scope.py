"""Diagnostic only. Do not change or rank live forecasts using these labels."""
from x20_wall_model import racers
from x20_podium_model import ALERT
from x20_podium_grade import metrics
from collections import Counter,defaultdict

def diagnose(day,records):
    data=[r for r in records if r[2].get('inside') and racers(r[3]) and r[3].get('style')]
    if not data:return
    split=defaultdict(list)
    for d,k,out,y in data:
        other=sum(out['inside'] not in t for t in out['tickets']['base'])
        split['blind' if not other else 'covered'].append((d,k,out,y))
    for group,part in split.items():
        if not part:continue
        for method,stat in metrics(part).items():
            if method not in ('full','joint'):continue
            print('COVERAGE',day,group,method,*stat.values())
        for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,1.01)]:
            v=[(o['risks']['full'],int(o['inside'] not in y['w'])) for _,_,o,y in part if lo<=o['risks']['full']<hi]
            if v:print('GAP',day,group,lo,len(v),sum(x[1] for x in v),round(sum(x[0] for x in v),2))
    for flag in [True,False]:
        alert=[r for r in data if (r[2]['risks']['full']>=ALERT)==flag]
        if alert:
            w=sum(y['w'] in o['tickets']['base'] for _,_,o,y in alert)
            p=sum(y['pay'] for _,_,o,y in alert if y['w'] in o['tickets']['base'])
            print('SIGNAL',day,int(flag),len(alert),w,p,round(p/(len(alert)*8),2))
    if day=='dec':
        for method in ('fixed','center'):
            bysite=Counter()
            byday=Counter()
            changed=Counter()
            for d,k,o,y in data:
                h=o['head']
                success=int(h[method]==y['w'][0])-int(h['base']==y['w'][0])
                bysite[k[:2]]+=success
                byday[d]+=success
                if h['base']!=h[method]:changed[k[:2]]+=1
            for kind,group in [('venue',bysite),('day',byday)]:
                print('ROBUST',method,kind,len(group),sum(v>0 for v in group.values()),sum(v<0 for v in group.values()),sum(group.values())-max(group.values()))
        # A price or a result cannot change the input order or risk bucket.
        print('VERIFY',day,len(data),sum(len(part) for part in split.values()))
