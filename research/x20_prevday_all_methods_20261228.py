"""All method replay for the previous completed day.
Research-only. Uses the already frozen timestamped inputs and never changes live predictions.
"""
from x20_windows_20261228 import *
from x20_shadow_direction import direction
from collections import Counter
import json,hashlib
DAY='2026-12-27'
TIMES=(10,8,7,5,2)

def valid_ticket(x):
    return isinstance(x,list) and len(x)>0 and len(set(x))==len(x) and all(isinstance(p,str) and len(p) in (2,3) and len(set(p))==len(p) and set(p)<=set('123456') for p in x)

def methods_for(rows):
    names=set()
    for e in rows:
        for k,v in e.items():
            if valid_ticket(v):
                names.add(k)
    return sorted(names)

def evaluate(rows,names):
    out={}
    for name in names:
        z=[e for e in rows if valid_ticket(e.get(name))]
        if not z:continue
        s=summary([settle(e,e[name]) for e in z])
        gross=s[4];stake=s[3]
        wins=sorted([settle(e,e[name])[3] for e in z if settle(e,e[name])],reverse=True)
        out[name]={'score':s,'top1_zero_roi':round(100*(gross-(wins[0] if wins else 0))/stake,2) if stake else None,
                   'top3_zero_roi':s[7],'races_by_day':dict(Counter(e['day'] for e in z))}
    return out

def add_direction_variants(out):
    for e in out.values():
        p=e.get('pairs')
        if not p:continue
        try:
            v,_=direction(p,e.get('mode','missing'),e.get('od2'),e.get('od3'))
            for k,x in v.items():e.setdefault(k,x)
        except (ValueError,TypeError,KeyError):pass
    return out

def main():
    assert checks()
    rows=get_rows()
    out=replay(rows)
    all_day=[]
    for m in TIMES:
        all_day.extend([e for e in out[m].values() if e['day']==DAY])
    assert len(set((e['day'],e['k']) for e in all_day))==192
    # Enrich the T-8 view with venue-price policies and source-controlled challenger methods.
    simulate_venue([e for e in out[8].values() if e['day']==DAY])
    for e in [e for e in out[8].values() if e['day']==DAY]:
        choose_challengers({'mode':e.get('mode'),'od3':None,'t':e.get('third')},e.get('kind'),{},e) if False else None
    groups={}
    for m in TIMES:
        z=[e for e in out[m].values() if e['day']==DAY]
        groups[str(m)]={'races':len(z),'methods':evaluate(z,methods_for(z))}
    z=[e for e in out[8].values() if e['day']==DAY]
    names=methods_for(z)
    groups['8']['all_method_names']=names
    groups['8']['split']={
        'exacta':evaluate(z,[k for k in names if any(len(x)==2 for e in z if valid_ticket(e.get(k)) for x in e[k])]),
        'trifecta':evaluate(z,[k for k in names if any(len(x)==3 for e in z if valid_ticket(e.get(k)) for x in e[k])])
    }
    # Full previous-day outcome attribution for the 2nd ticket and source modes.
    groups['8']['source_mode']=dict(Counter(e.get('mode','missing') for e in z if e.get('history')))
    groups['8']['active_counts']={k:sum(bool(e.get(k)) for e in z) for k in ('pairs','base','variable','safe','single','two','top2','keep','switch','conditional','preservePairByRule')}
    groups['8']['day']=DAY
    groups['freeze']={}
    for flag,method in [('valid','safe'),('dual','variable'),('pairs','flip')]:
        available={m:{e['k'] for e in out[m].values() if e['day']==DAY and e.get(flag)} for m in TIMES}
        fixed=[]
        for m in (8,7,5,2):
            fixed.extend([e for e in out[m].values() if e['day']==DAY and e.get(flag) and e['k'] not in {x['k'] for x in fixed}])
        groups['freeze'][flag]={'available_by_time':{str(m):len(available[m]) for m in TIMES},
                                'first_available':evaluate(fixed,[method]).get(method),
                                'fixed_count':len(fixed)}
    emit('previous_day',groups)
    emit('input_checks',{'rows':len(rows),'day_rows':192,'settled':sum(e['settled'] is not None for e in z),
                         'sha_old':hashlib.sha256(Path('old.gz').read_bytes()).hexdigest(),
                         'sha_last':hashlib.sha256(Path('last.gz').read_bytes()).hexdigest(),
                         'source_modes':groups['8']['source_mode']})
    emit('complete',True)
if __name__=='__main__':main()
