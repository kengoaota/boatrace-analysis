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
        assert len({len(p) for e in z for p in e[name]})==1, name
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

def audit(out):
    # First available, never replace a ticket. History is as of the decision window.
    def freeze(flag):
        selected={}
        for m in (8,5):
            for key,e in out[m].items():
                if e.get(flag) and key not in selected:
                    selected[key]=dict(e,minute=m)
        return list(selected.values())
    z=freeze('base')
    for e in z:
        for name in ('conditional','switch'):
            e[name+'_full']=e.get(name) or e['base']
        e['limit2']=e['safe'][:2]
        e['first']=e['safe'][:1]
        e['secondSafe']=e['safe'][1:2]
        e['thirdSafe']=e['safe'][2:]
        e['conditional1']=e['conditional_full'][:1]
        e['conditional2']=e['conditional_full'][1:2]
        assert len(e['conditional_full'])==len(e['safe'])==len(e['base'])<=3
    names='base safe conditional_full switch_full limit2 first secondSafe thirdSafe conditional1 conditional2'
    methods='base safe conditional switch keep single variable'
    def report(label,a):
        emit('audit_'+label,score(a,names))
        emit('hist_'+label,score([e for e in a if e.get('history')],methods))
        emit('dual_'+label,score([e for e in a if e['dual']],methods))
    report('all',z)
    report('early',[e for e in z if e['day']<'2026-12-24'])
    report('late',[e for e in z if e['day']>='2026-12-24'])
    report('prev',[e for e in z if e['day']==DAY])
    report('added',[e for e in z if e['minute']==5])
    report('frozen8',[e for e in z if e['minute']==8])
    emit('exact8',score(list(out[8].values()),'pairs flip trained2 exacta_switch venuepick bet35 fixed35 skip'))
    emit('exactPrev',score([e for e in out[8].values() if e['day']==DAY],'pairs flip trained2 exacta_switch venuepick bet35 fixed35 skip'))
    emit('exact85',score(freeze('pairs'),'pairs flip trained2'))
    for key in ('v','day'):
        for val in sorted({e[key] for e in out[8].values()}):
            a=[e for e in z if e[key]==val]
            emit('group_'+key+'_'+val,[sum(e[key]==val for e in out[8].values()),score(a,'base safe conditional_full switch_full limit2')])
    for name in ('safe','conditional_full','switch_full','base','limit2'):
        s=summary([settle(e,e[name]) for e in z])
        largest=sorted([(settle(e,e[name])[3],e['day'],e['k'],e[name].index(e['w'])+1) for e in z if e['w'] in e[name]],reverse=True)
        emit('large_'+name,largest[:5])
        # Pair by day; resample calendar days with common weights.
        idx=sorted(set(e['day'] for e in z))
        def day_result(d,k):
            return summary([settle(e,e[k]) for e in z if e['day']==d])[3:5]
        arr=np.array([day_result(d,name)+day_result(d,'safe') for d in idx])
        sample=np.random.default_rng(20261228).integers(len(idx),size=(20000,len(idx)))
        cost,gross,c0,g0=arr[sample].sum(axis=1).T
        ci=lambda a:np.percentile(a,[2.5,50,97.5]).round(2).tolist()
        emit('daysCI_'+name,[ci(100*gross/cost),ci(gross-cost-(g0-c0))])
    assert score(z,'safe')['safe'][:6]==[2472,153,6.19,407100,477920,70820]
    assert score([e for e in out[8].values() if e.get('history')],'switch')['switch'][:6]==[1321,188,14.23,169800,229740,59940]

def main():
    assert checks()
    rows=get_rows()
    out=replay(rows)
    all_day=[]
    for m in TIMES:
        all_day.extend([e for e in out[m].values() if e['day']==DAY])
    assert len(set((e['day'],e['k']) for e in all_day))==192
    # Preserve three-place switch and warm venue counts on preceding days.
    venue=[{k:v for k,v in e.items() if k!='switch'} for e in out[8].values()]
    simulate_venue(venue)
    for f in venue:
        e=out[8][f['day'],f['k']]
        e['exacta_switch']=f.get('switch',[])
        for name in ('bet35','fixed35','venuepick','skip'):
            e[name]=f.get(name,[])
    audit(out)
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
