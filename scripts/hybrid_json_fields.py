"""Shared field-specific historical JSON validation; never a predeadline source."""
import math,re,unicodedata
def norm(s):return unicodedata.normalize('NFKC',str(s)).strip()
def identity(r,k):
    if (r.get('date'),r.get('stadium_number'),r.get('race_number'))!=k:raise ValueError('race_identity')
def lanes(r):
    if not isinstance(r,dict) or set(r)!=set('123456'):raise ValueError('six_lanes')
    if any(not isinstance(x,dict) or x.get('entry_number')!=int(l) for l,x in r.items()):raise ValueError('lane_identity')
    return {int(l):x for l,x in r.items()}
def numeric(x,lo,hi):
    return x if type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi else None
def partial_preview(k,r,ids):
    identity(r,k)
    if {l:x.get('number') for l,x in lanes(r.get('racers')).items()}!=ids or len(set(ids.values()))!=6:raise ValueError('registration_mismatch')
    p=r.get('preview') or {};identity(p,k)
    rows=[]
    for l,x in sorted(lanes(p.get('racers')).items()):
        t=numeric(x.get('exhibition_time'),5,9)
        if t in (5,9):t=None
        c=x.get('course_number');c=c if type(c)==int and 1<=c<=6 else None
        st=numeric(x.get('start_timing'),-.5,1)
        rows.append([l,ids[l],t,c,st])
    # Never infer an exhibition course from lane or actual race course.
    present=[r[3] for r in rows if r[3] is not None]
    if len(set(present))!=len(present):
        for row in rows:row[3]=None
    return {'rows':rows,'all_times':all(x[2] is not None for x in rows),
            'all_courses':sorted(x[3] for x in rows if x[3] is not None)==list(range(1,7)),
            'all_st':all(x[4] is not None for x in rows)}
def paired_payout(k,r):
    identity(r,k);q=r.get('result') or {};identity(q,k);p=q.get('payouts',{})
    out=[]
    for market in ('trifecta','trio'):
        rows=p.get(market)
        if not isinstance(rows,list) or len(rows)!=1:raise ValueError('nonstandard_payout')
        x=rows[0];c=re.split('[-=]',norm(x.get('combination')))
        if len(c)!=3 or any(z not in list('123456') for z in c) or len(set(c))!=3:raise ValueError('invalid_combination')
        y=x.get('amount')
        if type(y)!=int or y<=0:raise ValueError('invalid_payout')
        out.append((list(map(int,c)),y))
    if sorted(out[0][0])!=sorted(out[1][0]):raise ValueError('payout_conflict')
    ref=q.get('refunds')
    if not isinstance(ref,list) or any(type(x)!=int or x not in range(1,7) for x in ref) or len(set(ref))!=len(ref) or set(ref)&set(out[0][0]):raise ValueError('invalid_refund')
    return dict(actual=out[0][0],payout3t=out[0][1],payout3f=out[1][1],refund_lanes=sorted(ref),refund_official_verified=False)
def official_refund(raw):
    """None = unavailable/ambiguous; [] = explicitly no refund."""
    if raw.get('status')!='confirmed':return None
    tabs=[t for t in raw.get('tables',[]) if t and t[0] and norm(t[0][0])=='返還']
    if len(tabs)!=1 or len(tabs[0])<2:return None
    values=set();seen=False
    for row in tabs[0][1:]:
        for cell in row:
            s=norm(cell)
            if s in ('なし','無し','-','―','—','返還艇なし'):seen=True;continue
            if not s:continue
            if not re.fullmatch(r'[1-6](?:[\s,、・]+[1-6])*',s):return None
            values.update(map(int,re.findall('[1-6]',s)));seen=True
    return sorted(values) if seen else None
def selftest():
    k=('2026-12-09',22,1);base=dict(date=k[0],stadium_number=k[1],race_number=k[2])
    ids={l:4000+l for l in range(1,7)}
    r=dict(base,racers={str(l):dict(entry_number=l,number=ids[l]) for l in ids})
    r['preview']=dict(base,racers={str(l):dict(entry_number=l,exhibition_time=6.8,course_number=l,start_timing=.12) for l in ids})
    r['result']=dict(base,payouts={'trifecta':[{'combination':'1-2-3','amount':300}],'trio':[{'combination':'1=2=3','amount':100}]},refunds=[6])
    assert partial_preview(k,r,ids)['all_courses']
    r['preview']['racers']['1']['course_number']=None
    r['preview']['racers']['2']['start_timing']=None
    x=partial_preview(k,r,ids);assert x['all_times'] and not x['all_courses'] and not x['all_st'] and x['rows'][0][3] is None
    r['result']['racers']={'1':{'course_number':6,'start_timing':.25}}
    assert partial_preview(k,r,ids)==x
    assert paired_payout(k,r)['refund_lanes']==[6]
    assert official_refund({'status':'confirmed','tables':[[['返還'],['6']]]})==[6]
    assert official_refund({'status':'confirmed','tables':[]}) is None
    assert official_refund({'status':'confirmed','tables':[[['返還'],['なし']]]})==[]
    print('PASS: historical partial field independence, no leakage, payout/refund gates')
if __name__=='__main__':selftest()
