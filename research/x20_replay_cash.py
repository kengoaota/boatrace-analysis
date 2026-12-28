"""Research settlement only. Never supply refunds or outcomes to prediction code.
Columns 0-8 match the earlier scores; column 4 is total returned incl refunds.
Column 9 tracks the refunded amount separately. Stress tests remove winnings only.
"""
import re,unicodedata

def refund_lanes(raw):
    lanes=set()
    for tab in raw.get('tables',[]):
        for i,row in enumerate(tab):
            cells=[unicodedata.normalize('NFKC',str(c)).strip() for c in row]
            if not cells or cells[0]!='返還':continue
            values=' '.join(cells[1:]).strip()
            if not values and i+1<len(tab):
                values=unicodedata.normalize('NFKC',' '.join(str(c) for c in tab[i+1])).strip()
            if re.fullmatch(r'[1-6\s,、・号艇]+',values):
                lanes.update(re.findall('[1-6]',values))
            elif re.search('[1-6]',values):
                raise ValueError('Unrecognized refund field '+repr(values))
    return ''.join(sorted(lanes))

def row(e,ts,prize,void=False):
    refunded=100*sum(void or any(b in t for b in e.get('refund','')) for t in ts)
    return (e['day'],e['v'],100*len(ts),prize+refunded,prize,refunded)

def settle(e,ts):
    if not ts:return None
    size=len(ts[0])
    assert size in (2,3) and all(len(x)==len(set(x))==size for x in ts) and len(set(ts))==len(ts)
    return row(e,ts,(e['pay'] if size==3 else e['pay2']) if e['w'][:size] in ts else 0)

def basket(e,ordered,unordered):
    t=''.join(sorted(e['w']))
    win=0 if e.get('void3') else (e['trio'] if any(''.join(sorted(p))==t for p in unordered) else 0)
    a=row(e,ordered,e['pay'] if e['w'] in ordered else 0)
    b=row(e,unordered,win,e.get('void3',False))
    return a[:2]+tuple(a[i]+b[i] for i in range(2,6))

def summary(rows):
    b=[r for r in rows if r]
    n=len(b);h=sum(r[4]>0 for r in b);s=sum(r[2] for r in b);g=sum(r[3] for r in b);refund=sum(r[5] for r in b)
    assert g==sum(r[4] for r in b)+refund
    top=sorted((r[4] for r in b),reverse=True)[:3]
    pct=lambda x,y:round(100*x/y,2) if y else None
    return [n,h,pct(h,n),s,g,g-s,pct(g,s),pct(g-sum(top),s),len(set(r[0] for r in b)),refund]

def score(z,methods):
    return {m:summary([settle(e,e[m]) for e in z if e.get(m)]) for m in methods.split()}

def check_cash():
    for a in [[['返還'],['4 5 6']],[['返還','４','５','６']]]:
        assert refund_lanes({'tables':[a]})=='456'
    assert refund_lanes({'tables':[[['返還'],['']]]})==''
    e=dict(day='test',v='05',w='132',pay=610,pay2=570,refund='456',void3=True,trio=100)
    assert summary([settle(e,['456','421'])])==[1,0,0.,200,200,0,100.,100.,1,200]
    assert summary([settle(e,['456','132'])])==[1,1,100.,200,710,510,355.,50.,1,100]
    assert summary([basket(e,['132'],['123'])])[3:8]==[200,710,510,355.,50.]
    assert summary([basket(e,[],['123'])])[1:6]==[0,0.,100,100,0]
    assert summary([settle(e,['13','46'])])[3:6]==[200,670,470]
    return True
