"""Research-only matched audit. Input order and slot selection freeze before payouts.
Dec 28's first 13 results suggested order changes; treat Dec 28 as exploration.
"""
from collections import Counter
from itertools import permutations
from pathlib import Path
import gzip,hashlib,json,re,unicodedata
import x20_forward_loop as f
from x20_windows_20261228 import emit,order
from x20_replay_cash import summary,settle,score,refund_lanes,basket,check_cash
DAY='2026-12-28'
BASE=['ref','A','C','D','K','K3','A3']
TRIAL=['priceGate','plus12','plus23','adjacent','box','rerank','best2','keepAgree','keepVote3','keepEV','keepStrong']
WIDTH=['p8','p9','p10','mass75','mass80','mass85','floor3','market80']
def unique(xs):return list(dict.fromkeys(xs))
def allorders(x):return sorted(''.join(p) for p in permutations(x))
def by_mass(book,p):
    keys=order(book);needed=p*sum(book.values());total=0
    for i,k in enumerate(keys):
        total+=book[k]
        if total>=needed:return keys[:i+1]
    return keys

def augment(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if e.get('pairs'):
        for n in [75,80,85]:e['mass'+str(n)]=by_mass(pred[1],n/100)
        e['floor3']=[k for k in order(pred[1]) if pred[1][k]>=.03] or e['p1']
        e['market80']=by_mass({k:1/v for k,v in obs['od2'].items()},.80) if obs['od2'] else e['mass80']
    if not e.get('ref'):return
    k=e['K3']
    flips=[x[1]+x[0]+x[2] for x in k]
    other=[x[0]+x[2]+x[1] for x in k]
    e['plus12']=unique(k+flips)
    e['plus23']=unique(k+other)
    e['adjacent']=unique(k+flips+other)
    e['box']=sorted(set(p for x in k for p in allorders(x)))
    rank=sorted(e['box'],key=lambda p:(-pred[2][p],p))
    e['rerank']=rank[:len(k)]
    e['best2']=rank[:2]
    diff=e['K']!=k
    assert not diff or (e.get('history') and len(e['K'])==2 and k==e['K'][1:])
    e['pruned']=e['K'][:1] if diff else []
    # (ordered, unordered). Fixed spend for all switches. Hedge is a separate, extra-cost benchmark.
    protect=e['extra']
    primary=[] if protect and len(k)==1 else k[:1]
    assert primary+protect==k
    e['basket']={'ordered':(k,[]),'trio':([],unique([''.join(sorted(p)) for p in k])),
       'firstAsTrio':(protect,primary),'tailAsTrio':(primary,protect),
       'earlyAsTrio':(protect,primary) if not e.get('history') else (k,[]),
       'splitTwo':(protect,primary) if len(k)>1 else (k,[]),
       'splitWeak':(protect,primary) if not e['agree'] else (k,[]),
       'splitStrong':(protect,primary) if e['agree'] else (k,[]),
       'hedgePruned':(k,e['pruned'])}
    for m,(a,b) in e['basket'].items():
        cost=len({tuple(sorted(p)) for p in k}) if m=='trio' else len(k)+int(m=='hedgePruned' and diff)
        assert len(a)+len(b)==cost,(m,a,b,k)
    q=e['K'][0]
    e['hasQuote']=bool(obs['od3'])
    e['priceGate']=e['K'] if obs['od3'] else k
    e['keepAgree']=e['K'] if e['agree'] else k
    e['keepVote3']=e['K'] if e.get('vote')==3 else k
    e['keepEV']=e['K'] if obs['od3'] and obs['od3'][q]*pred[2][q]>=1 else k
    e['keepStrong']=e['K'] if pred[2][q]>=.10 else k
    for m in BASE+TRIAL:
        e['t_'+m]=unique([''.join(sorted(p)) for p in e[m]])
        assert len(e[m])==len(set(e[m])) and len(e[m])>0
    assert set(e['t_K3'])==set(e['t_box'])

def read_cash(e):
    folder='earlier' if e['day']<'2026-12-27' else 'lastday' if e['day']<DAY else 'nowday'
    path=Path(folder)/'live'/e['day']/'results'/(e['k']+'.json')
    if not path.is_file():return None,'missing'
    doc=json.loads(path.read_bytes())
    if doc.get('status')!='confirmed':return None,'pending'
    e['refund']=refund_lanes(doc)
    assert not set(e['refund']).intersection(e['w']),(e['day'],e['k'],e['refund'],e['w'])
    rows={'3連単':set(),'3連複':set()}
    for tab in doc.get('tables',[]):
        for row in tab:
            c=[unicodedata.normalize('NFKC',str(x)).strip() for x in row]
            if len(c)<3 or c[0] not in rows:continue
            w=''.join(re.findall('[1-6]',c[1]))
            y=re.sub('[^0-9]','',c[2])
            if c[0]=='3連複' and c[1]=='不成立' and y=='100':e['void3']=True
            if len(w)==len(set(w))==3 and y:rows[c[0]].add((w,int(y)))
    if rows['3連単']!={(e['w'],e['pay'])}:return None,'mismatch'
    if e.get('void3'):return 100,'void'
    if len(rows['3連複'])!=1:
        emit('exception_'+e['day']+'_'+e['k'],[e['w'],e['pay'],[row for tab in doc.get('tables',[]) for row in tab if row and '3連' in str(row[0])]])
        return None,'ambiguous'
    x,pay=next(iter(rows['3連複']))
    if sorted(x)!=sorted(e['w']) or pay<=0:return None,'conflict'
    return pay,'verified'

def analyze(z,tag):
    exact=score(z,' '.join(BASE+TRIAL+['pruned']))
    emit('tri_'+tag,exact)
    valid=[e for e in z if e['trio']]
    def trio(method):
        return summary([basket(e,[],e['t_'+method]) for e in valid])
    unordered={m:trio(m) for m in BASE+['keepAgree','keepVote3','keepEV','keepStrong']}
    assert unordered['K3'][1]==score([e for e in valid if not e.get('void3')],'box')['box'][1]
    emit('trio_'+tag,unordered)
    mixed={}
    for m in valid[0]['basket'] if valid else []:
        cash=[];multi=0;swapped=0
        for e in valid:
            a,b=e['basket'][m]
            pay=e['pay'] if e['w'] in a else 0
            pay3=e['trio'] if any(sorted(p)==sorted(e['w']) for p in b) else 0
            cash.append(basket(e,a,b))
            multi+=int(pay>0 and pay3>0 and not e.get('void3'))
            swapped+=int(bool(b))
        s=summary(cash)
        by=Counter()
        for day,v,c,g,_,_ in cash:by[day]+=g-c
        vals=sorted((v[4] for v in cash),reverse=True)
        mixed[m]=dict(score=s,switched=swapped,both=multi,positiveDays=sum(v>0 for v in by.values()),
            zero=[round(100*(sum(vals[n:])+s[9])/s[3],2) for n in (1,3,5,10)],noBest=s[5]-max(by.values()))
    emit('basket_'+tag,mixed)
    assert not valid or mixed['trio']['score']==unordered['K3']
    for price,cond in [('full',lambda e:e['hasQuote']),('missing',lambda e:not e['hasQuote'])]:
        a=[e for e in z if cond(e)]
        emit('price_'+tag+'_'+price,score(a,'K K3 pruned priceGate'))
    if tag in ['all','new','six','modern']:
        for day in sorted(set(e['day'] for e in valid)):
            g=[e for e in valid if e['day']==day]
            emit('same_'+tag+'_'+day,score(g,'K3 K priceGate'))
        for v in sorted(set(e['v'] for e in valid)):
            g=[e for e in valid if e['v']==v]
            def pg(k):
                a=[]
                for e in g:
                    p,b=e['basket'][k]
                    a.append(basket(e,p,b))
                return summary(a)
            emit('basketVenue_'+tag+'_'+v,{k:pg(k) for k in mixed})
    emit('orderedOnVerified_'+tag,score(valid,'K K3 box'))
    diff=[e for e in z if e['pruned']]
    emit('change_'+tag,score(diff,'K K3 pruned keepAgree keepVote3 keepEV keepStrong'))
    assert exact['K'][5]-exact['K3'][5]==exact['pruned'][5]
    emit('delta_'+tag,{m:[exact[m][i]-exact['K3'][i] for i in [1,3,4,5]] for m in TRIAL})
    if tag in ['all','new','six']:
        for key in ['v','day']:
            for val in sorted(set(e[key] for e in z)):
                sub=[e for e in z if e[key]==val]
                emit('group_'+tag+'_'+key+'_'+val,score(sub,'K K3 pruned plus12 plus23 adjacent box rerank keepEV'))
        emit('prune_'+tag,{k:score([e for e in diff if test(e)],'pruned')['pruned'] for k,test in [
           ('quotes',lambda e:e['od3']),('missing',lambda e:not e['od3']),('agree',lambda e:e['agree']),
           ('two_votes',lambda e:e.get('vote')==2),('three_votes',lambda e:e.get('vote')==3)]})
        for k in ['K','K3','priceGate','keepAgree','keepVote3','keepEV','keepStrong','box','rerank']:
            stakes=[settle(e,e[k]) for e in z]
            gross=sorted([s[4] for s in stakes],reverse=True)
            refunds=sum(s[5] for s in stakes)
            spent=sum(s[2] for s in stakes)
            emit('zero_'+tag+'_'+k,[round(100*(sum(gross[i:])+refunds)/spent,2) for i in [1,3,5,10]] if spent else [])
def main():
    assert f.w.checks() and check_cash()
    rows=f.w.get_rows()
    x=json.loads(Path('forward-manifest.json').read_text())[DAY]
    data=Path(x['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==x['sha']
    today=json.loads(gzip.decompress(data))
    assert all(e['day']==DAY and (not e['settled'] or e['settled']>e['cut']) for e in today)
    rows.extend(today)
    assert len(rows)==len(set((e['day'],e['k']) for e in rows))
    f.w.MINUTES=(8,7,5)
    f.w.choose_challengers=augment
    out=f.w.replay(sorted(rows,key=lambda e:e['cut']))
    z=f.freeze(out,'ref')
    old=[e for e in z if e['day']<DAY];new=[e for e in z if e['day']==DAY]
    assert score(old,'K3')['K3'][:6]==[2472,309,12.5,285900,397100,111200]
    checks=Counter()
    by_key={}
    for e in rows:
        e['trio'],flag=read_cash(e)
        checks[flag]+=1
        by_key[e['day'],e['k']]=e
    for e in z:
        r=by_key[e['day'],e['k']]
        e.update(trio=r['trio'],void3=r.get('void3',False),refund=r.get('refund',''))
    refunds={r['day']+'/'+r['k']:r['refund'] for r in rows if r.get('refund')}
    emit('refunds',refunds)
    emit('void3',[r['day']+'/'+r['k'] for r in rows if r.get('void3')])
    emit('refundCount',sum(bool(e['refund']) for e in z))
    emit('refundAudit',[[e['day'],e['k'],e['refund'],e['K3'],e['w'],settle(e,e['K3'])[5]] for e in z if e['refund']])
    assert not sum(checks[k] for k in ('missing','mismatch','conflict','pending'))
    emit('cashChecks',dict(checks))
    for tag,group in [('all',old),('legacy',[e for e in old if e['form']=='legacy']),
        ('modern',[e for e in old if e['form']=='known']),('six',[e for e in old if e['source']==f.w.FALLBACK]),
        ('strict',[e for e in old if e['dual']]),('new',new),('wk1',[e for e in old if e['day']<'2026-12-16']),
        ('wk2',[e for e in old if '2026-12-16'<=e['day']<'2026-12-23']),('wk3',[e for e in old if e['day']>='2026-12-23'])]:
        analyze(group,tag)
    pairs=f.freeze(out,'pairs')
    for e in pairs:e['refund']=by_key[e['day'],e['k']].get('refund','')
    emit('refundExactCount',sum(bool(e['refund']) for e in pairs))
    for tag,group in [('all',[e for e in pairs if e['day']<DAY]),('new',[e for e in pairs if e['day']==DAY]),
              ('six',[e for e in pairs if e['day']<DAY and e['mode']==f.w.FALLBACK])]:
        emit('exact_'+tag,score(group,' '.join(WIDTH)))
        emit('width_'+tag,{m:dict(Counter(len(e[m]) for e in group)) for m in WIDTH})
    ledger=[[e['k'],e['minute'],e['source'],e['bucket'],*[e[m] for m in f.WATCH],e['w'],e['pay']] for e in new]
    digest=hashlib.sha256(json.dumps(sorted(ledger),separators=(',',':')).encode()).hexdigest()
    emit('ledgerHash',digest)
    emit('today',[row+[e['trio']] for row,e in zip(ledger,new)])
    before=json.loads(Path('research/results/x20_forward_loop_20261228.json').read_text())['record_'+DAY]
    for k,m,b,source,ref,a,c,d,v,t,win,ret in before:
        row=next(x for x in ledger if x[0]==k)
        assert row[:10]==[k,m,source,b,ref,a,c,d,v,t] and row[-2:]==[win,ret]
    emit('verifiedPrior',len(before))
    emit('complete',True)
if __name__=='__main__':main()
