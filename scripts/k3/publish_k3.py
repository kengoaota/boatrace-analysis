"""Replay fixed as-of windows. Each process sees only its pinned Git checkout."""
from datetime import timedelta
from collections import Counter,defaultdict
import gzip,json,hashlib,math,sys
from pathlib import Path
import axis_trend_input_20261227 as feed
from x20_preflight import from_x20
from timing_deep_20261227 import committed
from datetime import datetime

from x20_replay_cash import refund_lanes
import unicodedata,re
def trio_cash(raw,w):
    prizes=set()
    for table in raw.get('tables',[]):
        for row in table:
            c=[unicodedata.normalize('NFKC',str(x)).strip() for x in row]
            if len(c)<3 or c[0]!='3連複':continue
            yen=re.sub('[^0-9]','',c[2])
            if c[1]=='不成立' and yen=='100':return 0
            if sorted(re.findall('[1-6]',c[1]))==sorted(w) and yen:prizes.add(int(yen))
    return next(iter(prizes)) if len(prizes)==1 else None

def run(part):
    times={}
    for line in Path('side.txt').read_text().splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:times.setdefault(line,stamp)
    rows,c=recent(part)
    out=[];cnt=Counter();flags=Counter()
    for item in sorted(rows,key=lambda e:e['cut']):
        day=item['day'];v=item['v'];cut=item['cut'];k=item['k']
        assert day==part
        cnt[day]+=1
        r=feed.snapshot(item)
        x,t=feed.source(item,'x20_predictions','X20_60d_venue_frozen')
        partname=k+'/'+cut.strftime('%H%M')+'/'
        rel=day+'/x20_predictions/'+partname+'X20_60d_venue_frozen.json'
        aux=day+'/exacta_x20_predictions/'+partname+'exacta.json'
        xp=Path('ind-snapshot')/rel
        sa=float('inf')
        if x and aux in times and (Path('ind-snapshot')/aux).is_file():
            doc=json.loads((Path('ind-snapshot')/aux).read_bytes())
            same=doc.get('source_sha256')==hashlib.sha256(xp.read_bytes()).hexdigest()
            ok=doc.get('retrospective') is False and doc.get('key')==k and feed.stamp(doc.get('cutoff'))==cut
            picks=[z['combination'].replace('-','') for z in doc.get('ranked',[])]
            if ok and same and picks==item['pairs']:
                sa=max(times[aux],feed.stamp(doc['calculated_at']).timestamp())
            else:flags['mismatch']+=1
        settle=r['available']
        row=dict(day=day,v=v,k=k,w=item['w'],pay=item['pay'],pay2=item['pay2'],cut=cut.timestamp(),settled=settle if math.isfinite(settle) else None,kind=item['kind'],windows={})
        row['cancelled']=item.get('cancelled',False)
        row['refund']=item['refund']
        row['trio']=item['trio']
        for m in (8,5):
            dt=cut-timedelta(minutes=m);a=dt.timestamp()
            ax=next((ax for at,ax in r['axs'] if ax and at<=a),None)
            pairs=item['pairs'] if t<=a else None
            third=item['t'] if r['gt']<=a else None
            mode=(x.get('g_source_mode') or 'unknown') if pairs else 'missing'
            eligible=False
            if pairs and item['kind']=='saved' and mode=='third_place_marginal_fallback':
                try:
                    assert from_x20(x,k,row['cut'],committed[rel],a)==pairs
                    eligible=True
                except (ValueError,TypeError,KeyError) as ex:
                    if m==7:flags[str(ex)]+=1
            z=feed.features7(feed.L/day,k,cut,dt)
            row['windows'][m]=dict(decision=a,ax=ax,pairs=pairs,t=third,mode=mode,file=sa<=a,explicit=eligible,**z)
        out.append(row)
    print('REP input_'+part,json.dumps([dict(c),dict(cnt),dict(flags),len(out)],separators=(',',':')))
    return out

"""Seven-minute forecasts and verified input history for comparing trend vs level."""
from early_five_20261227 import L, read, stamp, cash, settled, get, axes, ranking
def recent(target):
 counts=Counter();events=[]
 for d in [L/target]:
  day=d.name
  assert (d/'schedule.json').is_file()
  for k,r in read(d/'schedule.json').get('races',{}).items():
   counts['scheduled']+=1
   try:cut=datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00')
   except Exception:continue
   rev=cut.strftime('%H%M');file=d/'results'/(k+'.json');raw=read(file);at=stamp(raw.get('fetched_at'))
   wins,refund=cash(raw);two=settled(file) if file.exists() else {}
   w=next(iter(wins)) if len(wins)==1 else ''
   pair=tuple(map(int,w[:2]))
   if raw.get('status')=='confirmed' and at and at>cut and w and two and len(two)==1 and pair in two:
    refund=refund_lanes(raw)
    counts['settled']+=1
   else:
    w='';at=cut+timedelta(days=1);refund=''
   def src(folder,fn):return get(f'{day}/{folder}/{k}/{rev}/{fn}.json',cut,k)
   g,gc=src('predictions','G_independent_positions')
   x,xc=src('x20_predictions','X20_60d_venue_frozen')
   a,ac=src('axis_predictions','axis')
   ax=axes(a);xa=axes(dict(x,exclusion=x.get('exclusion24'))) if x else None
   pairs=ranking(x)[0];_,t,kind=ranking(g)
   counts['calc_axes']+=bool(ax or xa);counts['calc_third']+=bool(t);counts['calc_x']+=bool(pairs)
   if not xc:pairs=None;xa=None
   if not ac:ax=None
   if not gc:t=None
   if ax and xa:counts['axis_conflict']+=int(ax!=xa)
   counts['axis_file']+=bool(ax);counts['axis_x_only']+=bool(xa and not ax)
   ax=ax or xa
   if t:counts['third_'+kind]+=1
   counts['strict_x']+=bool(pairs)
   counts['joint']+=bool(pairs and ax and t)
   events.append(dict(day=day,v=k[:2],k=k,cut=cut,at=at,ax=ax,t=t,kind=kind,pairs=pairs,cancelled=raw.get('status')=='cancelled',w=w,pay=wins.get(w),pay2=(two or {}).get(pair),refund=refund,trio=trio_cash(raw,w) if w else None))
 return events,counts





import time
import rough_three
import x20_live_rules as live
import x20_rank_live as rank31
import x20_forward_loop as f
from x20_replay_cash import settle,basket
w=f.w
model=json.loads(Path('x20weights.json').read_text())
weights=[w.np.array(v) for v in model['weights']]

def compact_orders(pairs,third,k,probs,prices,prior=()):
    """Rank legal triples within five exactas; no settlement inputs."""
    def unique(xs):
        return list(dict.fromkeys(xs))
    pool=sorted([ab+c for ab in pairs for c in '123456' if c not in ab],
                key=lambda x:(-probs[x],x))
    assert len(set(pool))==20
    base=[ab+c for ab in pairs for c in third if c not in ab]
    swapped=[x[0]+x[2]+x[1] for x in k if x[1] in third]
    def extend(n):
        core=unique(k+swapped+pool[:n])
        tail=[x for x in pool if x not in core and prices.get(x,0)>=50 and x[2] not in third]
        return core+tail[:1]
    by_value=sorted(pool,key=lambda x:-probs[x]*prices.get(x,1)**.25)
    five=unique(k+pool[:1]+by_value)[:5]
    compact=extend(4)
    # Apply the gates only to the original compact order's first tail;
    # never replace a rejected tail with a different longshot.
    head=unique(k+swapped+pool[:4])
    tail=[x for x in compact[len(head):] if probs[x]>=.015 and prices[x]<100]
    lean=unique((k or pool[:1])+[x for x in tail if x[2] not in prior])
    market=sorted(pool,key=lambda x:prices[x]) if prices else pool
    joint=sorted(pool,key=lambda x:pool.index(x)+market.index(x))
    balanced=unique(k+swapped+joint[:4]+tail)
    # Use consensus support only when the combined probability is at least 30%.
    # Keep K3 first. If absent, use the strongest model triple and test the
    # next unrepresented choice only when it starts with boat 1.
    backed=joint[:1] if sum(probs[x] for x in joint[:4])>=.30 else []
    occupied=unique(lean+backed)[:3]
    reserve=[]
    if not k:
        other=next(x for x in pool if x not in occupied)
        if other[0]=='1':
            reserve=[other]
    guard=unique((k or pool[:1])+reserve+backed+lean)[:2]
    assert 1<=len(guard)<=2
    return {'xGuard':guard,'xLean':lean,'xConsensus':balanced,'xThirdBase':base,'xCompact':compact,'xWide':extend(5),'xFive':five}

def decide(o,kind,v,counts,rough=None):
    venue=[Counter(c) for c in model['venue'].get(v,[{}, {}, {}])]
    X,C=w.make_features(o,venue)
    fit=w.distribution(X,C,weights)
    d=w.choose(o,kind,fit,counts)
    f.candidates(o,kind,fit,d)
    tickets={}
    if o['entry'] or o['od3'] or o['ex'] or o['od2']:
        probs={i:sum(a for p,a in fit[2].items() if p[-1]==i) for i in '123456'}
        tickets['third']=[w.order(probs)[:2],[]]
        tickets['X20']=[w.order(fit[1])[:5],[]]
        # Conditional third for each exacta. Ranking P(abc) within ab
        # is equivalent to ranking P(c | ab); no final odds or outcome.
        conditional=[];coverage=[]
        for pair in tickets['X20'][0]:
            possible=[pair+i for i in '123456' if i not in pair]
            ranked=sorted(possible,key=lambda x:(-fit[2][x],x))
            prior=o['t'] or []
            extra=[x for x in ranked if x[2] not in tickets['third'][0] and x[2] not in prior]
            coverage.extend(list(dict.fromkeys(ranked[:1]+extra+ranked))[:2])
            if o['od3'] and ranked[0][2] in prior:
                value=sorted(ranked,key=lambda x:-fit[2][x]*o['od3'][x]**.5)
                ranked=list(dict.fromkeys(ranked[:1]+value))
            conditional.extend(ranked[:2])
        assert len(set(conditional))==10
        tickets['pairThird']=[conditional,[]]
        tickets['pairCover']=[coverage,[]]
    if d.get('pairs'):
        for name in ['pairs','flip','blend5','value5']:
            tickets[name]=[d[name],[]]
    if d.get('ref'):
        for name in ['K3','K','A3','ref','A','C','D']:
            tickets[name]=[d[name],[]]
        k=d['K3']
        if rough is not None:
            proposal=rough_three.select(k,d['ref'],d['bucket']=='early',o['pairs'],o['t'],o['od3'],fit[2])
            if proposal:rough.update(proposal)
        tickets['priceGate']=[d['K'] if o['od3'] else k,[]]
        tickets['trio']=[[],list(dict.fromkeys(''.join(sorted(x)) for x in k))]
        if 'third' in tickets:
            tickets['K3cross']=[list(dict.fromkeys(k+[x[0]+x[2]+x[1] for x in k if x[1] in tickets['third'][0]])),[]]
        primary=[] if d['extra'] and len(k)==1 else k[:1]
        tickets['firstAsTrio']=[d['extra'],[''.join(sorted(x)) for x in primary]]
        tickets['splitStrong']=tickets['firstAsTrio'] if d['agree'] else tickets['K3']
    if 'X20' in tickets:
        compact=compact_orders(tickets['X20'][0],tickets['third'][0],d.get('K3',[]),fit[2],o['od3'] or {},o['t'] or ())
        tickets.update({name:[p,[]] for name,p in compact.items()})
    return tickets

def publish(day):
    now=time.time()
    path=Path('published')/day/'x20.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(path.read_text()) if path.exists() else dict(day=day,version=1,races={})
    active=None
    if day>=live.START:
        primary=data.get('primary',{})
        if not any(m['all']['saved'] for m in primary.get('methods',{}).values()):
            primary={}
        active=live.load_daily(path.parent.parent,day,primary.get('modelDay'))
        identifier=live.model_id(active)
        if 'model' in primary:assert primary['model']==identifier
    logs=defaultdict(list)
    rows=json.loads(json.dumps(run(day),allow_nan=False))
    for r in rows:
        k,v,cut=r['k'],r['v'],r['cut']
        if now<cut-480:continue
        if k not in data['races']:
            data['races'][k]=dict(cut=cut,methods={})
            if active and time.time()<cut-120:
                data['races'][k]['release']=live.VERSION
                if day>=rank31.START and not r.get('cancelled'):
                    data['races'][k]['rankRelease']=rank31.RULE
        row=data['races'][k]
        if row['cut']!=cut:continue
        if r.get('cancelled') and row.get('rankRelease')==rank31.RULE:
            saved=row['methods'].get(rank31.KEY)
            if saved and 'result' not in saved:saved['cancelled']=True
        for m,o in r['windows'].items():
            m=int(m)
            a=o['decision']
            if now<a:continue
            prior=[x for t,x in logs[m,v] if t<=a]
            counts={i:(sum(i in h for h in prior),sum(h.get(i,0) for h in prior)) for i in 'FET'}
            if r['w'] and r['settled']:
                h={};win=r['w']
                if o['ax']:
                    fixed,excluded=o['ax']
                    h.update(F=all(i in win for i in fixed),E=all(i not in win for i in excluded))
                if o['t']:h['T']=win[2] in o['t']
                logs[m,v].append((r['settled'],h))
            if row.get('done') or time.time()>=cut-120:continue
            if active and row.get('release')==live.VERSION:
                rules=live.ALL_RULES if (row.get('rankRelease')==rank31.RULE and
                        not r.get('cancelled') and not r.get('w')) else live.RULES
                need=set(rules)-row['methods'].keys()
                if need:
                    assert a==cut-m*60
                    predictions=live.forecast(o,r['kind'],v,counts,active,need)
                    live.freeze(row,m,predictions,time.time(),identifier)
            rough={} if (day>=rough_three.START and time.time()<cut-120 and
                         rough_three.KEY not in row['methods']) else None
            for name,(p,u) in decide(o,r['kind'],v,counts,rough).items():
                if name in ('pairThird','pairCover','K3cross','xThirdBase','xCompact','xWide','xFive','xLean','xConsensus','xGuard') and time.time()>=cut-120:continue
                if p or u:
                    row['methods'].setdefault(name,dict(p=p,u=u,m=m,at=int(time.time()),live=time.time()<cut-120))
            rough_three.freeze(day,row,m,rough,time.time())
        if now>=cut-300:row['done']=True
        if not r['w'] or not r['settled'] or r['settled']>now:continue
        if row.get('win') and row['win']!=r['w']:continue
        row['win']=r['w']
        r['void3']=r['trio']==0
        for name,z in row['methods'].items():
            if 'result' in z:continue
            if name in live.ALL_RULES and z.get('rule')==live.ALL_RULES[name]:
                live.grade(r,name,z)
                continue
            p,u=z['p'],z['u']
            if name=='third':
                z['result']=[int(r['w'][2] in p),0,0]
                continue
            if u and r['trio'] is None:continue
            t=basket(r,p,u) if u else settle(r,p)
            z['result']=[int(t[4]>0),t[2],t[3]]
            if name==rough_three.KEY:
                z['high']=r['pay']>=3000
                z['refund']=t[5]
    if active:
        primary=live.summarize(data,active)
        stats={k:v['all']['saved'] for k,v in primary['methods'].items()}
        print('X20 primary',day,primary['modelDay'],stats)
    from paired_monitor import track
    track(data,path.parent.parent)
    path.write_text(json.dumps(data,separators=(',',':'),sort_keys=True,allow_nan=False))
    print(day,len(rows),len(data['races']),Counter(n for x in data['races'].values() for n in x['methods']))
if __name__=='__main__':publish(sys.argv[1])
