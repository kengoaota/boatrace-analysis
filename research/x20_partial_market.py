"""Research-only reconciliation of confirmed exactas on void 3T/3F races.

No artificial third, no synthetic finish, no alteration to the locked training
sample, daily SHA, WATCH results, or actual saved predictions. Keep these
virtual cash flows separate from the comparable three-finisher population.
"""
from collections import Counter
from datetime import date, datetime, timedelta
from itertools import groupby
from pathlib import Path
import hashlib, json, re, subprocess as sp, sys, unicodedata
from x20_forward_audit_v1 import digest,read
from x20_replay_cash import refund_lanes,settle,row


def stage(day,pin,keys):
    # A cache hit can leave only README files. Use the very same pinned commits
    # and first-parent clock as the normal daily stage, only for missing keys.
    def snapshot(repo,sha,paths,log,other=()):
        assert re.fullmatch('[0-9a-f]{40}',sha)
        def git(*args,**kw):
            sp.run(['git','-C',repo,*args],check=True,**kw)
        since=(date.fromisoformat(day)-timedelta(days=2)).isoformat()
        git('sparse-checkout','set','--no-cone','/README.md')
        git('fetch','--no-tags','--filter=blob:none','--shallow-since='+since+'T00:00:00Z','origin',sha)
        git('checkout','--detach',sha)
        git('sparse-checkout','set','--no-cone',*['/'+p for p in paths+list(other)])
        with open(log,'w') as f:
            git('log','--first-parent','--format=@%ct','--name-only','--no-renames','--',*paths,stdout=f)
    base='live/'+day+'/'
    pages=[base+s+'/'+k+suffix for k in keys for s,suffix in
           [('timed','/'),('morning_entries','.json'),('recovery_entries','.json'),('exhibition_live','/')]]
    snapshot('live-snapshot',pin['live'],pages,'settlements.txt',[base+'schedule.json',base+'results/'])
    folders=[day+'/'+s+'/'+k+'/' for k in keys for s in
             ('predictions','x20_predictions','axis_predictions','exacta_x20_predictions')]
    snapshot('ind-snapshot',pin['ind'],folders,'changes.txt')


def source(day,key,cut):
    import axis_trend_input_20261227 as feed
    import timing_deep_20261227 as td
    base=dict(day=day,k=key,cut=cut)
    x,xt=feed.source(base,'x20_predictions','X20_60d_venue_frozen')
    a,at=feed.source(base,'axis_predictions','axis')
    g,gt=feed.source(base,'predictions','G_independent_positions')
    pairs=td.ranking(x)[0] if x else None
    _,third,kind=td.ranking(g)
    direct=td.axes(a)
    backup=td.axes(dict(x,exclusion=x.get('exclusion24'))) if x else None
    aux,auxat=feed.source(base,'exacta_x20_predictions','exacta')
    path=td.D/day/'x20_predictions'/key/cut.strftime('%H%M')/'X20_60d_venue_frozen.json'
    same=bool(x and aux and aux.get('source_sha256')==hashlib.sha256(path.read_bytes()).hexdigest()
              and [v['combination'].replace('-','') for v in aux.get('ranked',[])]==pairs)
    windows={}
    for m in (8,5):
        dt=cut-timedelta(minutes=m)
        stamp=dt.timestamp()
        ax=direct if at<=stamp and direct else backup if xt<=stamp else None
        obs=feed.features7(feed.L/day,key,cut,dt)
        # The explicit comparison flag is never needed by the fixed WATCH or exacta methods.
        windows[str(m)]=dict(decision=stamp,ax=ax,pairs=pairs if xt<=stamp else None,
          t=third if gt<=stamp else None,mode=x.get('g_source_mode','unknown') if x and xt<=stamp else 'missing',
          file=same and max(auxat,xt)<=stamp,explicit=False,**obs)
    times={k:(v if v!=float('inf') else None) for k,v in dict(x20=xt,third=gt,axis=at,exacta=auxat).items()}
    return dict(day=day,k=key,v=key[:2],kind=kind,cut=cut.timestamp(),windows=windows,times=times)


def decode(day,k,cut):
    raw=read(Path('live-snapshot/live')/day/'results'/(k+'.json'))
    if raw.get('status')!='confirmed' or (int(raw['venue']),int(raw['race']))!=tuple(map(int,k.split('-'))):
        return None
    if datetime.fromisoformat(raw['fetched_at'])<=cut:return None
    t={}
    for table in raw['tables']:
        for rec in table:
            c=[unicodedata.normalize('NFKC',str(v)).strip() for v in rec]
            if len(c)<3 or c[0] not in ('3連単','3連複','2連単'):continue
            t[c[0]]=(c[1],re.sub('[^0-9]','',c[2]))
    if any(t.get(s)!=('不成立','100') for s in ('3連単','3連複')):return None
    pair,price=t.get('2連単',('',''))
    w=''.join(re.findall('[1-6]',pair))
    refunds=refund_lanes(raw)
    if len(w)!=2 or len(set(w))!=2 or not price or int(price)<=0 or set(w)&set(refunds):return None
    return dict(day=day,v=k[:2],w=w,pay2=int(price),refund=refunds,void3=True,voidTrio=True)


def extract(day,keys):
    pins=read(Path('research/x20_forward_request.json'))
    stage(day,pins[day],keys)
    schedule=read(Path('live-snapshot/live')/day/'schedule.json')['races']
    result={}
    for key in keys:
        cut=datetime.fromisoformat(day+'T'+schedule[key]['deadline_jst']+':00+09:00')
        inputs=source(day,key,cut)
        value=decode(day,key,cut)
        if value:result[key]=[inputs,value]
    Path('partial-market-input.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False))


def freeze(r,out,w,chooser,watch,exact,model):
    from x20_pair_probability import design,distribution,arrange
    from x20_margin_watch import lock
    from x20_rescue_watch import ordered_pair
    day,v,k=r['day'],r['v'],r['k']
    venue=[Counter(x) for x in model['venue'].get(v,[{}, {}, {}])]
    picks={}
    for m in (8,5):
        o=r['windows'][str(m)]
        assert o['decision']==r['cut']-60*m
        if not o.get('pairs'):continue
        prior=[x for (d,_),x in out[m].items() if d==day and x['v']==v and x['decision']<o['decision']
               and x['settled'] and x['settled']<=o['decision']]
        counts={i:(sum(i in h['hits'] for h in prior),sum(h['hits'].get(i,0) for h in prior)) for i in 'FET'}
        X,C=w.make_features({j:o[j] for j in ['entry','ex','od2','od3']},venue)
        fit=w.distribution(X,C,[w.np.asarray(t) for t in model['weights']])
        e=w.choose(o,r['kind'],fit,counts)
        chooser(o,r['kind'],fit,e)
        if e.get('pairs') and 'exact' not in picks:
            mat,market,book=design(o)
            prob=distribution(mat,w.np.asarray(model['pair']))
            b=arrange(prob,market,o['pairs'])
            info=dict(key=(day,k),minute=m,book=book,source=o['mode'],market=market,x=o['pairs'])
            picks.update(exact={j:e[j] for j in exact},minute2=m,fit10=b['fit10'],mass80=b['mass80'],
                margin=lock(info,b['mass80'],prob)[-1],sparse=ordered_pair(info,b['mass80'],prob)['new'])
        if e.get('ref'):
            picks.update(watch={j:e[j] for j in watch},minute3=m,book3=bool(o['od3']),
              rank31=e['A']+list(e['prefixTest'][1][:1]))
            break
    return picks


def forward(manifest,rows,out,w,chooser,watch,exact,emit):
    from x20_calibration_fit import block,fit
    pins=read(Path('research/x20_forward_request.json'))
    for day,meta in sorted(manifest.items()):
        side=read(Path(meta['path']+'.audit.json'))
        keys=sorted(k for k,x in side['ungraded'].items() if x[1]=='confirmed')
        if not keys:continue
        name='partialMarket_'+day
        archived=read(Path('research/results/x20_forward_daily_'+day.replace('-','')+'.json')).get(name)
        pins2={j:pins[day][j] for j in ('live','ind')}
        if archived and archived['inputs']==pins2 and archived['sha']==meta['sha']:
            emit(name,archived)
            continue
        sp.run([sys.executable,__file__,day,*keys],check=True)
        observations=read(Path('partial-market-input.json'))
        result=dict(inputs=pins2,sha=meta['sha'],unresolved=sorted(set(keys)-set(observations)),events={})
        if observations:
            parts=[]
            history=sorted((r for r in rows if r['day']<day),key=lambda x:x['day'])
            for _,it in groupby(history,key=lambda x:x['day']):
                parts.append(block(parts,list(it)))
            model=fit(parts,day)
            result['train']=model['train']
            # Reproduce the unmodified daily selections before valuing any additional exposure.
            controls=[]; discrepancies=[]
            for r in sorted((r for r in rows if r['day']==day),key=lambda x:x['k']):
                p=freeze(r,out,w,chooser,watch,exact,model)
                key=(day,r['k'])
                for field,gate,names in [('exact','pairs',exact),('watch','ref',watch)]:
                    old=next((out[t][key] for t in (8,5) if out[t][key].get(gate)),None)
                    if p.get(field)!=({j:old[j] for j in names} if old else None):discrepancies.append([key,field])
                if 'exact' in p:controls.append([key,p['minute2'],{j:p[j] for j in ('fit10','mass80')}])
            result.update(massCheck=digest(controls),mismatches=discrepancies,checked=len(controls))
            if not discrepancies:
                for k,(r,value) in observations.items():
                    p=freeze(r,out,w,chooser,watch,exact,model)
                    # No invented finish, no payout feedback into the model.
                    tri={};two={}
                    if 'watch' in p:
                        for label,ts in {**p['watch'],'rank31':p['rank31']}.items():
                            tri[label]=row(value,ts,0,void=True)[2:]
                    if 'exact' in p:
                        for label,ts in {**p['exact'],**{m:p[m] for m in ('mass80','fit10','margin','sparse')}}.items():
                            two[label]=settle(value,ts)[2:]
                    result['events'][k]=dict(cut=r['cut'],sourceTimes=r['times'],windowHash=digest(r['windows']),
                      decisionHash=digest([k,p]),settlementHash=digest([k,value]),exacta=value,
                      minute2=p.get('minute2'),minute3=p.get('minute3'),hasBook3=p.get('book3'),
                      savedFiveMatched=any(o['file'] and o.get('pairs') for o in r['windows'].values()),
                      voidCash=tri,exactCash=two)
        emit(name,result)


if __name__=='__main__':
    extract(sys.argv[1],sys.argv[2:])
