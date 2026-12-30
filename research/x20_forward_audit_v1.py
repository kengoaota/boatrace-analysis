"""Read-only audits alongside the frozen forward comparison. No edits to candidates.
Only the sidecar below sees exacta_reference; it cannot change the replay input.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import gzip, hashlib, json, re
from x20_replay_cash import summary, settle

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def seen(log):
    times={}
    for s in Path(log).read_text().splitlines():
        if s.startswith('@'): at=int(s[1:])
        elif s: times.setdefault(s,at)
    return times

def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}

def instant(s):
    try:
        t=datetime.fromisoformat(s)
        return t.timestamp() if t.tzinfo else None
    except (ValueError,TypeError):return None

def five(day,k,cut,records,ind):
    hhmm=cut.strftime('%H%M')
    path=f'live/{day}/exacta_reference/{k}/{hhmm}.json'
    xp=f'{day}/exacta_x20_predictions/{k}/{hhmm}/exacta.json'
    a=read(Path('live-snapshot')/path)
    x=read(Path('ind-snapshot')/xp)
    if path not in records or xp not in ind:return 'missing_file_or_time'
    if not all(r.get('key')==k and instant(r.get('cutoff'))==cut.timestamp()
        and r.get('retrospective') is False and r.get('virtual_only') is True for r in (a,x)):return 'invalid_header'
    if x.get('policy')!='exacta-x20-marginal-v1' or x.get('display_enabled') is False:return 'invalid_x20'
    dates=[records[path],ind[xp],instant(x.get('calculated_at')),instant(x.get('source_calculated_at'))]
    if not all(dates) or dates[-1]>dates[-2]:return 'invalid_time'
    names=['exacta_market','exacta_market_15m','trifecta_market_marginal','trifecta_market_marginal_15m']
    picks=[]
    for m in [a.get('methods',{}).get(t,{}) for t in names]+[x]:
        p=[str(y.get('combination','')).replace('-','') for y in m.get('ranked',[])[:5]]
        if len(set(p))!=5 or any(not re.fullmatch('[1-6]{2}',y) or y[0]==y[1] for y in p):return 'incomplete_lists'
        dates.append(instant(m.get('calculated_at')))
        dates.extend(instant(m[t]) for t in ('source_odds_at','source_publisher_at','exacta_odds_at') if m.get(t))
        picks+=p
    if not all(dates):return 'invalid_time'
    return dict(at=max(dates),votes=dict(Counter(picks)))

def sidecar(day,file):
    root=Path('live-snapshot/live')/day
    races=read(root/'schedule.json')['races']
    base={r['k'] for r in json.loads(gzip.decompress(file.read_bytes()))}
    assert base.issubset(races)
    records=seen('references.txt');ind=seen('side.txt')
    saved={};missing={};venues=Counter();status=Counter()
    for k,r in races.items():
        venues[k[:2]]+=1
        result=read(root/'results'/(k+'.json'))
        status[result.get('status','missing')]+=1
        if k not in base:
            missing[k]=[r.get('status'),result.get('status','missing'),r.get('deadline_jst')]
            continue
        cut=datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00')
        saved[k]=five(day,k,cut,records,ind)
    payload=dict(venues=venues,resultStatus=status,ungraded=missing,five=saved)
    from x20_skip_signal import START
    if day>=START:
        from x20_skip_weather import extract
        payload['surface']=extract(Path('live-snapshot'),day,seen('settlements.txt'))
    return payload

def change(z,old,new):
    a=[e for e in z if set(e[old])!=set(e[new])]
    added=[settle(e,list(set(e[new])-set(e[old]))) for e in a]
    cut=[settle(e,list(set(e[old])-set(e[new]))) for e in a]
    win=sum(e['w'] in e[new] and e['w'] not in e[old] for e in a)
    lost=sum(e['w'] not in e[new] and e['w'] in e[old] for e in a)
    return dict(changed=len(a),gained=win,lost=lost,added=summary(added),removed=summary(cut),
                delta=summary(added)[5]-summary(cut)[5])

def test23(base,votes):
    # One extra reversed 2nd/3rd finish only on wide lists and a singleton
    # new exacta. Same-count counterfactual replaces the corresponding ticket.
    if len(votes)>=9:
        for i,p in enumerate(base):
            q=p[0]+p[2]+p[1]
            if q not in base and votes.get(q[:2])==1:
                return base+[q],base[:i]+[q]+base[i+1:]
    return base,base

def check_day(day,x,rows,out,g,watch,emit):
    side=read(Path(x['path']+'.audit.json'))
    data={r['k']:r for r in rows if r['day']==day}
    assert len(data)+len(side['ungraded'])==x['stats']['scheduled']
    kept={e['k']:e for e in g}
    causes={};missing=Counter();sources=Counter();states=Counter()
    predictions=[];extras=[];counts=Counter()
    for k,r in sorted(data.items()):
        flags=[]
        for t in (8,5):
            obs=r['windows'][str(t)]
            picked=out[t][day,k].get('ref')
            reason=('ready' if picked else 'no_X20_and_third' if not obs['pairs'] and not obs['t']
                else 'no_X20' if not obs['pairs'] else 'no_third' if not obs['t'] else 'all_pairs_conflict_with_third')
            flags.append(reason)
        states['/'.join(flags)]+=1
        if k not in kept:
            assert 'ready' not in flags
            causes[k]=flags
            continue
        e=kept[k];t=e['minute']
        assert t==(8 if flags[0]=='ready' else 5) and flags[0 if t==8 else 1]=='ready'
        assert e['decision']==r['cut']-60*t
        sources[e['mode']]+=1
        obs=r['windows'][str(t)]
        for name in ['od2','od3','entry','ex','ax','file','explicit']:
            missing[name]+=int(not bool(obs[name]))
        predictions.append([k,t,e['source'],e['bucket'],*[e[m] for m in watch]])
        f=side['five'][k]
        if isinstance(f,str):reason=f
        elif f['at']>e['decision']:reason='not_yet_committed_or_calculated'
        else:reason='ok'
        votes=f['votes'] if reason=='ok' else {}
        counts[reason]+=1
        plus,swap=test23(e['K3'],votes)
        assert len(swap)==len(e['K3']) and len(plus)-len(swap) in (0,1)
        extras.append(dict(e,KfirstOnly=e["K"][:1],plus23=plus,swap23=swap,width=len(votes)))
    emit('predOnly_'+day,digest(predictions))
    emit('missing_'+day,dict(venues=side['venues'],resultStatus=side['resultStatus'],ungraded=side['ungraded'],
        excluded=causes,at8_at5=states,absentAtDecision=missing,mode=sources,fiveAvailability=counts))
    emit('settleOnly_'+day,digest([[k,r['w'],r['pay'],r['pay2'],r['refund'],r.get('trio')] for k,r in sorted(data.items())]))
    emit('variantHash_'+day,digest([[e['k'],e['minute'],e['width'],e['plus23'],e['swap23'],e['KfirstOnly']] for e in extras]))
    return extras

def checks(z,exact,tag,watch,methods,emit):
    def sc(a,m):return summary([settle(e,e[m]) for e in a if e.get(m)])
    def allscores(a):return {m:sc(a,m) for m in watch}
    emit('delta_'+tag,{m:change(z,'ref',m) for m in watch[1:]}|{'K_to_K3':change(z,'K','K3')})
    emit('format_'+tag,{mode:allscores([e for e in z if e['mode']==mode]) for mode in sorted({e['mode'] for e in z})})
    emit('points_'+tag,{m:{str(i):sc([e for e in z if len(e[m])==i],m)
                          for i in sorted({len(e[m]) for e in z})} for m in watch})
    emit('venue_'+tag,{v:allscores([e for e in z if e['v']==v]) for v in sorted({e['v'] for e in z})})
    emit('price_'+tag,{str(t):{m:sc([e for e in z if e['od3']==t],m) for m in ('K','K3')} for t in (True,False)})
    # Sensitivity to the shared extra slot. Dec 28 was seen before this test.
    emit('firstOnly_'+tag,dict(first=sc(z,'KfirstOnly'),fromK=change(z,'K','KfirstOnly'),
         fromK3=change(z,'K3','KfirstOnly'),extra=sc(z,'extra')))
    emit('thirdSource_'+tag,{kind:allscores([e for e in z if e['kind']==kind])
                                for kind in sorted({e['kind'] for e in z})})
    two={m:sc(exact,m) for m in methods}
    passed=[m for m,s in two.items() if s[0] and s[1]*5>=4*s[0] and s[4]>=s[3]]
    emit('exact8_5_'+tag,dict(results=two,passBoth=passed))
    def band(a):
        return [len(a),sum(e['pay']>=3000 for e in a),sum(e['pay']>=3000 and e['w'] in e['K3'] for e in a),
                sum(e['pay']>=3000 and e['w'] in e['plus23'] for e in a)]
    emit('trial23_'+tag,dict(K3=sc(z,'K3'),plus=sc(z,'plus23'),replace=sc(z,'swap23'),
        versusBase=change(z,'K3','plus23'),sameCost=change(z,'K3','swap23'),
        byWidth={name:band([e for e in z if lo<=e['width']<=hi]) for name,lo,hi in
                  [('unavailable',0,0),('5-8',5,8),('9-10',9,10),('11+',11,25)]}))

def verify(manifest,rows,out,future,freeze,watch,methods,emit):
    exact=freeze(out,'pairs')
    pool=[]
    for day,x in sorted(manifest.items()):
        g=[e for e in future if e['day']==day]
        z=check_day(day,x,rows,out,g,watch,emit)
        checks(z,[e for e in exact if e['day']==day],day,watch,methods,emit)
        if day>'2026-12-28':pool.extend(z)
    checks(pool,[e for e in exact if e['day']>'2026-12-28'],'prospective',watch,methods,emit)

    # This supplementary study is isolated from the seven original scores,
    # original ledger digests, supplemental baskets and review_signal.
    shadow_pairs(pool,rows,emit)
    lead_study(pool,emit)
    from x20_prefix_followup import report as second_study_report
    controls=second_study_report(pool,rows,emit)
    from x20_skip_signal import forward
    forward(controls or {},rows,manifest,emit)
    if any(day>='2026-12-31' for day in manifest):
        from x20_stability_watch import pair_forward
        pair_forward(rows,manifest,emit)

PAIR_START='2026-12-30'
PAIR_METHODS=('K3','restore','restore30','pairedFlip','K','gate')
def pair_options(core,ref,k,width,book):
    have={p[:2] for p in core}
    prior=[p for p in ref if p[:2] not in have][:1]
    back=[p[1]+p[0]+p[2] for p in prior]
    mirrored=prior if back and back[0] in core else back
    return dict(K3=core,restore=core+prior,
        restore30=core+[p for p in prior if (book or {}).get(p,0)>=30],
        pairedFlip=core+mirrored,K=k,gate=k[:1] if 5<=width<=8 else k)

def shadow_pairs(pool,rows,emit):
    dates={e['day'] for e in pool if e['day']>=PAIR_START}
    if not dates:return
    windows={(r['day'],r['k']):r['windows'] for r in rows if r['day'] in dates}
    by_day={d:[] for d in sorted(dates)}
    for e in pool:
        if e['day'] not in dates:continue
        window=windows[e['day'],e['k']][str(e['minute'])]
        assert window['decision']==e['decision']
        picks=pair_options(e['K3'],e['ref'],e['K'],e['width'],window['od3'])
        assert len(picks['restore'])==len(picks['pairedFlip'])
        by_day[e['day']].append(dict(e,**picks))
    def report(group):
        def describe(m):
            settled=[settle(e,e[m]) for e in group]
            total=summary(settled)
            high=[e for e in group if e['pay']>=3000]
            top=sum(sorted((r[4] for r in settled),reverse=True)[:10])
            return dict(score=total,zero10=round(100*(total[4]-top)/total[3],2),
                high=[len(high),sum(any(p[:2]==e['w'][:2] for p in e[m]) for e in high),
                      sum(e['w'] in e[m] for e in high)])
        return {m:describe(m) for m in PAIR_METHODS}
    for d,g in by_day.items():
        emit('pairStudyHash_'+d,digest(sorted([[e['k'],e['minute'],*[e[m] for m in PAIR_METHODS]] for e in g])))
        emit('pairStudy_'+d,report(g))
    emit('pairStudy_since_20261230',report([e for g in by_day.values() for e in g]))

# Dec 28/29 explored only. Independent matched-cost diagnostic from Dec 30.
# Do not expose settlements, width from later snapshots or odds to the chooser.
def lead_controls(base,a,c,d,width):
    p=base[0]
    agree=len(base)==1 and all(m[0][0]==p[0] for m in (a,c,d))
    wide=agree and width>=9
    return dict(K3=base,all13=[p[::-1]] if agree else base,
                all12=[p[1]+p[0]+p[2]] if agree else base,
                wide13=[p[::-1]] if wide else base,
                wide12=[p[1]+p[0]+p[2]] if wide else base)

def lead_study(pool,emit):
    groups={}
    for e in pool:
        if e['day']<'2026-12-30':continue
        choices=lead_controls(e['K3'],e['A'],e['C'],e['D'],e['width'])
        assert all(len(ts)==len(e['K3']) for ts in choices.values())
        groups.setdefault(e['day'],[]).append((e,choices))
    if not groups:return
    methods=('K3','all13','all12','wide13','wide12')
    def describe(g):
        report={}
        for m in methods:
            cash=[settle(e,b[m]) for e,b in g]
            s=summary(cash)
            win=sorted((t[4] for t in cash),reverse=True)
            high=[(e,b) for e,b in g if e['pay']>=3000]
            delta=[t[3]-settle(e,b['K3'])[3] for (e,b),t in zip(g,cash)]
            report[m]=dict(score=s,changed=sum(b[m]!=b['K3'] for e,b in g),
              high=[len(high)]+[sum(any(p[:i]==e['w'][:i] for p in b[m]) for e,b in high) for i in (1,2,3)],
              zero=[round(100*(s[4]-sum(win[:n]))/s[3],2) if s[3] else None for n in (1,3,10)],
              deltaNet=sum(delta),withoutBestGain=sum(delta)-max([0]+delta))
        return report
    total=[]
    for day,g in sorted(groups.items()):
        total.extend(g)
        emit('leadHash_'+day,digest(sorted([[e['k'],e['minute'],e['width'],*[b[m] for m in methods]] for e,b in g])))
        emit('lead_'+day,describe(g))
    emit('lead_since_20261230',describe(total))
    emit('lead_current_since_20261230',describe([(e,b) for e,b in total if e['source']=='third_place_marginal_fallback']))
