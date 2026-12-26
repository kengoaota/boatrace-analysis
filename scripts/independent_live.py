"""Read-only prospective A-H reference inference, with explicit per-family history coverage."""
import argparse,sys,json,gzip,hashlib,re,unicodedata
from collections import defaultdict
from pathlib import Path
from datetime import date,datetime,timedelta
import numpy as np,joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,parse_results,put,read,summarize
from model.preview_policy import select_preview
from model.runtime import JST
from model.third_place_independent import predict as predict_third_place
from model.third_exacta_link import select_additional_exacta
from model.trifecta import settle
from model.exhibition14_dual import settle_trio
POLICY='independent-AH-live-v1'
NAMES=('A_current14','B_skill_course','C_exhibition','D_equipment','E_venue','F_recent_form','G_independent_positions','H_ensemble','K_conditional','N_two_head','O4_venue','Q','T1','T2','T3','U','V')
CHAIN_MODELS=frozenset(('Q','T1','T2','T3','U','V'))
def selected_models(raw):
    names=tuple(x.strip() for x in (raw or '').split(',') if x.strip()) or NAMES
    unknown=set(names)-set(NAMES)
    if unknown:raise ValueError('unknown model selection: '+','.join(sorted(unknown)))
    return names
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):return unicodedata.normalize('NFKC',str(x)).strip()

def third_place_history(state):
    """Convert the saved finish history into the independent G-model shape."""
    history=defaultdict(list)
    for record in (state or {}).get('finishes',[]):
        try:
            _,venue,_,rows=record
            for row in rows:
                lane,registration,finish,start=(list(row)+[None]*4)[:4]
                history[(int(venue),int(registration))].append(
                    (int(lane),int(finish),None,float(start) if start is not None else None)
                )
        except (TypeError,ValueError,IndexError):
            continue
    return history

def third_place_odds(root, key, cutoff, now):
    """Return only a complete, pre-cutoff 3T quote book.

    The value correction must never consume a quote captured after the race
    cutoff.  Missing or partial books deliberately fall back to the
    probability-only third-place rank.
    """
    payload=read(root/'current_odds_reference'/key/'odds3t.json',{})
    if not isinstance(payload,dict) or payload.get('status')!='saved':
        return None
    if payload.get('matrix_complete') is not True:
        return None
    try:
        fetched=datetime.fromisoformat(str(payload.get('fetched_at')))
    except (TypeError,ValueError):
        return None
    if not (fetched < cutoff and fetched <= now):
        return None
    odds=payload.get('odds')
    if not isinstance(odds,dict) or len(odds)!=120:
        return None
    return odds

def third_place_payload(prediction):
    """Serialize the entry-only fallback without pretending it is a 120-order model."""
    payload={
        'ranked_boats':[int(x) for x in prediction.get('ranked_boats',[])[:3]],
        'candidate':prediction.get('candidate'),
        'decision':prediction.get('decision'),
        'probabilities':prediction.get('probabilities'),
        'evidence':prediction.get('evidence'),
    }
    for name in (
        'probability_ranked_boats', 'balanced_ranked_boats', 'roi_ranked_boats',
        'value_scores', 'payout_proxy', 'target_band_proxy',
        'target_band_share', 'inputs', 'selection_mode', 'model', 'reason',
    ):
        if name in prediction:
            payload[name]=prediction[name]
    return payload

def third_linked_recovery(root, key, cutoff, third):
    """Select one additional exacta pick from the frozen same-race exacta book."""
    latest=read(root/'exacta_latest.json',{})
    for race in latest.get('races',[]):
        if not isinstance(race,dict) or race.get('key')!=key or race.get('cutoff')!=cutoff.isoformat():
            continue
        return select_additional_exacta(race.get('methods',{}),third)
    return None

def prediction_payload(name,prediction,linked=None):
    if name=='G_independent_positions' and isinstance(prediction,dict):
        payload=third_place_payload(prediction)
        if linked:
            payload['third_linked_recovery']=linked
        return payload
    return summarize(prediction)
def winners(raw):
    """Return unique positive 3t/3f winners; no inferred winners from finishes."""
    out={'3連単':set(),'3連複':set()}
    for tab in raw.get('tables',[]):
        if not tab or not tab[0] or norm(tab[0][0])!='勝式':continue
        market=''
        for row in tab[1:]:
            c=list(map(norm,row))
            if not c:continue
            if c[0] in ('3連単','3連複','2連単','2連複','拡連複','単勝','複勝'):market=c.pop(0)
            elif not c[0]:c.pop(0)
            if market not in out or len(c)<2:continue
            a=tuple(map(int,re.findall('[1-6]',c[0])));p=re.sub('[^0-9]','',c[1])
            if len(a)==len(set(a))==3 and p and int(p)>0:out[market].add(a if market=='3連単' else tuple(sorted(a)))
    if len(out['3連単'])==len(out['3連複'])==1:
        a=next(iter(out['3連単']));b=next(iter(out['3連複']))
        if tuple(sorted(a))==b:return a
    return None
def append_history(st,base,live,today,now,recovered=None):
    """Extend frozen state with actual saved data, never fabricate a missing exhibition."""
    coverage={};d=base+timedelta(days=1)
    while d<today:
        root=live/str(d);sch=read(root/'schedule.json',{}).get('races',{})
        c=dict(scheduled=len(sch),normal=0,exhibition=0,short=0,cancelled=0,result_missing=0,entry_missing=0,exhibition_missing=0,payout_missing=0)
        if not sch:c['result_missing']=1
        supplement=read(recovered/str(d)/'history.json',{}) if recovered else {}
        if supplement.get('date')!=str(d) or not supplement.get('retrospective') or not supplement.get('source_sha256'):supplement={}
        c['recovered_exhibition']=0;c['official_absence_excluded']=0
        for key,r in sorted(sch.items()):
            try:cut=datetime.fromisoformat(f"{d}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
            except (KeyError,ValueError,TypeError):c['result_missing']+=1;continue
            rev=cut.strftime('%H%M');rr=records(root,key,rev)
            b,_=entry(root,key,rr,cut-timedelta(microseconds=1))
            raw=read(root/'results'/f'{key}.json',{})
            try:valid=raw.get('status') in ('confirmed','cancelled') and cut<=datetime.fromisoformat(raw['fetched_at'])<=now
            except (ValueError,KeyError,TypeError):valid=False
            if not valid:c['result_missing']+=1
            elif raw['status']=='cancelled':c['cancelled']+=1;continue
            preview=select_preview(rr,cut,cut-timedelta(microseconds=1))
            ex=None
            if not b and valid:
                identities=supplement.get('races',{}).get(key,{}).get('historical_entry_identity',[])
                parsed_identity=parse_results(raw)
                if parsed_identity and len(identities)==6 and {l for l,reg in identities}==set(range(1,7)) and all(parsed_identity[l][0]==reg for l,reg in identities):
                    b={l:(reg,) for l,reg in identities}
                    c['recovered_entry_identity']=c.get('recovered_entry_identity',0)+1
            if not b:c['entry_missing']+=1
            if b and preview:
                ex=[float(x['exhibition_time']) for x in sorted(preview['preview']['boats'],key=lambda a:int(a['boat']))]
                st['exhibitions'].append([d.toordinal(),v,n,[[l,b[l][0],ex[l-1]] for l in range(1,7)]])
                c['exhibition']+=1
            elif b:
                exrow=supplement.get('races',{}).get(key,{}).get('exhibition',[])
                if len(exrow)==6 and sorted(x[0] for x in exrow)==list(range(1,7)) and all(b[x[0]][0]==x[1] and np.isfinite(x[2]) and 5<x[2]<9 for x in exrow):
                    ex=[x[2] for x in sorted(exrow)]
                    st['exhibitions'].append([d.toordinal(),v,n,[[l,b[l][0],ex[l-1]] for l in range(1,7)]])
                    c['exhibition']+=1;c['recovered_exhibition']+=1
                else:
                    exc=supplement.get('verified_nonstandard_exhibition',{}).get(key,{})
                    declared=exc.get('absent_lanes',[])
                    official_absent=[]
                    if valid:
                        for tab in raw.get('tables',[]):
                            if not tab or list(map(norm,tab[0][:3]))!=['着','枠','ボートレーサー']:continue
                            for row in tab[1:]:
                                if len(row)>=3 and norm(row[0])=='欠' and norm(row[1]) in ('1','2','3','4','5','6'):
                                    official_absent.append(int(norm(row[1])))
                    evidence=exc.get('exhibition',[])
                    verified_absence=(exc.get('status')=='official_confirmed_absence' and declared and sorted(declared)==sorted(official_absent) and len(evidence)==6 and {x['lane'] for x in evidence}==set(b) and all(b[x['lane']][0]==x['registration'] and (x['exhibition_time'] is None if x['lane'] in declared else isinstance(x['exhibition_time'],(int,float)) and 5<x['exhibition_time']<9) for x in evidence))
                    if verified_absence:c['official_absence_excluded']+=1
                    else:c['exhibition_missing']+=1
            else:c['exhibition_missing']+=1
            if not valid:continue
            try:parsed=parse_results(raw)
            except (ValueError,TypeError,KeyError):c['result_missing']+=1;continue
            if parsed:
                # Historical annual_form_audit uses all normal six-finisher results,
                # not just the complete exhibition cohort.
                st['finishes'].append([d.toordinal(),v,n,[[l,*parsed[l]] for l in range(1,7)]])
                c['normal']+=1
            win=winners(raw)
            if not win:
                c['payout_missing']+=1;continue
            if b and ex is not None:
                if parsed and any(b[l][0]!=parsed[l][0] for l in b):
                    c['entry_missing']+=1;continue
                st['short'].append([d.toordinal(),v,n,[[l,b[l][0],int(l==win[0]),int(l in win)] for l in range(1,7)]])
                c['short']+=1
        coverage[str(d)]=c;d+=timedelta(days=1)
    return coverage
def run(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from independent_live_features import indices,build,predict,base,ORD,rel
    active=selected_models(getattr(a,'models',''))
    backfill=bool(getattr(a,'backfill',False))
    today=datetime.now(JST).date();root=a.live/str(today);dest=a.out/str(today)
    m=read(a.linear/'manifest.json',{});lp=a.linear/'linear.json'
    if sha(lp)!=m['files']['linear.json']:raise ValueError('linear checksum mismatch')
    weights=read(lp);verified=set(m['verified'])
    state_manifest=read(a.state/'manifest.json',{});state_ready=False;models=None;idx=None;coverage={};history_error=None;third_history={}
    if state_manifest:
        try:
            for name in ('history.json.gz','linear.json','G.joblib'):
                if sha(a.state/name)!=state_manifest['files'][name]:raise ValueError('state checksum mismatch')
            if sha(a.state/'linear.json')!=sha(lp):raise ValueError('linear state differs')
            cache_path=dest/'history_cache.json.gz'
            cache_key=getattr(a,'history_source_sha','') or sha(a.state/'manifest.json')
            cached={}
            try:
                cached=json.loads(gzip.decompress(cache_path.read_bytes()))
            except (FileNotFoundError,OSError,EOFError,json.JSONDecodeError,TypeError,ValueError):
                cached={}
            cache_hit=(cached.get('cache_key')==cache_key and isinstance(cached.get('state'),dict))
            if cache_hit:
                st=cached['state']
                coverage=cached.get('coverage',{})
            else:
                st=json.loads(gzip.decompress((a.state/'history.json.gz').read_bytes()))
                coverage=append_history(st,date.fromisoformat(state_manifest['history_through']),a.live,today,datetime.now(JST),a.recovered)
                dest.mkdir(parents=True,exist_ok=True)
                temp=cache_path.with_suffix('.tmp')
                with gzip.open(temp,'wt',encoding='utf-8') as fh:
                    json.dump({'cache_key':cache_key,'state':st,'coverage':coverage},fh,ensure_ascii=False,separators=(',',':'))
                temp.replace(cache_path)
            print(f'History cache: {"hit" if cache_hit else "rebuilt"}')
            third_history=third_place_history(st)
            idx=indices(st);models=joblib.load(a.state/'G.joblib');state_ready=True
        except (OSError,ValueError,KeyError,TypeError) as e:history_error=str(e)
    else:history_error='full feature parity state not yet exported'
    needs_chain=bool(set(active)&CHAIN_MODELS)
    if needs_chain:
        from scripts.chain_live_runtime import load_chain, extend_predictions
        chain=load_chain(a,today)
    else:
        chain=dict(status='not_requested',coverage=None,course_incomplete=False)
    sch=read(root/'schedule.json',{}).get('races',{});latest=[]
    def linear_predict(x,w):
        i,j,k=ORD.T;z=np.exp(np.clip(np.asarray(w)@x.T,-30,30));q=z[0,i]/z[0].sum();q*=z[1,j]/(z[1].sum()-z[1,i]);q*=z[2,k]/(z[2].sum()-z[2,i]-z[2,j]);return q
    prior={x['key']:x for x in read(dest/'latest.json',{}).get('races',[]) if 'key' in x}
    for key,r in sorted(sch.items(),key=lambda item:(item[1].get('deadline_jst') or '99:99',item[0])):
        try:cut=datetime.fromisoformat(f"{today}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
        except (KeyError,TypeError,ValueError):continue
        rev=cut.strftime('%H%M');now=datetime.now(JST);past_backfill=backfill and now>=cut;saved={};reason='waiting for predeadline observations'
        for name in active:
            p=dest/'predictions'/key/rev/(name+'.json')
            s=read(p,{})
            if s:saved[name]=s
        if (((r.get('status')=='scheduled' and cut-timedelta(minutes=20)<=now<cut)
             or (past_backfill and r.get('status')!='cancelled'))
                and len(saved)<len(active)):
            rr=records(root,key,rev)
            source_limit=cut-timedelta(microseconds=1) if past_backfill else now
            b,e=entry(root,key,rr,source_limit)
            preview_now=source_limit
            preview=select_preview(rr,cut,preview_now)
            third_odds=third_place_odds(root,key,cut,preview_now)
            if b:
                x=base(b,v);q={};entry_only_third=False
                if 'E_venue' in active and 'E_venue' in verified:q['E_venue']=linear_predict(np.concatenate([x[:,:6],x[:,13:157]],axis=1),weights['E_venue'])
                # Do not make the user wait for the optional exhibition pass.
                # The independent third-place model can produce a prospective
                # entry/history-only forecast before the eight-minute point;
                # replace it with the exhibition-aware result when available.
                if 'G_independent_positions' in active and state_ready and not preview:
                    try:
                        fallback=predict_third_place(b, v, third_history, preview=None, weather=None, trifecta_odds=third_odds)
                        if fallback.get('ranked_boats'):
                            q['G_independent_positions']=fallback
                            entry_only_third=True
                    except (KeyError,TypeError,ValueError,ArithmeticError) as ex:
                        reason='entry-only third-place fallback failed: '+str(ex)
                if preview:
                    times=np.array([float(z['exhibition_time']) for z in sorted(preview['preview']['boats'],key=lambda z:int(z['boat']))])
                    raw=(times.mean()-times)/.1
                    if 'D_equipment' in active and 'D_equipment' in verified:q['D_equipment']=linear_predict(np.concatenate([x[:,:6],rel(x[:,11:13]),raw[:,None]],axis=1),weights['D_equipment'])
                    if state_ready:
                        zz=build(b,v,times,idx,today.toordinal())
                        full=predict(zz,weights,models)
                        if 'G_independent_positions' in active:
                            q['G_independent_positions']=predict_third_place(
                                b, v, third_history, preview=preview['preview'],
                                weather=None, trifecta_odds=third_odds,
                            )
                        for name in state_manifest['verified']:
                            if name in active and name in full:q[name]=full[name]
                        if needs_chain:
                            try:
                                q.update({name:value for name,value in extend_predictions(chain,full,b,v,n,times,preview['preview'],today).items() if name in active})
                            except (ValueError,KeyError,TypeError,ArithmeticError) as ex:
                                reason='downstream: '+str(ex)
                    else:reason=history_error
                else:reason='exhibition not saved'
                linked=third_linked_recovery(
                    root, key, cut, q.get('G_independent_positions', {})
                ) if isinstance(q.get('G_independent_positions'), dict) else None
                if past_backfill:
                    source_times=[datetime.fromisoformat(e['fetched_at'])]
                    if preview and preview.get('fetched_at'):
                        source_times.append(datetime.fromisoformat(preview['fetched_at']))
                    at=max(source_times)
                    if at>=cut:
                        at=cut-timedelta(microseconds=1)
                else:
                    at=datetime.now(JST)
                if (past_backfill or now<=at<cut):
                    for name,p in q.items():
                        if name in saved:continue
                        ex=preview['fetched_at'] if name!='E_venue' and preview else None
                        history_dependent=name not in ('E_venue','D_equipment')
                        incomplete=history_dependent and any(c['result_missing'] or c['entry_missing'] or c['exhibition_missing'] or c['payout_missing'] for c in coverage.values())
                        if name in ('Q','T1','T2','T3','U','V') and chain.get('course_incomplete'):incomplete=True
                        history_status='entry_only_fallback' if name=='G_independent_positions' and entry_only_third else 'coverage_limited_reference' if incomplete else 'verified_prior_day' if history_dependent else 'not_required'
                        payload=prediction_payload(name,p,linked=linked if name=='G_independent_positions' else None)
                        # The envelope owns the model name; prediction payloads
                        # may also carry a descriptive model field.
                        payload.pop('model',None)
                        row=dict(key=key,model=name,policy=POLICY,status='saved',virtual_only=True,retrospective=past_backfill,production_eligible=not past_backfill,display_enabled=True,odds_used=bool(third_odds) if name=='G_independent_positions' else False,cutoff=cut.isoformat(),calculated_at=at.isoformat(),entry_fetched_at=e['fetched_at'],exhibition_fetched_at=ex,history_through=str(today-timedelta(days=1)) if history_dependent and not incomplete else state_manifest.get('history_through') if history_dependent else None,history_status=history_status,history_coverage=coverage if history_dependent else {},source_sha=a.source_sha,**payload)
                        if entry_only_third and name=='G_independent_positions':row['forecast_mode']='entry_history_only_fallback'
                        put(dest/'predictions'/key/rev/(name+'.json'),row,immutable=True);saved[name]=row
            else:reason='entry unavailable'
        if reason=='waiting for predeadline observations' and now>=cut:
            prev=prior.get(key,{})
            if prev.get('cutoff')==cut.isoformat():
                old=prev.get('methods',{}).get('G_independent_positions',{}).get('reason')
                if old and old!='waiting for predeadline observations':reason=old
        methods={}
        for n in active:
            if n not in saved:
                methods[n]=dict(status='pending' if now<cut else 'unavailable',reason=reason)
            elif n=='G_independent_positions' and isinstance(saved[n].get('probabilities'),dict):
                methods[n]=saved[n]
            else:
                methods[n]={k:v for k,v in saved[n].items() if k!='probabilities'}
        latest.append(dict(key=key,cutoff=cut.isoformat(),methods=methods))
    put(dest/'latest.json',dict(date=str(today),policy=POLICY,virtual_only=True,history_coverage=coverage,feature_state_ready=state_ready,history_error=history_error,chain_status=chain.get('status'),course_coverage=chain.get('coverage'),races=sorted(latest,key=lambda x:(x['cutoff'],x['key']))))
    print(json.dumps(dict(date=str(today),active_models=active,feature_state_ready=state_ready,history_error=history_error,coverage=coverage,saved={n:sum(r['methods'][n]['status']=='saved' for r in latest) for n in active}),ensure_ascii=False))
    for dd in (today-timedelta(days=1),today):
        day=dest.parent/str(dd);rr=a.live/str(dd);selected={};duplicates=0;conflicts=0
        for file in sorted(day.glob('predictions/*/*/*.json')):
            p=read(file,{});raw=read(rr/'results'/f"{p.get('key')}.json",{})
            try:
                at=datetime.fromisoformat(p['calculated_at']);cut=datetime.fromisoformat(p['cutoff'])
                if not datetime.fromisoformat(p['entry_fetched_at'])<=at<cut<=datetime.fromisoformat(raw['fetched_at']):continue
                if p.get('exhibition_fetched_at') and datetime.fromisoformat(p['exhibition_fetched_at'])>at:continue
                aa=settle(p['trifecta'],raw);bb=settle_trio(p['trio'],raw)
                if aa is None or bb is None:continue
                row=dict(key=p['key'],model=p['model'],history_status=p['history_status'],trifecta=p['trifecta'],trio=p['trio'],trifecta_paid=aa[0],trio_paid=bb[0],trifecta_hit=aa[1],trio_hit=bb[1])
                identity=(p['key'],p['model'])
                old=selected.get(identity)
                if old:
                    duplicates+=1
                    if old[2]!=row:conflicts+=1
                # Prefer earliest valid frozen forecast; never count a race/model twice.
                candidate=(at,str(file),row)
                if old is None or candidate[:2]<old[:2]:selected[identity]=candidate
            except (KeyError,TypeError,ValueError):continue
        rows=[v[2] for _,v in sorted(selected.items())]
        def met(xs):
            n=len(xs);t=sum(x['trifecta_paid'] for x in xs);f=sum(x['trio_paid'] for x in xs)
            return dict(n=n,stake_each=n*100,trifecta_profit=t-n*100,trio_profit=f-n*100,trifecta_hits=sum(x['trifecta_hit'] for x in xs),trio_hits=sum(x['trio_hit'] for x in xs),trifecta_paid=t,trio_paid=f,trifecta_roi=t/n if n else None,trio_roi=f/n if n else None)
        if day.exists():put(day/'score.json',dict(date=str(dd),virtual_only=True,active_models=active,duplicate_rows_removed=duplicates,conflicting_duplicates=conflicts,models={n:met([x for x in rows if x['model']==n and x['history_status']!='coverage_limited_reference']) for n in active},coverage_limited={n:met([x for x in rows if x['model']==n and x['history_status']=='coverage_limited_reference']) for n in active},races=rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','state','linear','live','out','recovered'):p.add_argument('--'+k.replace('_','-'),dest=k,type=Path,required=True)
    for k in ('chain','context_parity','t1','vstate'):p.add_argument('--'+k.replace('_','-'),dest=k,type=Path)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--history-source-sha',default='')
    p.add_argument('--models',default='')
    p.add_argument('--backfill',action='store_true',
                    help='rebuild missing same-day forecasts from pre-cutoff snapshots')
    run(p.parse_args())


