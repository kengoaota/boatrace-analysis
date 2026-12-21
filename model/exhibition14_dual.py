"""Primary exhibition14 prediction; immutable pre-cutoff records, virtual dual-market scoring."""
import json,re,subprocess,time,unicodedata
from datetime import datetime,timedelta
import numpy as np
from .runtime import JST,read,write_json,boat_data
from .preview_policy import select_preview
from .exhibition14_features import VERSION,ORD,base_features,shape_and_raw,past_row,extra,probabilities
from .trifecta import settle as settle_trifecta
REF='refs/remotes/origin/exhibition14-state'
class StateRef:
    def __init__(self):self.proc=None;self.next_at=0;self.sha=None;self.state=None
    def get(self,day):
        if time.monotonic()>=self.next_at and (self.proc is None or self.proc.poll() is not None):
            self.next_at=time.monotonic()+60
            try:self.proc=subprocess.Popen(['timeout','12s','git','fetch','--quiet','--depth=1','--no-write-fetch-head','origin',f'+refs/heads/exhibition14-state:{REF}'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            except OSError:pass
        try:
            sha=subprocess.check_output(['git','rev-parse',REF],text=True,stderr=subprocess.DEVNULL,timeout=1).strip()
            if sha!=self.sha:
                w=json.loads(subprocess.check_output(['git','show',sha+':weights.json'],text=True,timeout=2))
                h=json.loads(subprocess.check_output(['git','show',sha+':history.json'],text=True,timeout=2))
                if w.get('version')!=VERSION or h.get('version')!=VERSION or w.get('training_n')!=27459 or np.asarray(w['weights']).shape!=(3,173) or not np.isfinite(w['weights']).all():raise ValueError('invalid model state')
                self.state=(w,h,sha);self.sha=sha
            if self.state and self.state[1].get('as_of_day')==day and self.state[1].get('history_through')==(datetime.fromisoformat(day)-timedelta(days=1)).date().isoformat():return self.state
        except (OSError,subprocess.SubprocessError,ValueError,KeyError,TypeError):pass
        return None
def predict(boats,venue,preview,state):
    w,h,sha=state
    times=np.array([[float(b['exhibition_time']) for b in sorted(preview['boats'],key=lambda b:int(b['boat']))]])
    _,raw=shape_and_raw(times);past=np.zeros((1,6,5))
    for l in range(1,7):
        reg=boats[l][0];a,n=h['rider'].get(str(reg),[0,0]);b,m=h['local'].get(f'{reg}:{venue}',[0,0])
        past[0,l-1]=past_row(raw[0,l-1],a,n,b,m)
    x=np.concatenate([base_features(boats,venue)[None,:,:],extra(times,past)],axis=2)
    q=probabilities(x,np.asarray(w['weights']))[0];j=int(q.argmax());order=ORD[j]
    trio=tuple(sorted(order));mask=np.array([tuple(sorted(a))==trio for a in ORD])
    return {'trifecta':'-'.join(str(a+1) for a in order),'trio':'-'.join(str(a+1) for a in trio),
        'trifecta_probability':float(q[j]),'trio_probability':float(q[mask].sum()),'state_sha':sha,
        'training_end':w['training_end'],'history_through':h['history_through']}
def tick(root,ref,clock=lambda:datetime.now(JST)):
    schedule=read(root/'schedule.json',{}).get('races',{});rows=[];state=ref.get(root.name)
    for key,r in schedule.items():
        try:cut=datetime.fromisoformat(f"{root.name}T{r['deadline_jst']}:00+09:00");v,n=map(int,key.split('-'))
        except (ValueError,KeyError,TypeError):continue
        now=clock();rev=cut.strftime('%H%M');path=root/'exhibition14_dual'/key/f'{rev}.json';p=read(path,{})
        reason=None
        diagnostic=root/'exhibition14_diagnostics'/key/f'{rev}.json'
        if not p and r.get('status')=='scheduled' and cut-timedelta(minutes=20)<=now<cut:
            if not state:reason='same-day verified model/history state unavailable'
            else:
                records=[read(root/'timed'/key/f'{rev}-{s:02}.json',{}) for s in (20,15,10,9,8)]+[read(root/'exhibition_live'/key/f'{rev}.json',{})]
                preview=select_preview(records,cut,now)
                choices=[read(root/f/f'{key}.json',{}) for f in ('morning_entries','recovery_entries')]+[a.get('pages',{}).get('racelist',{}) for a in records]
                boats={}
                for a in choices:
                    if a.get('status')!='saved':continue
                    try:
                        if a.get('source_kind')!='official_B_program' and not datetime.fromisoformat(a['fetched_at'])<=now:continue
                    except (ValueError,KeyError,TypeError):continue
                    b=boat_data(a)
                    if set(b)==set(range(1,7)) and len({x[0] for x in b.values()})==6:boats=b;break
                if not preview and not boats:reason='predeadline exhibition and entry unavailable'
                elif not preview:reason='predeadline exhibition unavailable'
                elif not boats:reason='predeadline entry unavailable'
                else:
                    p=predict(boats,v,preview['preview'],state)
                    at=clock()
                    if at<cut:
                        p.update(key=key,policy=VERSION,cutoff=cut.isoformat(),calculated_at=at.isoformat(),exhibition_fetched_at=preview['fetched_at'],
                            seconds_to_deadline=(cut-at).total_seconds(),virtual_stake_trifecta=100,virtual_stake_trio=100,virtual_stake=200,
                            status='saved',decision='virtual_only')
                        write_json(path,p)
                    else:p={};reason='cutoff passed'
        if not p and reason and now<cut:
            old=read(diagnostic,{})
            if old.get('reason')!=reason:
                write_json(diagnostic,dict(key=key,cutoff=cut.isoformat(),reason=reason,
                    observed_at=clock().isoformat()))
        if not p and now>=cut:
            prior=read(diagnostic,{})
            reason=prior.get('reason') or 'no recorded observation in prediction window'
        rows.append(p or dict(key=key,cutoff=cut.isoformat(),status='unavailable' if now>=cut else 'pending',reason=reason or 'waiting for exhibition window'))
    payload=dict(date=root.name,policy=VERSION,primary_prediction_method='rider_14d',virtual_only=True,races=sorted(rows,key=lambda p:(p['cutoff'],p['key'])))
    target=root/'exhibition14_dual_latest.json'
    if read(target)!=payload:write_json(target,payload)
def settle_trio(combo,raw):
    if raw.get('status')=='cancelled':return 100,0,1
    if raw.get('status')!='confirmed':return None
    winners={};refund=set()
    for table in raw.get('tables',[]):
        if not table:continue
        if [unicodedata.normalize('NFKC',str(x)).strip() for x in table[0]]==['返還']:
            refund.update(re.findall('[1-6]',' '.join(str(c) for row in table[1:] for c in row)));continue
        market=''
        for row in table:
            c=[unicodedata.normalize('NFKC',str(x)).strip() for x in row]
            if not c:continue
            if re.fullmatch(r'[2-3]連[単複]|拡連複|単勝|複勝',c[0]):market=c[0];c=c[1:]
            elif not c[0]:c=c[1:]
            if market!='3連複' or len(c)<2:continue
            n=re.findall('[1-6]',c[0]);a=re.sub('[^0-9]','',c[1])
            if len(n)==len(set(n))==3 and a and int(a)>0:winners['-'.join(sorted(n))]=int(a)
    if set(combo.split('-'))&refund:return 100,0,1
    return (winners.get(combo,0),int(combo in winners),0) if winners else None
def score(root):
    rows=[];schedule=read(root/'schedule.json',{}).get('races',{})
    for key,r in schedule.items():
        rev=(r.get('deadline_jst') or '').replace(':','')
        if not rev:continue
        p=read(root/'exhibition14_dual'/key/f'{rev}.json',{});raw=read(root/'results'/f'{key}.json',{})
        if p.get('policy')!=VERSION or not raw:continue
        try:
            cut=datetime.fromisoformat(p['cutoff'])
            if not datetime.fromisoformat(p['exhibition_fetched_at'])<=datetime.fromisoformat(p['calculated_at'])<cut<=datetime.fromisoformat(raw['fetched_at']):continue
            if cut.isoformat()!=datetime.fromisoformat(f"{root.name}T{r['deadline_jst']}:00+09:00").isoformat():continue
            a=settle_trifecta(p['trifecta'],raw);b=settle_trio(p['trio'],raw)
            if a is None or b is None:continue
        except (ValueError,KeyError,TypeError):continue
        rows.append(dict(key=key,trifecta=p['trifecta'],trio=p['trio'],stake=200,trifecta_paid=a[0],trio_paid=b[0],trifecta_hit=a[1],trio_hit=b[1],refunds=a[2]+b[2],paid=a[0]+b[0],profit=a[0]+b[0]-200))
    def metrics(a):
        n=len(a);t=sum(x['trifecta_paid'] for x in a);f=sum(x['trio_paid'] for x in a)
        return dict(n=n,stake=200*n,trifecta_paid=t,trio_paid=f,paid=t+f,profit=t+f-200*n,trifecta_hits=sum(x['trifecta_hit'] for x in a),trio_hits=sum(x['trio_hit'] for x in a),roi=100*(t+f)/(200*n) if n else None,trifecta_roi=t/n if n else None,trio_roi=f/n if n else None)
    data=dict(date=root.name,policy=VERSION,virtual_only=True,metrics=metrics(rows),venue={v:metrics([x for x in rows if x['key'][:2]==v]) for v in sorted({x['key'][:2] for x in rows})},races=rows)
    target=root/'exhibition14_dual_backtest_day.json'
    if read(target)!=data:write_json(target,data)
