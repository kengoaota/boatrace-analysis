"""Retrospective research replay. Never writes to live prediction branches."""
import argparse,datetime,gzip,hashlib,json,sys,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.research_shadow import records,entry,read
from scripts.x20_research_bridge import extend,st
from scripts.x20_settlement import payout,exclusion24,exclusion_metrics
from model.preview_policy import select_preview
from model.runtime import JST
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def main(a):
    sys.path.insert(0,str(a.adapter.resolve()/'analysis'))
    from x_frozen_feature_adapter import index_history,build,predict,ORDER
    state=read(a.state/'x-frozen-research-state.json',{})
    parity=read(a.history/'x-adapter-parity-report.json',{})
    hp=a.history/'x-history-180d.json.gz'
    assert parity['history_sha256']==digest(hp) and parity['state_sha256']==digest(a.state/'x-frozen-research-state.json')
    assert parity['history_through']==state['history_through']
    day=datetime.date.fromisoformat(a.day);base=datetime.date.fromisoformat(state['history_through']);assert base<day
    history=json.loads(gzip.decompress(hp.read_bytes()));cov=extend(history,base,day,a.live);idx=index_history(history)
    root=a.live/a.day;dest=a.forecasts/a.day
    schedule=read(root/'schedule.json',{})['races']
    latest={r['key']:r for r in read(dest/'x20_latest.json',{})['races']}
    rows=[]
    for key,r in sorted(schedule.items()):
        row={'key':key,'status':'unavailable','retrospective':True}
        try:
            v,n=map(int,key.split('-'));cut=datetime.datetime.fromisoformat(f"{day}T{r['deadline_jst']}:00+09:00");rev=cut.strftime('%H%M')
            gpath=dest/'predictions'/key/rev/'G_independent_positions.json';g=read(gpath,{})
            xpath=dest/'x20_predictions'/key/rev/'X20_60d_venue_frozen.json';saved=read(xpath,{})
            raw=read(root/'results'/f'{key}.json',{})
            if raw.get('status')=='cancelled':row.update(status='cancelled');rows.append(row);continue
            if raw.get('status')!='confirmed':raise ValueError('official result unavailable')
            actual,y,z=payout(raw)
            if not g:
                if saved:
                    row.update(status='saved_only',exclusion24=exclusion24(saved,raw,actual,y,z))
                else:raise ValueError('G predeadline forecast missing; no same-model reproduction')
                rows.append(row);continue
            gt,et,xt=map(datetime.datetime.fromisoformat,[g['calculated_at'],g['entry_fetched_at'],g['exhibition_fetched_at']])
            assert g['status']=='saved' and g['model']=='G_independent_positions' and g['key']==key and g['odds_used'] is False
            assert max(et,xt)<=gt<cut and datetime.datetime.fromisoformat(g['cutoff'])==cut
            rec=records(root,key,rev);b,e=entry(root,key,rec,et);ex=select_preview(rec,cut,xt)
            if not b or datetime.datetime.fromisoformat(e['fetched_at'])!=et or not ex or datetime.datetime.fromisoformat(ex['fetched_at'])!=xt:raise ValueError('exact frozen G observations unavailable')
            boats=sorted(ex['preview']['boats'],key=lambda x:int(x['boat']))
            features=build([b[l][0] for l in range(1,7)],[(float(x['exhibition_time']),st(x.get('exhibition_st_raw'))) for x in boats],idx,day.toordinal())
            _,out=predict(np.asarray(g['probabilities']),features,v,state);q=out['order_60d_venue']
            assert np.isclose(q.sum(),1) and np.isfinite(q).all()
            absent=q@(~(ORDER[:,:,None]==np.arange(6)).any(1)).astype(float)
            pick=int(q.argmax());p={'probabilities':q.tolist(),'trifecta':'-'.join(str(x+1) for x in ORDER[pick]),'exclusion':{'outside_top3':{'lane':int(absent.argmax()+1)}}}
            row.update(status='reproduced',cutoff=cut.isoformat(),g_calculated_at=g['calculated_at'],g_sha256=digest(gpath),actual=''.join(map(str,actual)),exclusion24=exclusion24(p,raw,actual,y,z))
            if saved:
                err=float(np.max(np.abs(q-np.asarray(saved['probabilities']))))
                row.update(status='saved_comparison',saved_sha256=digest(xpath),max_abs_probability_difference=err,saved_exclusion24=exclusion24(saved,raw,actual,y,z))
        except (KeyError,ValueError,TypeError,AssertionError,OSError) as exc:row['reason']=f'{type(exc).__name__}: {exc}'
        rows.append(row)
    saved_rows=[dict(key=r['key'],exclusion24=r.get('saved_exclusion24',r.get('exclusion24'))) for r in rows if r['status'] in ('saved_comparison','saved_only')]
    new=[r for r in rows if r['status']=='reproduced']
    comp=[r for r in rows if r['status']=='saved_comparison']
    report={'date':a.day,'research_only':True,'retrospective':True,'scheduled':len(schedule),'state_sha256':parity['state_sha256'],'prior_day_coverage':cov,'saved_metrics':exclusion_metrics(saved_rows),'reconstructed_only_metrics':exclusion_metrics(new),'comparison_n':len(comp),'comparison_max_abs':max((r['max_abs_probability_difference'] for r in comp),default=None),'unresolved':[r for r in rows if r['status']=='unavailable'],'rows':rows,'limitations':['Reconstruction is not a predeadline forecast. Prior-day history may have been repaired since original prediction. No G snapshot means no same-model reconstruction.']}
    a.out.mkdir(parents=True,exist_ok=True);dump(a.out/'x20-replay.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','prior_day_coverage')},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('adapter','state','history','live','forecasts','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--day',default='2026-12-09');main(p.parse_args())
