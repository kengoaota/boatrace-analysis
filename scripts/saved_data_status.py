"""Read-only outage fallback: report saved coverage and settled historical metrics.
No requests to race data sources, no wagers, no prediction synthesis or changes.
"""
import collections,datetime,json,os,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo
JST=ZoneInfo('Asia/Tokyo')
def request(endpoint):
    p=subprocess.run(['gh','api',endpoint],capture_output=True,text=True,timeout=20)
    if p.returncode:
        if 'HTTP 404' in p.stderr:return None
        raise RuntimeError('GitHub saved-data read failed: '+p.stderr[:200])
    return json.loads(p.stdout)
def snapshot(branch):
    return request('repos/'+os.environ['GH_REPO']+'/branches/'+branch)['commit']['sha']
def get(path,ref):
    # Raw media supports files over the Contents API base64 size threshold.
    # Keep the immutable commit ref so all coverage comes from one snapshot.
    endpoint='repos/'+os.environ['GH_REPO']+'/contents/'+path+'?ref='+ref
    p=subprocess.run(['gh','api','-H','Accept: application/vnd.github.raw+json',endpoint],
                     capture_output=True,text=True,timeout=45)
    if p.returncode:
        if 'HTTP 404' in p.stderr:return None
        raise RuntimeError('GitHub raw saved-data read failed: '+p.stderr[:200])
    a=json.loads(p.stdout)
    if not isinstance(a,dict):raise ValueError('unexpected saved data structure')
    return a
def summarize(day,schedule,status,latest,score,predictions=None):
    races=(schedule or {}).get('races',{})
    # Only date-matching records may be counted. Missing remains unknown.
    if (schedule or {}).get('date')!=day:races={}
    pred=(latest or {}).get('races',[]) if (latest or {}).get('date')==day else []
    counts=dict(collections.Counter(r.get('status','unknown') for r in races.values()))
    diagnostics=dict(collections.Counter(r.get('status','unknown') for r in pred))
    transport=(status or {}).get('transport',{})
    metrics=score.get('metrics') if score and score.get('date')==day else None
    cov=(predictions or {}).get('entry_only_coverage',{}) if (predictions or {}).get('date')==day else {}
    morning=cov.get('morning_observed')
    planned=len(races) if races else None
    morning_state=('UNKNOWN' if morning is None or planned is None else
                   'COMPLETE' if morning==planned else 'INCOMPLETE')
    return dict(morning_coverage={'observed':morning,'planned':planned,'legacy_morning':cov.get('legacy_morning'),
      'intraday_reference':cov.get('intraday_reference'),'status':morning_state},day=day,saved_schedule_n=len(races) if races else None,schedule_updated_at=(schedule or {}).get('updated_at') if races else None,
      race_status=counts,recorder_status=diagnostics,collector_at=(status or {}).get('at'),
      paused=transport.get('paused'),pause_reason=transport.get('reason'),pause_until_epoch=transport.get('pause_until_epoch'),
      saved_settlement_metrics=metrics,
      status='SAVED_DATA_AVAILABLE' if races else 'NO_DATE_MATCHING_SAVED_SCHEDULE')
def selftest():
    d='2026-12-08';a=summarize(d,{'date':d,'races':{'a':{'status':'scheduled'}}},{},{'date':d,'races':[{'status':'pending'}]},None)
    assert a['saved_schedule_n']==1 and a['recorder_status']=={'pending':1}
    a=summarize(d,{'date':'2026-12-07','races':{'a':{}}},None,None,{'date':'2026-12-07','metrics':{'n':9}})
    assert a['saved_schedule_n'] is None and a['saved_settlement_metrics'] is None
    a=summarize(d,{'date':d,'races':{'a':{'status':'scheduled'}}},{},None,None,{'date':d,'entry_only_coverage':{'morning_observed':0,'intraday_reference':1}})
    assert a['morning_coverage']['status']=='INCOMPLETE' and a['morning_coverage']['observed']==0
    a=summarize(d,{'date':d,'races':{'a':{'status':'scheduled'}}},{},None,None,{'date':d,'entry_only_coverage':{'morning_observed':1}})
    assert a['morning_coverage']['status']=='COMPLETE'
    print('saved-data status tests passed')
def main():
    if '--self-test' in sys.argv:selftest();return
    now=datetime.datetime.now(JST);day=now.date().isoformat()
    prev=(now.date()-datetime.timedelta(days=1)).isoformat()
    live=snapshot('boatrace-live')
    out=[]
    for d in (day,prev):
        root='live/'+d+'/'
        out.append(summarize(d,*[get(root+p,live) for p in ('schedule.json','collector_status.json','exhibition14_dual_latest.json','exhibition14_dual_backtest_day.json','predictions_latest.json')]))
    result=dict(checked_at=now.isoformat(),live_sha=live,days=out,
      mode='saved_data_only',limitations=['no official-site access','no data reconstruction or replacement','no missing-data assumption','saved settlement metrics only'])
    Path('saved-data-status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
