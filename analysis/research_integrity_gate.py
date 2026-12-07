"""Research integrity gate: no model promotion, no retrospective registration."""
import json,sys,re
from pathlib import Path
from datetime import date,datetime,timedelta
from collections import Counter

def dt(s):
    a=datetime.fromisoformat(s)
    if a.tzinfo is None:raise ValueError('timezone required')
    return a

def registration_errors(reg,policy):
    errors=[]
    for k in ('model_sha','reference_sha','input_definition_sha','registration_commit'):
        if not re.fullmatch('[0-9a-f]{40,64}',str(reg.get(k,''))):errors.append('missing immutable '+k)
    try:
        start=date.fromisoformat(reg['evaluation_start']);end=date.fromisoformat(reg['evaluation_end'])
        registered=dt(reg['registration_server_time'])
        if registered.date()>=start:errors.append('registration not before evaluation date')
        if start<=date.fromisoformat(policy['historical_data_explored_through']):errors.append('already explored period')
        if (end-start).days+1<policy['evaluation']['minimum_complete_calendar_days']:errors.append('window too short')
    except (KeyError,ValueError,TypeError):errors.append('invalid registration dates')
    if reg.get('odds_features') is not False:errors.append('odds feature not excluded')
    if reg.get('selection_rule')!='all_settled_no_exclusion':errors.append('cohort not fixed')
    return errors

def audit_day(schedule,forecasts,settlements):
    day=schedule['date']
    if forecasts['date']!=day or settlements['date']!=day:raise ValueError('date mismatch')
    rr=schedule['races'];pred={};result={};duplicates=[]
    for row in forecasts['races']:
        k=row['key']
        if k in pred:duplicates.append(k)
        pred[k]=row
    for row in settlements['races']:
        k=row['key']
        if k in result:duplicates.append(k)
        result[k]=row
    if duplicates:raise ValueError('duplicate race key')
    if (set(pred)|set(result))-set(rr):raise ValueError('unexpected race key')
    counts=Counter();issues=[]
    for k,r in rr.items():
        counts['scheduled']+=1
        if r.get('result_posted') is not True:
            counts['not_result_posted']+=1
            continue
        counts['result_posted']+=1
        p=pred.get(k)
        if not p or p.get('status')!='saved':
            counts['missing_prediction']+=1
            continue
        try:
            cutoff=dt(day+'T'+r['deadline_jst']+':00+09:00')
            if dt(p['cutoff'])!=cutoff:raise ValueError('cutoff mismatch')
            if not dt(p['exhibition_fetched_at'])<=dt(p['calculated_at'])<cutoff:raise ValueError('prediction not predeadline')
            if p['history_through']>=day:raise ValueError('future/same-day history')
            if p['training_end']>=day:raise ValueError('training overlap')
            if not re.fullmatch('[0-9a-f]{40,64}',p['state_sha']):raise ValueError('state sha')
            if k not in result:raise ValueError('missing settlement')
            for name in ('trifecta','trio'):
                if p[name]!=result[k][name]:raise ValueError('prediction/settlement mismatch')
            counts['timestamp_fields_pass']+=1
        except (KeyError,TypeError,ValueError) as e:
            counts['invalid_prediction']+=1;issues.append([k,str(e)])
    # These timestamps are stored claims only. A final snapshot is not proof
    # of when the record was published; do not label this independent evidence.
    return dict(date=day,counts=dict(counts),issues=issues,complete=counts['result_posted']>0 and counts['missing_prediction']==0 and counts['invalid_prediction']==0 and counts['not_result_posted']==0,independent_publication_verified=False)

def selftest(policy):
    fake={'model_sha':'a'*40,'reference_sha':'b'*40,'input_definition_sha':'c'*40,'registration_commit':'d'*40,'registration_server_time':'2026-12-08T00:00:00+09:00','evaluation_start':'2026-12-09','evaluation_end':'2027-02-06','odds_features':False,'selection_rule':'all_settled_no_exclusion'}
    assert not registration_errors(fake,policy)
    assert registration_errors({**fake,'evaluation_start':'2026-12-07'},policy)
    assert registration_errors({**fake,'evaluation_start':'2026-12-08'},policy)
    assert registration_errors({**fake,'evaluation_end':'2026-12-10'},policy)
    assert registration_errors({**fake,'odds_features':True},policy)
    assert registration_errors({**fake,'selection_rule':'selected_venues'},policy)
    d='2026-12-07';k='01-01'
    sch={'date':d,'races':{k:{'result_posted':True,'deadline_jst':'10:00'}}}
    pred={'key':k,'status':'saved','cutoff':d+'T10:00:00+09:00','calculated_at':d+'T09:50:00+09:00','exhibition_fetched_at':d+'T09:49:00+09:00','history_through':'2026-12-06','training_end':'2026-06-30','state_sha':'a'*40,'trifecta':'1-2-3','trio':'1-2-3'}
    result={'date':d,'races':[{'key':k,'trifecta':'1-2-3','trio':'1-2-3'}]}
    def audit(rows):return audit_day(sch,{'date':d,'races':rows},result)
    assert audit([pred])['complete']
    assert not audit([])['complete']
    assert not audit([{**pred,'calculated_at':pred['cutoff']}])['complete']
    assert not audit([{**pred,'history_through':d}])['complete']
    assert not audit([{**pred,'trifecta':'2-1-3'}])['complete']
    assert not audit([pred])['independent_publication_verified']
    return 12

def main():
    policy=json.loads(Path('analysis/research_validation_policy.json').read_text())
    tests=selftest(policy)
    registry=json.loads(Path('analysis/prospective_research_registry.json').read_text())
    # Fail closed: until an independently authenticated registration and
    # predeadline publication evidence exist, never declare a prospective pass.
    registrations=[{'id':r.get('id'),'errors':registration_errors(r,policy),'independently_authenticated':False} for r in registry['candidates']]
    root=Path(sys.argv[1]);load=lambda x:json.loads((root/x).read_text())
    pilot=audit_day(load('schedule.json'),load('exhibition14_dual_latest.json'),load('exhibition14_dual_backtest_day.json'))
    out={'selftests_passed':tests,'registry_candidates':len(registrations),'registrations':registrations,'historical_pilot':pilot,'prospective_status':'BLOCKED_NO_AUTHENTICATED_REGISTRATION_AND_PUBLICATION_EVIDENCE','eligible_prospective_races':0,'production_changed':False,'limitations':['pilot is an already explored day, not independent evaluation','timestamp fields alone do not establish publication time','no live candidate execution or external collection performed']}
    Path('research-integrity-gate.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
