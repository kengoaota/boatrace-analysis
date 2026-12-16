"""Strictly separate delayed actual observations from formal timed slots."""
from datetime import datetime,timedelta
from early_odds_policy import quote_coverage

def delayed_quality(value, planned, deadline, window):
    """Return observed quote count; -1 for ineligible or post-cutoff capture."""
    try:
        at,pub,cut=(datetime.fromisoformat(value[k]) for k in ('fetched_at','publisher_at','deadline'))
        if cut!=deadline or not planned+window<at<deadline or not pub<=at:
            return -1
        if value.get('status') not in ('saved','partial','unavailable'):return -1
        coverage=quote_coverage(value['page'],value.get('odds'))
        if not coverage['matrix_complete']:return -1
        count=coverage['valid_quotes']
        if value['page']=='odds2tf':
            from itertools import permutations
            from math import isfinite
            q=value.get('exacta',{})
            if (q.get('fetched_at'),q.get('publisher_at'),q.get('deadline'))==(value['fetched_at'],value['publisher_at'],value['deadline']) and q.get('closing') is False:
                odds=q.get('odds',{})
                expected={'-'.join(x) for x in permutations('123456',2)}
                if isinstance(odds,dict) and set(odds)==expected:
                    count+=sum(type(v) in (float,int) and isfinite(v) and v>0 for v in odds.values())
        return count
    except (KeyError,ValueError,TypeError):return -1

def delayed_record(value, planned, deadline, window, slot):
    quality=delayed_quality(value,planned,deadline,window)
    if quality<0:return None
    status=value['status'] if value['page']!='odds2tf' else ('saved' if quality==45 else 'partial' if quality else 'unavailable')
    return dict(value,status=status,source_status=value['status'],quality='delayed_reference_only',purpose='missed_timed_slot_not_a_formal_capture',
                missed_slot=slot,original_planned_at=planned.isoformat(),
                delay_seconds=(datetime.fromisoformat(value['fetched_at'])-planned).total_seconds(),
                valid_quotes=quality)

def recovery_due(previous,attempt,now,deadline):
    # Even after reconnect, do not hammer the source or fetch after cutoff.
    if now>=deadline-timedelta(seconds=25) or previous.get('status')=='saved':return False
    if int(attempt.get('attempts',0))>=2:return False
    try:return now-datetime.fromisoformat(attempt['attempted_at'])>=timedelta(seconds=30)
    except (KeyError,ValueError,TypeError):return True
