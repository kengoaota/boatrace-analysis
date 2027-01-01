"""Prioritize already posted results without taking a live odds or exhibition slot."""
from datetime import timedelta

def is_posted(row):
    return row.get('status')=='result_posted' or row.get('result_posted') is True

def priority(item,now,day,clock_at):
    key,row=item
    deadline=row.get('deadline_jst')
    stale=bool(deadline and now>=clock_at(day,deadline)+timedelta(minutes=20))
    return (not (is_posted(row) or stale),deadline or '99:99',key)

def result_delay(row,error):
    # Only a posted race with a still-propagating detail qualifies for a faster recheck.
    if is_posted(row) and error=='ValueError: official detail does not yet show a confirmed result':
        return 30
    return 60

def unresolved(errors,missing):
    pending={str(('result',k)) for k,_ in missing}
    return {k:v for k,v in errors.items() if not k.startswith("('result',") or k in pending}
