"""First successful odds capture and hourly retry policy, independent of model."""
from datetime import datetime,timedelta

def reference_due(previous,now):
    if previous.get('status')=='saved':
        return False
    for field in ('finished_at','fetched_at','requested_at'):
        if not previous.get(field):
            continue
        try:
            at=datetime.fromisoformat(previous[field])
            if at.tzinfo is None:continue
            return now-at>=timedelta(hours=1)
        except (ValueError,TypeError):
            continue
    return True

def reference_class(row):
    """Legacy missing records with verified quotes can be useful partial observations."""
    from itertools import combinations,permutations
    from math import isfinite
    page=row.get('page')
    if page not in ('odds3f','odds3t'):return 'failed',0
    expected={'-'.join(map(str,k)) for k in (combinations(range(1,7),3) if page=='odds3f' else permutations(range(1,7),3))}
    odds=row.get('odds')
    if not isinstance(odds,dict) or set(odds)!=expected:return 'failed',0
    try:
        received,published,deadline=(datetime.fromisoformat(row[k]) for k in ('fetched_at','publisher_at','deadline'))
        if not all(t.tzinfo for t in (received,published,deadline)) or not published<=received<deadline:return 'failed',0
    except (KeyError,ValueError,TypeError):return 'failed',0
    if row.get('status') not in ('saved','partial','unavailable') and row.get('reason')!='odds incomplete; retry within observation window':return 'failed',0
    n=sum(type(v) in (int,float) and isfinite(v) and v>0 for v in odds.values())
    return ('saved' if n==len(expected) else 'partial' if n else 'unavailable'),n

def choose_reference(previous,new):
    """Keep first complete capture; otherwise keep the most complete real snapshot."""
    if previous.get('status')=='saved':return previous
    a,an=reference_class(previous)
    b,bn=reference_class(new)
    if b=='saved':return dict(new,status='saved',valid_quotes=bn)
    if a=='saved':return dict(previous,status='saved',valid_quotes=an)
    if an>bn or (an==bn and an>0):return dict(previous,status=a,valid_quotes=an)
    if b in ('partial','unavailable'):return dict(new,status=b,valid_quotes=bn)
    if a in ('partial','unavailable'):return dict(previous,status=a,valid_quotes=an)
    return new
