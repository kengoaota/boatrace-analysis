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
