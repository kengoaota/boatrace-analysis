"""Exhibition is an event observation, not a time-varying odds quote."""
from datetime import datetime
from math import isfinite

def select_preview(records, cutoff, now):
    """Latest valid saved exhibition available before prediction and race cutoff."""
    candidates=[]
    if now.tzinfo is None or cutoff.tzinfo is None or now>=cutoff:
        return None
    for record in records:
        try:
            if record.get('deadline') and datetime.fromisoformat(record['deadline'])!=cutoff:
                continue
            page=record.get('pages',{}).get('beforeinfo',{})
            if page.get('status')!='saved':continue
            at=datetime.fromisoformat(page['fetched_at'])
            if at.tzinfo is None or not at<=now or not at<cutoff:continue
            if at.astimezone(cutoff.tzinfo).date()!=cutoff.date():continue
            preview=page['preview'];boats=preview['boats']
            if sorted(int(b['boat']) for b in boats)!=list(range(1,7)):continue
            if not all(isfinite(float(b['exhibition_time'])) and 5<float(b['exhibition_time'])<9 for b in boats):continue
            candidates.append((at,page))
        except (KeyError,ValueError,TypeError,AttributeError):continue
    return max(candidates,key=lambda p:p[0])[1] if candidates else None
