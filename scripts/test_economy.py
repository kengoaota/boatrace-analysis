"""Deterministic smoke tests for early exit without calling official sites."""
import sys
from pathlib import Path
from datetime import date, datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scheduled_live import has_window_work, JST, SLOTS

day = date(2026, 12, 2)
now = datetime(2026, 12, 2, 10, 0, tzinfo=JST)
end = now + timedelta(minutes=30)
def rows(cutoff, status='scheduled', venue=19):
    return {'19-01': {'deadline_jst': cutoff, 'status': status, 'venue': venue}}

cases = [
    ('empty day', {}, None, False),
    ('completed', rows('09:00', 'result_posted'), None, False),
    ('active slot 20', rows('10:20'), None, True),
    ('active slot 8', rows('10:08'), None, True),
    ('at window end', rows('10:50'), None, True),
    ('five minute margin', rows('10:55'), None, True),
    ('far future', rows('10:56'), None, False),
    ('unknown cutoff', rows(None), None, True),
    ('recent unresolved', rows('09:50'), None, True),
    ('stale unresolved', rows('09:44'), None, False),
    ('different venue', rows('10:20'), 20, False),
    ('matching venue', rows('10:20'), 19, True),
]
assert tuple(SLOTS) == (20, 15, 10, 8)
assert 'odds2tf' in SLOTS[10]
for name, active, venue, expected in cases:
    actual = has_window_work(active, day, now, end, venue)
    assert actual == expected, (name, actual, expected)
    print(name, 'PASS')
print(f'{len(cases)} economy cases passed; 10-minute two-boat observation enabled')
