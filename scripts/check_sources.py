"""Read-only smoke test using the normal collector's official requests."""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from collect_live import request, race_index, result
from race_pages import parse_odds, parse_preview
from scheduled_live import fetch_page

day=date(2026,12,2)
for p, parser in [('odds3f',lambda doc:parse_odds(doc,'odds3f')),
                  ('odds3t',lambda doc:parse_odds(doc,'odds3t')),
                  ('beforeinfo',parse_preview)]:
    page, _, _=request(p,day,20,4)
    decoded=parser(page)
    print(p,'decoded',len(decoded.get('boats',decoded)))
page, _, _=request('pay',day)
print('index races',len(race_index(page,day)))
print('race result',result(day,20,4)['status'])
