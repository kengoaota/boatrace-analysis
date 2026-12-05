"""No network; verify real Edo 5R observation and strict quote classification."""
import sys
from pathlib import Path
from datetime import datetime,date,timedelta
from itertools import combinations
from unittest.mock import patch
from bs4 import BeautifulSoup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scheduled_live import fetch_page,JST,WINDOW
from fast_live import eligible
from early_odds_policy import quote_coverage,choose_timed_quote,reference_class
D=date(2026,12,5)
deadline=datetime(2026,12,5,12,43,tzinfo=JST)
planned=deadline-timedelta(minutes=10)
t=planned+timedelta(seconds=42)
# All 20 keys present, actual one null. Not evidence that every quote exists.
odds=dict(zip(('-'.join(map(str,c)) for c in combinations(range(1,7),3)),[2.3,10,13.3,25,13.3,11.4,23.5,44.5,None,57.2,8.7,8.9,20,50,26.7,40,28.6,66.7,200.2,40]))
def capture(o,at=t):
    with patch('scheduled_live.request',return_value=(BeautifulSoup('<span>オッズ更新時間</span><b>12:33</b>','html.parser'),at,'official')),patch('scheduled_live.parse_odds',return_value=o):
        return fetch_page(D,3,5,'odds3f',deadline,planned)
p=capture(odds)
assert p['status']=='partial' and p['valid_quotes']==19 and p['expected_quotes']==20
assert p['missing_combinations']==['1-4-6'] and p['odds']['1-4-6'] is None
assert not eligible(p,planned,deadline)
assert reference_class(p)==('partial',19)
f=dict(odds);f['1-4-6']=100
q=capture(f,t+timedelta(seconds=1))
assert q['status']=='saved' and eligible(q,planned,deadline)
bad=capture({k:None for k in odds},t+timedelta(seconds=1))
assert bad['status']=='unavailable' and not eligible(bad,planned,deadline)
assert choose_timed_quote(p,bad,planned,deadline,WINDOW)==p
assert choose_timed_quote(p,q,planned,deadline,WINDOW)==q
late=capture(f,planned+timedelta(seconds=56))
assert choose_timed_quote(p,late,planned,deadline,WINDOW)==p
wrong=dict(odds);del wrong['1-4-6'];wrong['7-8-9']=5
assert capture(wrong)['status']=='missing'
assert quote_coverage('odds3f',dict(odds,**{'1-4-6':float('inf')}))['valid_quotes']==19
assert capture(f,deadline)['status']=='missing'
print('PASS: Edo 5R 19/20 valid, partial/unavailable, complete recovery, late/invalid rejection, immutable single observation')
