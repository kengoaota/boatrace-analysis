"""No network: validate one-digit morning times, actual timestamp and strict cutoff."""
import sys
from pathlib import Path
from datetime import date,datetime,timedelta
from unittest.mock import patch
from bs4 import BeautifulSoup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from odds_metadata import odds_metadata
from scheduled_live import fetch_page,JST

def html(s):
    return BeautifulSoup('<div class="contentsFrame1">'+s+'</div>','html.parser')

assert odds_metadata(html('<span>オッズ更新時間</span><b>8:56</b>'))==(False,'08:56')
assert odds_metadata(html('<div class="tab4_refreshText">９：０５</div>'))==(False,'09:05')
assert odds_metadata(html('<div class="tab4_refreshText">18:59</div>'))==(False,'18:59')
assert odds_metadata(html('<div>締切予定時刻 10:45</div>'))==(False,None)
assert odds_metadata(html('<div>オッズ更新時間 8:56</div><div>オッズ更新時間 8:57</div>'))==(False,None)
assert odds_metadata(html('<div>オッズ更新時間 24:01</div>'))==(False,None)
assert odds_metadata(html('<div class="tab4_time">締切時オッズ</div>'))==(True,None)
day=date(2026,12,4)
received=datetime(2026,12,4,8,57,12,tzinfo=JST)
deadline=datetime(2026,12,4,10,45,tzinfo=JST)
from itertools import combinations
odds={'-'.join(map(str,c)):5.0 for c in combinations(range(1,7),3)}
def check(text,received=received):
    with patch('scheduled_live.request',return_value=(html(text),received,'official')),patch('scheduled_live.parse_odds',return_value=odds):
        return fetch_page(day,2,1,'odds3f',deadline)
q=check('<span>オッズ更新時間</span><span>8:56</span>')
assert q['status']=='saved' and q['publisher_at'].endswith('08:56:00+09:00') and len(q['odds'])==20
assert check('締切予定時刻 10:45')['status']=='missing'
assert check('オッズ更新時間 9:00')['status']=='missing'
assert check('オッズ更新時間 8:56',deadline)['status']=='missing'
assert check('締切時オッズ')['status']=='missing'
print('PASS: one-digit and labeled odds publication time, conflicting/missing/future/closing safeguards')
