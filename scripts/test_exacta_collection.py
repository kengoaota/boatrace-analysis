import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datetime import datetime,timedelta,date
from unittest.mock import patch
from tempfile import TemporaryDirectory
from bs4 import BeautifulSoup
import scheduled_live as s
import fast_live as f
from exacta_odds import exacta_observation

def html(bad=False):
    body='<div class="contentsFrame1">'
    for ordered,label in [(True,'2連単オッズ'),(False,'2連複オッズ')]:
        body+=f'<span class="title7_mainLabel">{label}</span><table><tbody>'
        for r in range(5):
            body+='<tr>'
            for a in range(1,7):
                others=[b for b in range(1,7) if b!=a]
                b=others[r]
                value='-' if bad and ordered and (a,b)==(1,2) else f'{a*10+b}.1'
                body+=f'<td>{b}</td><td>{value}</td>'
            body+='</tr>'
        body+='</tbody></table>'
    return BeautifulSoup(body+'</div>','html.parser')

day=date(2026,12,14)
deadline=datetime(2026,12,14,12,0,tzinfo=s.JST)
received=deadline-timedelta(minutes=10)
assert exacta_observation(html())['valid_quotes']==30
assert exacta_observation(html(True))['status']=='partial'
# The production fast collector owns the mandatory nine-minute exacta
# observation; the separate legacy scheduler owns preview/entry in full mode.
assert 'odds2tf' in f.slot_pages(9) and not f.optional_page(9,'odds2tf')
assert set(f.SLOTS)=={8,9,15} and 'odds2tf' in f.slot_pages(15) and 'odds2tf' in f.slot_pages(9)
assert s.SLOTS[8]==('beforeinfo',)
assert f.group('odds2tf')=='two_boat' and f.LIMITS['two_boat']==4
for slot in (9,15):
    assert f.exacta_retry_needed(slot,'odds2tf',{'exacta':{'status':'partial'}})
    assert not f.exacta_retry_needed(slot,'odds2tf',{'exacta':{'status':'saved'}})
assert f.exacta_retry_needed(9,'odds2tf',{})
def due(slot,page):
    return (slot!=8,deadline-timedelta(minutes=slot),f.optional_page(slot,page),
            ('slot','01-01',deadline,slot,page),{},page,deadline)
# Distinct minutes keep chronological order. A real collision uses the same
# planned time with different races and different cutoffs.
assert f.timed_priority(due(15,'odds2tf')) < f.timed_priority(due(8,'odds3t'))
other_cutoff = deadline + timedelta(minutes=7)
other = (True,deadline-timedelta(minutes=8),True,('slot','02-01',other_cutoff,15,'odds2tf'),{},'odds2tf',other_cutoff)
assert f.timed_priority(due(8,'odds3t')) < f.timed_priority(other)
assert f.timed_priority(due(8,'odds3f')) < f.timed_priority(other)
assert f.timed_priority(other) < f.timed_priority(due(8,'odds3t'),{due(8,'odds3t')[3]:1})
assert f.timed_priority(due(15,'odds2tf')) < f.timed_priority(due(20,'odds3t'))
assert f.timed_priority(due(15,'odds2tf')) < f.timed_priority(due(15,'odds3t'))
with patch('scheduled_live.request',return_value=(html(),received,'https://example.invalid/odds2tf')) as req,patch('scheduled_live.odds_metadata',return_value=(False,'11:50')):
    row=s.fetch_page(day,1,1,'odds2tf',deadline,received)
    assert req.call_count==1
    assert row['status']=='saved' and len(row['odds'])==15
    assert row['exacta']['status']=='saved' and len(row['exacta']['odds'])==30
    assert row['exacta']['odds']['1-2']==12.1 and row['exacta']['odds']['2-1']==21.1
    assert row['exacta']['fetched_at']==row['fetched_at'] and row['exacta']['publisher_at']==row['publisher_at']
    assert row['exacta']['closing'] is False
with patch('scheduled_live.request',return_value=(html(True),received,'url')),patch('scheduled_live.odds_metadata',return_value=(False,'11:50')):
    row=s.fetch_page(day,1,1,'odds2tf',deadline,received)
    assert row['status']=='saved' and row['exacta']['status']=='partial'
    assert row['exacta']['valid_quotes']==29
with patch('scheduled_live.request',return_value=(html(),deadline,'url')),patch('scheduled_live.odds_metadata',return_value=(True,None)):
    assert s.fetch_page(day,1,1,'odds2tf',deadline,received)['status']=='missing'
    row=s.fetch_page(day,1,1,'odds2tf',closing=True)
    assert row['exacta']['closing'] is True and row['exacta']['valid_quotes']==30
assert 'odds2tf' not in s.closing_pages(date(2026,12,13))
assert 'odds2tf' in s.closing_pages(day)
with TemporaryDirectory() as d:
    root=Path(d)
    with patch('scheduled_live.fetch_page',return_value={'status':'missing'}) as req:
        s.save_closing_odds(root,day,'01-01',{'venue':1,'race':1})
        s.save_closing_odds(root,day,'01-01',{'venue':1,'race':1})
        assert sum(x.args[3]=='odds2tf' for x in req.call_args_list)==1
print('exacta collection regression passed')

# A usable unordered quote must not suppress retries of the ordered book.
planned=datetime.fromisoformat('2026-12-14T16:00:00+09:00')
end=planned+timedelta(minutes=8)
assert f.ordered_due(9,'odds2tf',{'exacta':{'status':'partial'}},planned,1)
q=dict(publisher_at=(planned-timedelta(minutes=2)).isoformat(),status='saved',valid_quotes=30,
       fetched_at=planned.isoformat(),deadline=end.isoformat(),closing=False)
stale9=dict(q,publisher_at=(planned-timedelta(minutes=3)).isoformat())
assert f.ordered_due(9,'odds2tf',{'exacta':stale9},planned,2)
assert f.ordered_due(9,'odds2tf',{'exacta':stale9},planned,3)
assert not f.ordered_due(9,'odds2tf',{'exacta':stale9},planned,5)
assert not f.ordered_due(15,'odds2tf',{'exacta':q},planned,1)
fresh=dict(q,publisher_at=planned.isoformat())
assert f.choose_exacta_observation(q,fresh,planned,end)==fresh
assert f.choose_exacta_observation(fresh,q,planned,end)==fresh
assert not f.ordered_due(9,'odds2tf',{'exacta':fresh},planned,1)
assert f.ordered_due(15,'odds2tf',{'exacta':{'status':'partial'}},planned,2)
assert f.ordered_due(9,'odds2tf',{},planned,1)

# Strictly in-window stale 3T retries, no relaxation of publisher time or host cap.
assert f.ordered_due(8,'odds3t',q,planned,1)
assert not f.ordered_due(8,'odds3t',q,planned,3)
assert f.fresh_trifecta(fresh,planned,end)
assert not f.ordered_due(8,'odds3t',fresh,planned,1)
assert not f.fresh_trifecta(dict(fresh,fetched_at=end.isoformat()),planned,end)
assert f.attempt_limit(9,'odds2tf')==5

# Use real parsers with offline responses. A valid or partially populated
# market is parsed once. Only a known unrendered official shell needs a DOM.
import collect_live
import stable_transport as transport
import os
def page(content):
    return ('<html><head><title>BOAT RACE</title></head><body><div class="contentsFrame1">'+content+'</div></body></html>').encode()
full=page('<table><tr><td>1</td></tr></table>')
with patch.dict(os.environ, BOATRACE_TRANSPORT='http_first',BOATRACE_PREFER_BROWSER='0'), \
     patch.object(transport,'_browser_by_page',{}),patch.object(transport,'_persist_locked'), \
     patch.object(transport,'_admit'),patch.object(transport,'_http',return_value=full) as http, \
     patch.object(transport,'_browser',return_value=full) as render, \
     patch.object(collect_live,'BeautifulSoup',wraps=BeautifulSoup) as parse:
    doc,_,_=collect_live.request('odds2tf',day,1,1)
    assert doc.select_one('td').text=='1' and parse.call_count==1 and http.call_count==1
    render.assert_not_called()
    http.return_value=page('')
    doc,_,_=collect_live.request('odds2tf',day,1,1)
    assert doc.select_one('td').text=='1' and render.call_count==1
    http.return_value=b'<html>unrecognized</html>'
    try:collect_live.request('odds3t',day,1,1)
    except ValueError:pass
    else:raise AssertionError('unexpected content accepted')
    assert render.call_count==1
print('PASS: parse HTTP once, render known empty shell, reject unknown response')

# 8-minute exacta gets the same critical admission as trifecta.
from collection_timing import critical
from public_browser import _exacta_render_quality
assert critical(8,'odds2tf')
assert f.timed_priority(due(8,'odds2tf')) < f.timed_priority(due(8,'odds3t'))
assert f.timed_priority(due(15,'odds2tf')) < f.timed_priority(due(15,'odds3t'))
assert f.timed_priority(due(8,'odds3t')) < f.timed_priority(due(8,'odds2tf'),{due(8,'odds2tf')[3]:1})
with patch('odds_metadata.odds_metadata',return_value=(False,'11:50')):
    assert _exacta_render_quality(html(True))==29
    assert _exacta_render_quality(html())==30
with patch('odds_metadata.odds_metadata',return_value=(False,None)):
    assert _exacta_render_quality(html())==-1
print('PASS: exacta rendering quality and same-window priority')

