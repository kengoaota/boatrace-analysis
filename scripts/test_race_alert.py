from scripts.race_alert import *
import unittest
from tempfile import TemporaryDirectory


class TestAlert(unittest.TestCase):
    def test_delivery(self):
        cut=datetime(2026,12,12,13,16,tzinfo=JST)
        now=cut-timedelta(minutes=7)
        calc=(now-timedelta(minutes=2)).isoformat()
        pick=dict(policy='adaptive-one-v1',mode='I',ticket='123',calculated_at=calc,source_at=calc)
        row=dict(key='05-07',status='saved',adaptive_one=pick,cutoff=cut.isoformat(),calculated_at=calc)
        index=dict(date='2026-12-12',races=[row,row],adaptive_review=dict(paused=False))
        schedule=dict(date=index['date'],races={'05-07':dict(status='scheduled',deadline_jst='13:16')})
        self.assertFalse(alerts(dict(index,adaptive_review=dict(paused=True)),schedule,now))
        self.assertFalse(alerts(dict(index,adaptive_review=dict(paused=False,resumed_at=now.isoformat())),schedule,now))
        due=alerts(index,schedule,now)
        self.assertEqual(len(due),1)
        self.assertFalse(alerts(index,schedule,cut))
        self.assertFalse(alerts(index,schedule,now-timedelta(seconds=1)))
        schedule['races']['05-07']['result_posted']=True
        self.assertFalse(alerts(index,schedule,now))
        posts=[]
        def mock(url,body=None):
            if url==ISSUE:return dict(state='open')
            if not body:return posts
            posts.append(dict(user=dict(login='github-actions[bot]'),body=body))
            return dict(html_url='mock')
        with TemporaryDirectory() as tmp:
            for folder in ['first','first','restart']:
                send(due,Path(tmp)/folder,mock,lambda:now)
            self.assertEqual(len(posts),1)
            self.assertIn('@kengoaota 多摩川7R｜13:16締切',posts[0]['body'])
            send(due,Path(tmp)/'closed',lambda url: dict(state='closed'),lambda:now)
