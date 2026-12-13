import unittest,datetime
from biyori_odds_batch import Pace,retry_after,priority,explicit_no_history,eligible_after,defer_key,target_priority,may_select
class Policy(unittest.TestCase):
    def test_pace(self):
        p=Pace(3)
        self.assertEqual(p.interval,3)
        p.failed();self.assertEqual(p.interval,6)
        for _ in range(100):p.success(1)
        self.assertEqual(p.interval,3)
        self.assertGreaterEqual(p.cooldown(2),60)
        p.success(10);self.assertEqual(p.interval,6)
    def test_header(self):
        self.assertEqual(retry_after('900'),900)
        self.assertEqual(retry_after(None),120)
        self.assertEqual(retry_after('Wed, 21 Oct 2015 07:28:00 GMT',datetime.datetime(2015,10,21,7,26,tzinfo=datetime.timezone.utc)),120)
    def test_latest_first(self):
        def row(d,s):
            return {'date':d,'venue':1,'race':1,'missing_exact':[{'slot':s,'market':'tierce'}]}
        self.assertEqual([x['date'] for x in sorted([row('2026-01-01',10),row('2026-12-11',20),row('2026-12-10',10)],key=priority,reverse=True)],['2026-12-11','2026-12-10','2026-01-01'])
        self.assertGreater(priority(row('2026-12-11',10)),priority(row('2026-12-11',20)))
    def test_other_race_priority(self):
        a={'date':'2026-12-02','venue':11,'race':12,'missing_exact':[{'slot':10,'market':'tierce'}]}
        b={'date':'2026-12-01','venue':12,'race':1,'missing_exact':[{'slot':10,'market':'tierce'}]}
        state={defer_key(a):{'retry_after_epoch':100}}
        self.assertGreater(target_priority(b,state),target_priority(a,state))
        self.assertFalse(may_select(a,state,99))
        self.assertTrue(may_select(a,state,101))
        self.assertFalse(may_select(a,state,101,True))
        self.assertTrue(may_select(b,state,101,True))
    def test_unavailable(self):
        self.assertTrue(explicit_no_history(['オッズ履歴がありません。']))
        self.assertFalse(explicit_no_history(['オッズ履歴','データなし','']))
        self.assertFalse(eligible_after({'retry_after_epoch':100},99))
        self.assertTrue(eligible_after({'retry_after_epoch':100},100))
        self.assertTrue(eligible_after(None,99))
        self.assertEqual(defer_key({'date':'2026-12-02','venue':1,'race':2}),'2026-12-02/01-02')
if __name__=='__main__':unittest.main()
