import json,sys,unittest
from pathlib import Path
from datetime import date
import numpy as np
import weekly
from connect_saved import infer,C,O,KEY
from datetime import datetime
HERE=Path(__file__).resolve().parent
class WeeklyTest(unittest.TestCase):
    def test_week_anchor(self):
        self.assertEqual(weekly.week_start(date(2026,12,5)),date(2026,12,1))
        self.assertEqual(weekly.week_start(date(2026,12,8)),date(2026,12,8))
    def test_observation_slots(self):
        d=date(2026,12,18)
        p=dict(cutoff='2026-12-18T17:10:00+09:00',
               calculated_at='2026-12-18T17:06:00+09:00',
               save_attempt_at='2026-12-18T17:07:00+09:00',
               odds_fetched_at=['2026-12-18T17:02:21+09:00']*2,timed_slot=8)
        self.assertTrue(weekly.valid_observation_time(p,d))
        self.assertFalse(weekly.valid_observation_time(dict(p,timed_slot=10),d))
        self.assertFalse(weekly.valid_observation_time(dict(p,save_attempt_at=p['cutoff']),d))
        self.assertFalse(weekly.valid_observation_time(dict(p,calculated_at='2026-12-18T17:01:00+09:00'),d))
        self.assertTrue(weekly.valid_observation_time(dict(p,timed_slot=10,odds_fetched_at=['2026-12-18T17:00:21+09:00']*2),d))
    def test_no_data(self):
        self.assertTrue(all(v['rule'] is None for v in weekly.select([],date(2026,12,5))['venues'].values()))
    def test_rule_threshold_and_future(self):
        c={weekly.rule_key(*x):None for x in weekly.RULES}
        k='global:15:0.9';c[k]={'combination':'1-2-3'}
        rows=[dict(date=f'2026-11-{i//12+20:02}',venue=1,race=i%12+1,candidates=c,winner='1-2-3',payout=400) for i in range(25)]
        day=date(2026,12,5)
        self.assertIsNone(weekly.select(rows[:24],day)['venues']['1']['rule'])
        future=dict(rows[0],date='2026-12-01')
        self.assertIsNone(weekly.select(rows[:24]+[future,rows[0]],day)['venues']['1']['rule'])
        self.assertEqual(weekly.select(rows,day)['venues']['1']['rule'],k)
        low=[dict(r,payout=100) for r in rows]
        self.assertIsNone(weekly.select(low,day)['venues']['1']['rule'])
    def test_fixed_rule_equivalence(self):
        report=json.loads((HERE.parent/'v3.0'/'quant_v3_report.json').read_text())
        p={}
        for name,keys in [('odds3f',C),('odds3t',O)]:
            p[name]=dict(status='saved',publisher_at='2026-12-05T12:00:00+09:00',fetched_at='2026-12-05T12:00:01+09:00',odds={KEY(c):float(2+i%14) for i,c in enumerate(keys)})
        rec=dict(deadline='2026-12-05T12:10:00+09:00',pages=p,publisher_skew_seconds=0)
        entry=dict(fetched_at='2026-12-05T09:00:00+09:00')
        x=np.zeros((6,19));x[:,:6]=np.eye(6)
        old=infer(x,8,rec,entry,report,datetime.fromisoformat('2026-12-05T12:00:05+09:00'),False)
        new=weekly.candidates(x,8,rec,report)
        self.assertEqual(len(new),36)
        c=new['global:15:0.9']
        self.assertEqual(c is not None,old['virtual_rule_pass'])
        if c:
            self.assertEqual(c['combination'],old['combination'])
            self.assertAlmostEqual(c['expected_return'],old['expected_return'])
    def test_trimmed_max(self):
        k='base:8:0.9';c={k:{'combination':'1-2-3'}}
        rows=[dict(date=f'2026-11-{20+i//12:02}',venue=1,race=i%12+1,candidates=c,winner='1-2-3',payout=100 if i else 100000) for i in range(25)]
        self.assertIsNone(weekly.select(rows,date(2026,12,5))['venues']['1']['rule'])
if __name__=='__main__':unittest.main()
