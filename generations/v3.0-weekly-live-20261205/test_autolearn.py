import unittest
from datetime import date,timedelta
import autolearn as a

class Test(unittest.TestCase):
    def rows(self,start,days):
        rows=[]
        for i in range(days):
            d=start+timedelta(days=i)
            for r in range(1,7):
                c={k:None for k in a.RULES}
                c[a.BASE]={'combination':'1-2-4'}
                c['venue_shrink:15:0.9']={'combination':'1-2-3'}
                rows.append(dict(date=str(d),venue=1,race=r,candidates=c,winner='1-2-3',payout=400))
        return rows
    def test_freeze_validate_promote(self):
        d=date(2026,12,5);train=self.rows(d-timedelta(days=28),28)
        p=a.build(train+self.rows(d,1),d)
        v=p['venues']['1'];self.assertEqual(v['active_rule'],a.BASE)
        self.assertEqual(v['pending']['rule'],'venue_shrink:15:0.9')
        self.assertEqual(v['observed_races'],168)
        hold=self.rows(d,14)
        mid=a.build(train+hold,d+timedelta(days=7),p)
        self.assertEqual(mid['venues']['1']['active_rule'],a.BASE)
        self.assertEqual(mid['venues']['1']['pending'],v['pending'])
        final=a.build(train+hold,d+timedelta(days=14),mid)
        self.assertEqual(final['venues']['1']['decision'],'promoted')
        self.assertEqual(final['venues']['1']['active_rule'],'venue_shrink:15:0.9')
        self.assertTrue(final['venues']['1']['evaluation']['passed'])
    def test_reject_and_insufficient(self):
        d=date(2026,12,5);train=self.rows(d-timedelta(days=28),28)
        p=a.build(train,d)
        bad=self.rows(d,14)
        for r in bad:r['winner']='1-2-4'
        q=a.build(train+bad,d+timedelta(days=14),p)
        self.assertEqual(q['venues']['1']['decision'],'rejected')
        q=a.build(train,d+timedelta(days=14),p)
        self.assertEqual(q['venues']['1']['decision'],'insufficient_holdout')
        self.assertEqual(q['venues']['1']['active_rule'],a.BASE)
    def test_no_future_duplicate(self):
        d=date(2026,12,5);rows=self.rows(d,2)
        p=a.build(rows,d)
        self.assertEqual(p['venues']['1']['observed_races'],0)
        rows=self.rows(d-timedelta(days=1),1)
        p=a.build(rows+rows,d)
        self.assertEqual(p['venues']['1']['observed_races'],6)
        self.assertIsNone(p['venues']['1']['pending'])
if __name__=='__main__':unittest.main()
