import unittest,datetime
from biyori_odds_batch import Pace,retry_after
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
if __name__=='__main__':unittest.main()
