"""Offline regression tests for permissioned secondary-source observations."""
from datetime import date, datetime, timedelta
from itertools import permutations, combinations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boatman_odds import JST, parse_ranked, published_at, eligible_times, observation
from early_odds_policy import choose_timed_quote


def rows(n, ordered):
    keys = permutations('123456', n) if ordered else combinations('123456', n)
    return [['人気','組','オッズ']] + [[str(i), ('\n-\n' if ordered else '\n=\n').join(k), f'{i+1}.5']
                                  for i,k in enumerate(keys, 1)]


class TestBoatman(unittest.TestCase):
    def setUp(self):
        self.day=date(2026,12,21)
        self.deadline=datetime(2026,12,21,15,48,tzinfo=JST)
        self.planned=self.deadline-timedelta(minutes=15)

    def test_complete_all_markets(self):
        self.assertEqual(len(parse_ranked(rows(3,True),3,True)),120)
        self.assertEqual(len(parse_ranked(rows(3,False),3,False)),20)
        self.assertEqual(len(parse_ranked(rows(2,True),2,True)),30)
        self.assertEqual(len(parse_ranked(rows(2,False),2,False)),15)
        r=rows(3,True); r[1][1]+=' 当たり';r[1][2]='▲ 2,306'
        self.assertEqual(parse_ranked(r,3,True)['1-2-3'],2306)

    def test_reject_missing_duplicate_invalid(self):
        r=rows(3,True)
        for bad in (r[:-1],r+[r[1]],r[:1]+[[r[1][0],r[1][1],'-']]+r[2:]):
            with self.assertRaises(ValueError):parse_ranked(bad,3,True)
        with self.assertRaises(ValueError):parse_ranked(rows(3,False),3,True)

    def test_only_market_timestamp(self):
        self.assertEqual(published_at('更新 15:09\n15:03:11 時点（締切前）のオッズ',self.day).second,11)
        self.assertEqual(published_at('13:12 時点（締切前）のオッズ。結果は 1-3-4',self.day).minute,12)
        for bad in ('15:03 更新','確定オッズ 15:40','15:03 時点のオッズ\n15:04 時点のオッズ'):
            with self.assertRaises(ValueError):published_at(bad,self.day)

    def test_timed_and_delayed_separation(self):
        p=self.planned;cut=self.deadline
        for at,pub in ((p,p-timedelta(minutes=2)),(p+timedelta(seconds=55),p)):
            self.assertTrue(eligible_times(at,pub,cut,p))
        for at,pub in ((p+timedelta(seconds=56),p),(cut,p),(p,p+timedelta(seconds=1)),(p,p-timedelta(minutes=3))):
            self.assertFalse(eligible_times(at,pub,cut,p))
        self.assertTrue(eligible_times(p+timedelta(minutes=4),p+timedelta(minutes=3),cut))
        self.assertFalse(eligible_times(cut,p,cut))

    def test_observation_compatible_and_no_overwrite(self):
        p=self.planned;cut=self.deadline
        q=parse_ranked(rows(2,False),2,False);e=parse_ranked(rows(2,True),2,True)
        x=observation('odds2tf','https://boatman-a.com/race/20261221/16/11#xodh',p,p,p,cut,p,q,e)
        self.assertEqual(x['exacta']['valid_quotes'],30)
        self.assertEqual(x['valid_quotes'],15)
        self.assertEqual(x['source_provider'],'boatman-ai')
        self.assertEqual(x['exacta']['fetched_at'],x['fetched_at'])
        official=dict(x,source='https://www.boatrace.jp',source_provider='official')
        self.assertEqual(choose_timed_quote(official,x,p,cut,timedelta(seconds=55)),official)
        missing=dict(page='odds2tf',status='missing')
        self.assertEqual(choose_timed_quote(missing,x,p,cut,timedelta(seconds=55)),x)
        with self.assertRaises(ValueError):observation('odds2tf','source',p,cut,p,cut,p,q,e)


if __name__=='__main__':unittest.main()
