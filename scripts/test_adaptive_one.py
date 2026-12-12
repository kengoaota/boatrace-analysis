import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from scripts import adaptive_one as a


class AdaptiveTests(unittest.TestCase):
    def test_switch(self):
        rows = [dict.fromkeys(a.MODES, 0) for _ in range(20)]
        rows[0]['X20'] = 40000
        self.assertEqual(a.decide(rows, 'I')[0], 'I')
        for r in rows[:4]:
            r['odds_free'] = 800
        self.assertEqual(a.decide(rows[:19], 'I')[0], 'I')
        self.assertEqual(a.decide(rows, 'I')[0], 'odds_free')
        rows[1]['I'] = 1900
        self.assertEqual(a.decide(rows, 'I')[0], 'I')

    def test_lock(self):
        def put(p, data, immutable):
            p.parent.mkdir(exist_ok=True)
            with p.open('x') as f:
                json.dump(data, f)
        t = datetime(2026,12,12,10,29,tzinfo=a.JST)
        with TemporaryDirectory() as d:
            def run(t, sha):
                return a.review(Path(d), Path(d), {}, {}, ({},{}), t, sha, put)
            self.assertEqual(run(t,'a'),run(t,'b'))
            self.assertEqual(run(t+timedelta(minutes=1),'c')['slot'],'1030')

    def test_ticket(self):
        t = datetime(2026,12,12,10,29,tzinfo=a.JST)
        x = dict(key='05-01', cutoff=(t+timedelta(minutes=1)).isoformat(),
                 calculated_at=t.isoformat(), trifecta='1-3-2')
        self.assertEqual(a.candidate('X20',x,(),t)[0],'132')
        self.assertIsNone(a.candidate('X20',x,(),t-timedelta(seconds=1)))
        x['calculated_at']=x['cutoff']
        self.assertIsNone(a.candidate('X20',x,(),t+timedelta(minutes=2)))
        x['production_axis8']=dict(policy='venue-2pp-zero-excluded-high-odds-v2',tickets=['123'])
        self.assertIsNone(a.candidate('I',x,(),t,True))
