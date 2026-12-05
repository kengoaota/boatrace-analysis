import unittest, itertools, json
from pathlib import Path
from quant_v3_inference import infer, base_probs, C,O,KEY
REPORT=json.loads((Path(__file__).parent.parent/'v3.0'/'quant_v3_report.json').read_text())
class Test(unittest.TestCase):
    def fixture(self):
        p={}
        for name,keys in [('odds3f',C),('odds3t',O)]:
            p[name]={'status':'saved','publisher_at':'2026-12-05T11:00:00+09:00','fetched_at':'2026-12-05T11:00:10+09:00','odds':{KEY(c):float(len(keys)) for c in keys}}
        return {'publisher_skew_seconds':0,'pages':p}
    def run_case(self,r,verified=True,asof='2026-12-05T11:00:20+09:00'):
        return infer([[0.]*19 for _ in range(6)],8,r,'2026-12-05T11:10:00+09:00',asof,'2026-12-05T01:00:00+09:00',REPORT,verified)
    def test_uniform(self):
        self.assertAlmostEqual(sum(base_probs([[0.]*19 for _ in range(6)],REPORT['weights']['base'])),1)
        z=self.run_case(self.fixture())
        self.assertAlmostEqual(sum(z['probabilities']),1)
        self.assertFalse(z['virtual_rule_pass'])
    def test_missing(self):
        r=self.fixture();r['pages']['odds3t']['odds'].pop(next(iter(r['pages']['odds3t']['odds'])))
        with self.assertRaises(ValueError): self.run_case(r)
    def test_late(self):
        with self.assertRaises(ValueError): self.run_case(self.fixture(),asof='2026-12-05T11:02:00+09:00')
    def test_unverified(self):
        with self.assertRaises(ValueError): self.run_case(self.fixture(),False)
if __name__=='__main__': unittest.main()
