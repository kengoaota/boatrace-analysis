import unittest
from scripts.historical_audit_display import render,METHODS,SECTIONS
class DisplayTest(unittest.TestCase):
    def sample(self):
        return {"date":"2020-01-01","races":[{"date":"2020-01-01","key":"02-03","cutoff":"2020-01-01T11:39:00+09:00","result_status":"confirmed","result_fetched_at":"2020-01-01T12:00:00+09:00","source_sha":"fixture-not-real","result":"架空テスト","methods":{},"sections":{}}]}
    def test_fixed_order(self):
        x=self.sample();a=render(x);self.assertEqual(a,render(x))
        for names in (METHODS[:7],SECTIONS[:6],SECTIONS[6:]):
            pos=[a.index("| "+n+" |") for n in names];self.assertEqual(pos,sorted(pos))
        self.assertIn("厳選8点 | 未取得",a)
    def test_late_rejected(self):
        x=self.sample();x["races"][0]["methods"]["従来型"]={"calculated_at":"2020-01-01T11:40:00+09:00"}
        with self.assertRaises(ValueError):render(x)
    def test_unconfirmed_rejected(self):
        x=self.sample();x["races"][0]["result_status"]="pending"
        with self.assertRaises(ValueError):render(x)
    def test_duplicate_rejected(self):
        x=self.sample();x["races"].append(x["races"][0])
        with self.assertRaises(ValueError):render(x)
if __name__=="__main__":unittest.main()
