import unittest
from x20_scene_test import obs
from x20_input_audit import FALLBACK, plans, ORDERS, racing_strength, evaluate, report


class TestInputs(unittest.TestCase):
    def test_only_explicit_fallback(self):
        a = obs()
        a["book"] = {p:100. for p in ORDERS}
        a["book"]["541"] = 3.
        for key in ("native_order_distribution","unmarked","unknown"):
            self.assertTrue(all(aa==bb for aa,bb in plans(a,{"mode":key})["plans"].values()))
        out = plans(a,{"mode":FALLBACK})["plans"]
        self.assertEqual(out["marketT"][1][0],"541")
        self.assertEqual(out["mixedT"][1][0],"541")
        self.assertEqual(out["thirdE"][1][0],"54")
        self.assertAlmostEqual(sum(racing_strength(a).values()),1.)
        for m,(ref,alt) in out.items():
            self.assertEqual(len(set(alt)),len(ref))
            self.assertEqual(len(alt),8 if m.endswith("T") else 5)

    def test_incomplete(self):
        a = obs()
        a["entry"] = None
        m = dict(mode=FALLBACK,history="test",ex=False)
        p = plans(a,m)
        self.assertTrue(all(aa==bb for aa,bb in p["plans"].values()))
        locked = {"2026-12-30":{"01-01":p,"01-02":p}}
        data = {"2026-12-30":{"01-01":[a,dict(w="123",pay=640,pay2=300,refund="6")],
                              "01-02":[a,dict(missing="no_result")]}}
        scores = report(evaluate(locked,data))
        self.assertEqual(scores["fallback"]["mixedT"]["n"],1)
        self.assertEqual(scores["all"]["marketT"]["gain"],0)


if __name__=="__main__":
    unittest.main()
