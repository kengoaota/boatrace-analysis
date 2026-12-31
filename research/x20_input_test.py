import unittest
from x20_scene_test import obs
from x20_input_audit import FALLBACK, plans, ORDERS, racing_strength, evaluate, report
from x20_input_calibration import lock, transport, Profile, audit


class TestInputs(unittest.TestCase):
    def test_marginal(self):
        profile = Profile()
        profile.learn("2026-12-10","24-12",dict(w="123",refund=""))
        x = {p:(0. if p.startswith("16") else .01) for p in ORDERS}
        prior = profile.prior("24")
        out = transport(x,prior,2)
        self.assertAlmostEqual(sum(out.values()),1)
        self.assertAlmostEqual(sum(v for t,v in out.items() if t.startswith("16")),prior["16"])
        self.assertNotEqual(prior["12"],profile.prior("01")["12"])

    def test_delayed_outcome(self):
        a = obs()
        q = plans(a,dict(mode=FALLBACK))
        y = dict(w="123",pay=400,pay2=200,refund="",known=2000000000)
        test = {"2026-12-30":{"01-01":[a,y],"01-02":[a,dict(missing="cancelled")]}}
        frozen = {"2026-12-30":{"01-01":q,"01-02":q}}
        before = lock(test,frozen)
        test["2026-12-29"] = {"01-01":[a,y]}
        frozen["2026-12-29"] = {}
        self.assertEqual(before["2026-12-30"],lock(test,frozen)["2026-12-30"])
        y["known"] = 1
        locked = lock(test,frozen)
        self.assertNotEqual(before["2026-12-30"],locked["2026-12-30"])
        self.assertEqual(audit(evaluate(locked,test))["n"],1)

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
