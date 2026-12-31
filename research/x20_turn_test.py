import unittest
from copy import deepcopy
from x20_turn_model import E,S,M,Z,History,forecast
from x20_turn_input import trial_start
from x20_turn_study import freeze, score, report
from x20_turn_probe import event,analyze,display,trace

def example():
    lanes = "123456"
    ex = {a:[685,i,0] for i,a in enumerate("132456",1)}
    card = {a:[str(4000+int(a)),"A2",0,.17,5.,6.,30.] for a in lanes}
    x = dict(m=8,ex=ex,entry=card,book={},st={a:.02 for a in lanes},weather=None,
             cut=1000,at=520,provenance={"entry":[510,480]})
    y = dict(w="234",style=S,known=1,pay=5100,pay2=970,refund="",
             racers={a:[card[a][0],int(a),int(a)] for a in lanes})
    return x,y

class Test(unittest.TestCase):
    def test_trials(self):
        self.assertEqual(trial_start("F.04"),-.04)
        self.assertIsNone(trial_start("L"))
        x,y = example()
        p = forecast(History(),"01",x)
        self.assertEqual(p["line"],"132456")
        self.assertEqual(p["probabilities"].get("3"+Z),None)
        self.assertIn("2"+Z,p["probabilities"])
        self.assertAlmostEqual(sum(p["probabilities"].values()),1,places=6)
        x["st"]["3"]=.3
        q = forecast(History(),"01",x)
        self.assertGreater(q["probabilities"]["2"+M]/q["probabilities"]["2"+S],
                           p["probabilities"]["2"+M]/p["probabilities"]["2"+S])
        self.assertLessEqual(abs(q["start"][1]-p["start"][1]),.0181)
        for name in ("turn","neutral"):
            self.assertEqual([len(set(t)) for t in p[name]],[8,5])
        self.assertEqual(len(set(p["hedge"])),8)
        x.update(ex=None,st={},entry=None)
        self.assertFalse(forecast(History(),"02",x)["ex"])

    def test_lock(self):
        x,y = example()
        d = "2026-12-09"
        a = {"2026-12-08":{"01-01":[{},dict(y,known=9999999999)]},
             d:{"01-01":[x,y],"01-02":[x,y]},"2026-12-10":{"01-01":[x,y]}}
        l,_,audit = freeze(a)
        self.assertEqual(audit[d]["n"],0)
        self.assertEqual(audit["2026-12-10"]["n"],2)
        b = deepcopy(a)
        b[d]["01-01"][1].update(w="123",style=E,pay=900)
        self.assertEqual(freeze(b)[0][d],l[d])
        p = l[d]["01-02"]
        r = score(d,"01-02",p,dict(y,refund="1"))
        self.assertEqual(r["lineup"],"changed")
        self.assertEqual(r["plans"]["tri"][4],100*sum("1" in t for t in p["turn"][0]))
        self.assertEqual(report([r])["reading"]["n"],1)
        self.assertEqual(score(d,"01-02",p,dict(y,style=""))["lead"],False)

    def test_wall(self):
        x,y = example()
        p = forecast(History(),"02",x)
        self.assertIn("132456",display(p)["進入"])
        probe = event("2026-12-09","02-01",p,y)
        self.assertTrue(probe["rated"])
        self.assertEqual(analyze([probe])["count"]["n"],1)
        p["start"] = [.20,.12,.15,.15,.17,.17]
        p["counter"].update(boat="2",course=3,inside="3",move=M,follow=["231","234"])
        z = trace(p,lambda t:dict(boat=t[0],move=t[1],course=2,follow=["312","321"]),None)
        self.assertEqual(z["case"],"inner")
        self.assertEqual(z["alternative"]["boat"],"3")
        self.assertEqual(z["target"][0][:2],"24")
        self.assertEqual(len(set(z["guarded"])),8)

if __name__=="__main__":
    unittest.main()
