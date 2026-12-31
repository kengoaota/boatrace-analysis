from copy import deepcopy
from datetime import datetime
import unittest
from x20_turn_test import example
from x20_turn_study import freeze as original
from x20_order_rules import predict_days
from x20_order_context import adjust
from x20_runner_source import flip,status
from x20_runner_model import freeze,key,build,History,forecast,Choice,FEATURES,ORDERS
from x20_runner_rules import choose,options,RULES,replace
from x20_runner_study import event,diagnostics
from x20_runner_gate import inside,choose_more,LABELS
from x20_runner_replay import collect,compare,forecast_export,grade_export

def fixture():
    x,y = example()
    d,e,f = "2026-12-09","2026-12-10","2026-12-11"
    dawn = datetime.fromisoformat(e+"T00:00:00+09:00").timestamp()
    z = dict(x,book={t:3+i for i,t in enumerate(ORDERS)})
    data = {d:{"01-01":[x,dict(y,known=dawn)],"01-02":[z,dict(y,refund="1")]},
            e:{"01-01":[dict(x,entry=None,ex=None,st={}),dict(y,known=None)]},
            f:{"01-01":[z,y]}}
    p,truth,_ = original(data)
    dist = {}
    raw,_,_ = predict_days(data,p,truth,dist)
    led,_ = adjust(p,raw,dist,truth)
    inputs = {day:{k:dict(base=s["picks"]["segment"],s=s,p=p[day][k],x=data[day][k][0],
                          plain=dist[day,k][0],move=dist[day,k][1]) for k,s in group.items()} for day,group in led.items()}
    return inputs,truth

class RunnerTests(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(flip("523"),"532")
        self.assertEqual(flip(flip("524")),"524")
        for a in ("123","132"):
            self.assertEqual(key(a),"123")
            self.assertEqual(status(["123","132"],a),"both")
        self.assertEqual(status(["132"],"123"),"flipped")
        self.assertEqual(status(["213"],"123"),"absent")

    def test_calibration(self):
        r,t = fixture()
        z = r[min(r)]["01-02"]
        frames = build(z,History(),"01")
        self.assertEqual(len(frames),60)
        model = Choice(len(FEATURES))
        model.beta[2] = 1.
        pr,q,q0 = forecast(frames,model)
        self.assertAlmostEqual(sum(pr.values()),1.)
        for k,g in frames.items():
            self.assertAlmostEqual(q[k]+q[flip(k)],1.)
            self.assertAlmostEqual(pr[k]+pr[flip(k)],sum(a for a,b in g.values()))
        for c in options(z["base"],z,pr,q):
            picks = replace(z["base"],c)
            self.assertEqual(len(set(picks)),8)
            self.assertEqual({b[0] for b in picks},{b[0] for b in z["base"]})
            self.assertTrue(c["add"] in picks and c["seed"] in picks)

    def test_boundary(self):
        r,t = fixture()
        d,e,f = sorted(r)
        p,a,_ = freeze(r,t,choose)
        self.assertEqual([a[k]["n"] for k in (d,e,f)],[0,0,1])
        t2 = deepcopy(t)
        t2[d]["01-01"].update(w="243",pay=4410)
        q,b,_ = freeze(r,t2,choose)
        self.assertEqual([p[d],p[e]],[q[d],q[e]])
        self.assertNotEqual(a[f]["weights"],b[f]["weights"])
        t2[d]["01-01"].update(w="234")
        self.assertEqual(freeze(r,t2,choose)[0],p)
        g = [event(d,k,r[d][k],p[d][k],t[d][k]) for k in p[d]]
        for m in RULES:
            self.assertEqual(diagnostics(g,m)["alt"]["refunds"],100*sum("1" in z for z in p[d]["01-02"]["picks"][m]))

    def test_guard(self):
        self.assertIsNone(inside({"add":"132"},"213456"))
        self.assertIsNotNone(inside({"add":"231"},"213456"))
        r,t = fixture()
        combined,_,_ = freeze(r,t,choose_more)
        raw = {d:{k:v[0] for k,v in day.items()} for d,day in combined.items()}
        locked = {d:{k:v[1] for k,v in day.items()} for d,day in combined.items()}
        for d,day in locked.items():
            for k,z in day.items():
                self.assertEqual(set(z["picks"]),set(LABELS))
                self.assertEqual(raw[d][k]["picks"]["within"],z["picks"]["within"])
        g,c = collect(r,t,raw,locked)
        out = compare(g["archive"])
        self.assertEqual(out["inside"]["gain"]+out["outside"]["gain"],out["within"]["gain"])
        self.assertEqual(out["inside"]["new_flips"],0)

if __name__=="__main__":
    unittest.main()
