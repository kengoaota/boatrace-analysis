from copy import deepcopy
from datetime import datetime
from math import isclose
from unittest import TestCase,main

from x20_turn_test import example
from x20_turn_study import freeze
from x20_turn_model import forecast, History as Base
from x20_scene_rules import ORDERS
from x20_order_choice import History,initialize,features,joint,Choice,solve
from x20_order_rules import predict_days,propose,keep_pairs,swap,expand
from x20_order_study import score,summary
from x20_order_ledger import pattern,faults
from x20_order_context import adjust,distribute
from x20_order_check import verify,report
from x20_order_balance import retain,align

class Check(TestCase):
    def test_solver(self):
        self.assertAlmostEqual(solve([[4,0],[1,3]],[1,2])[0],1/11)
        m = Choice(1)
        f = {"1":(.5,(1.,)),"2":(.5,(0.,))}
        m.add(f,"1")
        self.assertEqual(m.prob(f)["1"],.5)
        m.finish()
        self.assertGreater(m.prob(f)["1"],.5)

    def test_rules(self):
        for i in range(4):
            x,y = example()
            if i&1:
                x.update(entry=None,ex=None,st={})
            if i&2:
                x["book"] = {z:4+j for j,z in enumerate(ORDERS)}
            p = forecast(Base(),"01",x)
            fr = features(History(),"01",x,p)
            self.assertEqual(len(fr),37)
            m = joint(initialize()["move"],fr)
            self.assertTrue(isclose(sum(m.values()),1.))
            for name in ("strong","mixed","open"):
                p["group"] = name
                o = propose(p,x,m,m)["picks"]
                self.assertEqual([z[:2] for z in o["third"]],[z[:2] for z in o["base"]])
                self.assertTrue(all(len(set(t))==len(t) for t in o.values()))
                if name=="strong":
                    self.assertEqual(o["switch"],o["third"])
                if not x["book"]:
                    self.assertEqual(o["move"],o["price"])
        self.assertEqual(swap("523"),"253")
        self.assertEqual(swap("52"),"25")

    def test_diagnosis(self):
        tests = [(["123"],"hit"),(["124","213"],"third"),(["213","132"],"swap12"),
                 (["132"],"swap23"),(["231"],"other_order"),(["214"],"reverse_and_third"),
                 (["154"],"first_only"),(["453"],"no_first")]
        rows = []
        for t,lab in tests:
            p = pattern("123",t,["12"])
            self.assertEqual(p["label"],lab)
            rows.append(dict(check=p))
        out = faults(rows)
        self.assertEqual(out["set_miss"],4)
        self.assertEqual(out["swap12_any"],2)

    def test_chronology(self):
        x,y = example()
        d,e,f = "2026-12-09","2026-12-10","2026-12-11"
        midnight = datetime.fromisoformat(e+"T00:00:00+09:00").timestamp()
        data = {d:{"01-01":[x,dict(y,known=midnight)],"01-02":[x,dict(y,refund="1")]},
                e:{"01-01":[x,dict(y,known=None)]},f:{"01-01":[x,y]}}
        def evaluate(data):
            l,u,_ = freeze(data)
            return predict_days(data,l,u)
        p,a,c = evaluate(data)
        self.assertEqual([a[k]["training"] for k in (d,e,f)],[0,0,1])
        changed = deepcopy(data)
        changed[d]["01-01"][1].update(w="123",pay=1200)
        q,b,t = evaluate(changed)
        self.assertEqual([p[d],p[e]],[q[d],q[e]])
        self.assertNotEqual(c[f],t[f])
        changed[d]["01-01"][1].update(w="234",pay=12340)
        self.assertEqual(p,evaluate(changed)[0])
        r = score(d,"01-02",p[d]["01-02"],dict(y,refund="1"))
        r["sets"] = p[d]["01-02"]["picks"]
        self.assertEqual(summary([r])["move"]["alt"]["refunds"],
                         100*sum("1" in t for t in r["sets"]["move"]))

    def test_retain(self):
        old = ["12","13","14","15","16"]
        new = ["12","21","14","15","31"]
        self.assertEqual(retain(old,new,"1",.49),new)
        self.assertEqual(retain(old,new,"1",.50),["12","21","14","15","13"])
        self.assertEqual(retain(old,old,"1",.6),old)

    def test_context_timing(self):
        x,y = example()
        d,e = "2026-12-09","2026-12-10"
        book = {z:4+j for j,z in enumerate(ORDERS)}
        data = {d:{"01-01":[x,y],"01-02":[dict(x,book=book),y]},e:{"01-01":[x,y]}}
        locked,truth,_ = freeze(data)
        dist = {}
        raw,_,_ = predict_days(data,locked,truth,dist)
        z,a = adjust(locked,raw,dist,truth)
        self.assertEqual(a[d]["escape_fit"],0)
        self.assertEqual(a[e]["escape_fit"],2)
        self.assertEqual(z[d]["01-01"]["picks"]["segment"],raw[d]["01-01"]["picks"]["plain"])
        self.assertEqual(z[d]["01-02"]["picks"]["segment"],raw[d]["01-02"]["picks"]["switch"])
        self.assertEqual(z[d]["01-02"]["picks"]["segment2"],raw[d]["01-02"]["picks"]["base2"])
        g = [verify(d,k,locked[d][k],raw[d][k],z[d][k],truth[d][k]) for k in z[d]]
        self.assertEqual(report(g)["read"]["n"],2)
        self.assertEqual(align(g)["group"]["n"],sum(r["group"]=="open" for r in g))
        copied = deepcopy(truth)
        copied[d]["01-02"] = dict(y,style="逃げ",w="123")
        self.assertEqual(adjust(locked,raw,dist,copied)[0][d],z[d])
        self.assertEqual(distribute(dist[d,"01-02"][1],.4,"2差し",raw[d]["01-02"]["picks"]["base"])[1]
                         in ("rank","reverse"),True)

if __name__=="__main__":
    main()
