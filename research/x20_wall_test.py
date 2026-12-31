import unittest
from copy import deepcopy
from unittest.mock import patch
from x20_article_test import examples
from x20_wall_model import freeze,flags,M,MODELS
from x20_wall_read import measure,score
from x20_wall_rules import choose,match,seal,TRI,PAIR,Past
from x20_wall_replay import collect,summary
from x20_wall_review import merge,alternatives,review,attach,TAGS
from x20_wall_control import propose,make_controls,compare
from x20_scene_source import digest

class WallTest(unittest.TestCase):
    def test_overlap(self):
        start=["12","13","14","15","21"]
        base=start[:-1]+["23"]
        alt=start[:-1]+["34"]
        clash,keep,both=merge(base,start,alt)
        self.assertTrue(clash)
        self.assertEqual(keep,base)
        self.assertEqual(both,["12","13","14","23","34"])
        self.assertEqual(merge(start,start,alt),(False,alt,alt))
        p=dict(line="123456",picks={"base":["123","124","125","126","134","145","132","135"],
                 "original":["123","124","125","126","134","145","132","213"]})
        q=dict(boat="4",prob=.10)
        self.assertEqual(propose(p,q,{"415":.10,"435":.03,"413":.11},.10)[-2:],["135","415"])
        self.assertEqual(propose(p,q,{},.12),p["picks"]["base"])
        self.assertEqual(propose(p,dict(boat="6",prob=.25),{},.10),p["picks"]["base"])

    def test_scenarios(self):
        inputs,y=examples()
        d,e,f=sorted(inputs)
        z,a=freeze(inputs,y)
        samples=z[d]["01-01"]
        r=inputs[d]["01-01"]
        prev=dict(base=r["base"],base2=["12","13","14","15","16"])
        prev.update(only_i=prev["base"],one2=prev["base2"])
        prior={date:{k:dict(picks=prev) for k in inputs[date]} for date in inputs}
        for k,v in z[d].items():
            for entry in list(v["rows"].values())[1:]:
                entry.update(adj=.0,min_gap=.0)
            v["rows"]["2"].update(adj=.02,min_gap=.02 if k=="01-01" else .012)
        dy={d:z[d]}
        ps=match(inputs,dy)["archive"]
        self.assertEqual(ps,[[ (d,"01-01","2"),(d,"01-02","2") ]])
        rec,audit=seal(inputs,y,z,prior,{t:{"n":a[t]["history"]} for t in a})
        self.assertEqual([rec[d][k]["field"] for k in sorted(rec[d])],["clear","blocked"])
        self.assertEqual(rec[e]["01-01"]["field"],"none")
        self.assertEqual(rec[d]["01-02"]["picks"]["clear"],prev["only_i"])
        for m in TRI+PAIR:
            self.assertEqual(len(set(rec[d]["01-02"]["picks"][m])),8 if m in TRI else 5)
        rows,focus,coverage=collect(inputs,y,z,rec)
        result=summary(rows["archive"])
        self.assertEqual(result["base"]["cost"],3200)
        self.assertEqual(result["route2"]["cost"],2000)
        for day,data in rec.items():
            for k,row in data.items():
                alternatives(row,z[day][k])
                self.assertEqual(len(row["reads"]),6)
        extra,_,_=collect(inputs,y,z,rec)
        with patch("x20_wall_review.csv_write") as writer:
            attach(extra["archive"],rec,z,y)
            _,header,lines=writer.call_args.args
            self.assertTrue(all(len(line)==len(header) for line in lines))
        test=review(extra["archive"],rec)
        for tag in TAGS:
            self.assertEqual(test[tag]["cost"],2000 if tag.endswith("2") else 3200)
        with patch("x20_wall_control.ROOT",digest(rec)),patch("x20_wall_control.write_gz"):
            make_controls(rec,inputs,y,z,audit)
        rows,_,_=collect(inputs,y,z,rec)
        with patch("x20_wall_review.csv_write"):
            attach(rows["archive"],rec,z,y)
        check=compare(rows["archive"])
        self.assertEqual(check["personal"]["alt"],test["both"]["alt"])

    def test_rank(self):
        inputs,y=examples()
        item=y[min(y)]["01-01"]
        self.assertEqual(flags(item,"132456","2"),(1,0))
        item["racers"]["1"][2]=2
        self.assertEqual(flags(item,"132456","2"),(1,0))
        item["racers"]["1"][2]=3
        self.assertEqual(flags(item,"132456","2"),(1,1))

    def test_dates(self):
        inputs,y=examples()
        d,e,f=sorted(inputs)
        z,a=freeze(inputs,y)
        other=deepcopy(y)
        other[d]["01-01"].update(w="352",pay=7800,style=M)
        q,_=freeze(inputs,other)
        self.assertEqual([a[t]["history"] for t in (d,e,f)],[0,0,1])
        self.assertEqual([z[d],z[e]],[q[d],q[e]])
        self.assertNotEqual(q[f],z[f])
        self.assertEqual(a[f]["rows"]["clear"],5)
        self.assertEqual(z[d]["01-01"]["rows"]["2"]["c"],3)
        for r in z[f]["01-01"]["rows"].values():
            for tag in MODELS:
                if r["c"]>1:
                    self.assertAlmostEqual(sum(r["moves"][tag].values()),1.)
        g=[score(d,k,p,y[d][k]) for k,p in z[d].items()]
        stats=measure(g)
        self.assertEqual(stats["start"]["clear"]["model"][0],5)
        self.assertEqual(stats["n"],2)

if __name__=="__main__":
    unittest.main()
