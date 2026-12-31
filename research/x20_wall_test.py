import unittest
from copy import deepcopy
from x20_article_test import examples
from x20_wall_model import freeze,flags,M,MODELS
from x20_wall_read import measure,score

class WallTest(unittest.TestCase):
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
