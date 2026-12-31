import unittest
from copy import deepcopy
from x20_runner_test import fixture
from x20_article_rules import Past,signs,freeze,pick,tilt,splice,TRI,PAIR
from x20_article_study import outcome,summary
from x20_turn_model import M,S,Z
from x20_article_select import choose
from x20_article_check import prepare,match

def examples():
    inputs,y=fixture()
    for day in inputs.values():
        for r in day.values():
            r.update(ref=r["base"],dist=r["plain"])
    return inputs,y

class Test(unittest.TestCase):
    def test_entry(self):
        inputs,y=examples()
        d=min(inputs)
        r=inputs[d]["01-01"]
        self.assertEqual(r["p"]["line"],"132456")
        r["x"]["ex"]["3"][0]=675
        h=Past()
        card=r["x"]["entry"]
        for boat,c,rank in [("1",1,7),("3",2,6)]:
            h.st[card[boat][0],c].update(n=2,total=rank)
        z=signs(d,"01",r,h)[0]
        self.assertEqual((z["boat"],z["out"],z["lead"]),("3","2",.5))
        self.assertTrue(z["alert"])
        self.assertFalse(z["fast"])
        r["x"]["ex"]["3"][0]=670
        t=pick(d,"01",r,h)
        self.assertTrue(t["a15"])
        self.assertFalse(t["two"])
        self.assertEqual(t["axis"]["move"],M)
        self.assertTrue(any(u[:2]=="32" for u in t["picks"]["split"]))
        r["x"]["ex"]["6"][2]="−0.5"
        self.assertTrue(tilt(r["x"]))

    def test_4_and_2(self):
        inputs,y=examples()
        d=min(inputs)
        h=Past()
        r=inputs[d]["01-01"]
        r["p"]["line"]="123456"
        for i,b in enumerate("123456",1):
            r["x"]["ex"][b][1]=i
        r["x"]["ex"]["4"][0]=667
        r["x"]["ex"]["2"][0]=667
        t=pick(d,"01",r,h)
        self.assertTrue(t["four"] and t["two"])
        self.assertEqual(set(t["picks"]["four"]),{k for k in r["dist"] if k[0]=="4" and "5" in k[1:]})
        self.assertTrue(set(("23","24","25","26"))<=set(t["picks"]["two2"]))
        choose(t,r)
        z=t["picks"]
        self.assertEqual(z["base2"][:3],z["keep2"][:3])
        self.assertLessEqual(len(set(z["keep2"])-set(z["base2"])),2)
        self.assertEqual(len(set(t["sixteen"][1])),16)
        self.assertTrue(all(k[0] in ("1",t["x"]) and k[1] in ("1",t["x"],t["o"]) for k in t["sixteen"][1]))
        t["weather"]=False
        choose(t,r)
        self.assertEqual(z["branch"],z["base"])
        self.assertEqual(z["branch2"],z["base2"])

    def test_dates(self):
        inputs,y=examples()
        d,e,f=sorted(inputs)
        base,a=freeze(inputs,y)
        self.assertEqual([a[t]["history"] for t in (d,e,f)],[0,0,1])
        later=deepcopy(y)
        later[d]["01-01"].update(w="132",pay=23600,style=M)
        other,_=freeze(inputs,later)
        for day in (d,e):
            for k in base[day]:
                choose(base[day][k],inputs[day][k])
                choose(other[day][k],inputs[day][k])
                prepare(base[day][k],inputs[day][k])
                prepare(other[day][k],inputs[day][k])
        self.assertEqual([base[d],base[e]],[other[d],other[e]])
        for name in TRI+PAIR:
            ref="base" if name in TRI else "base2"
            self.assertEqual(base[e]["01-01"]["picks"][name],base[e]["01-01"]["picks"][ref])
        g=[outcome(d,k,y[d][k],p) for k,p in base[d].items()]
        z=summary(g)
        for m in TRI+PAIR:
            self.assertEqual(z[m]["cost"],2*(800 if m in TRI else 500))

    def test_matching(self):
        a=dict(case=True,c=3,escape=.5)
        b=dict(case=False,c=3,escape=.6)
        p={("d","01-01"):a,("d","01-02"):b,("d","01-03"):dict(a,escape=.35),
           ("d","01-04"):dict(b,c=4,escape=.5),("d","02-05"):dict(b,escape=.5)}
        self.assertEqual(match(p),[[("d","01-01"),("d","01-02")]])
        p["e","01-01"]=dict(a,escape=.56)
        self.assertEqual(match(p),[[("e","01-01"),("d","01-02")]])

if __name__=="__main__":
    unittest.main()
