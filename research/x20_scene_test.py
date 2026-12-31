import unittest
from copy import deepcopy
from x20_scene_focus import predict as alternatives, settle_all, matched, SIX
from x20_scene_rules import ORDERS
from datetime import datetime
from x20_scene_source import forecast, weather_at
from x20_scene_rules import xplus, predict, History, LANES
from x20_scene_study import freeze, score, stats, diagnostics, Evidence


def obs():
    return dict(m=8, at=2000000000, x_commit=1999999999, prob=[1/120]*120, book={},
                entry={s:[str(4000+int(s)), "A2", 0, .16, 5.8, 6, 34] for s in LANES},
                ex={s:[680, int(s), "0.0"] for s in LANES}, weather=[2, 1])


def run(a, h=None, v="02"):
    return predict("2026-12-30", v, a, h or History())


class Test(unittest.TestCase):
    def test_ticket_identity(self):
        a = obs()
        a["ex"]["6"][2] = "-0.5"
        p = run(a)
        first = deepcopy(p)
        row = alternatives(p,a)
        self.assertEqual(row["ctrl"],"tilt_fast")
        self.assertEqual(first,p)
        self.assertEqual(set(row["cmp"]["full"][1]),set(SIX))
        self.assertEqual(row["cmp"]["mix"][0],row["cmp"]["mix"][1])
        self.assertEqual(row["cmp"]["market2"][0],row["cmp"]["market2"][1])
        self.assertEqual(row["cmp"]["one"][0][:7],row["cmp"]["one"][1][:7])
        self.assertEqual(set(row["cmp"]["head1"][1]+row["cmp"]["head2"][1]),set(SIX))
        for m in ("one","two","split","market","mix","mix_plus"):
            self.assertEqual(len(set(row["cmp"][m][1])),8)

    def test_attack_partition_and_refunds(self):
        a = obs()
        a["book"] = {t:100. for t in ORDERS}
        a["book"]["451"] = 10.
        a["ex"]["4"][0] = 665
        h = History()
        for s in "34":
            h.player["400"+s,int(s)].update(n=3, rank=6 if s=="4" else 12)
        q = alternatives(run(a,h),a)
        self.assertEqual(q["cmp"]["market"][1][0],"451")
        self.assertEqual(q["cmp"]["mix"][1][0],"451")
        self.assertEqual(q["cmp"]["mix2"][1][0],"45")
        self.assertEqual(q["rule"],"st_attack")
        locked = {"2026-12-30":{"02-01":q,"02-02":q}}
        result = dict(w="451", pay=9100, pay2=2200, refund="6")
        g = settle_all(locked,{"2026-12-30":{"02-01":result,"02-02":{"missing":"no_result"}}})
        self.assertEqual(len(g),1)
        z = g[0]["plans"]
        self.assertEqual(z["escape"][3],0)
        self.assertEqual(z["attack"][3],9100)
        self.assertEqual(z["full"][4],400)

    def test_matched_control(self):
        r = dict(rule="tilt6",venue="04",rank6=1,mass=.12,ctrl="tilt_fast",
                 day="2026-12-20",key="04-01")
        donor = dict(r,key="04-02",ctrl="other_fast")
        self.assertFalse(matched([r,dict(donor,venue="01")]))
        self.assertFalse(matched([r,dict(donor,rank6=2)]))
        self.assertFalse(matched([r,dict(donor,mass=.16)]))
        self.assertEqual(len(matched([r,dict(r,key="04-03"),donor])),1)

    def test_evidence(self):
        ev = Evidence()
        plans = [["12"],["21"]]
        for i in range(30):
            ev.add(str(i%5),str(i%3),dict(w="214",pay2=200,refund=""),plans)
        self.assertTrue(ev.decision()["use"])
        ev.add("6","2",dict(w="124",pay2=6000,refund=""),plans)
        self.assertFalse(ev.decision()["use"])
        single = Evidence()
        for i in range(30):
            single.add(str(i%5),str(i%3),dict(w="214" if not i else "413",pay2=10000,refund=""),plans)
        self.assertFalse(single.decision()["use"])

    def test_race_weather(self):
        info = dict(weather_source_label="水面気象情報 5R時点", weather=dict(wind_m_s=2,wave_cm=5))
        p = dict(fetched_at="2026-12-29T13:22:08+09:00", preview=info)
        sched = {"03-05":dict(deadline_jst="12:43",deadline_observed_at="2026-12-29T12:25:50+09:00")}
        def query(k):
            return weather_at(p,"2026-12-29",k,sched)
        self.assertEqual(query("03-07")[0],[2,5])
        self.assertFalse(query("03-05"))
        self.assertFalse(query("01-07"))
        sched["03-05"]["deadline_jst"] = "12:10"
        self.assertFalse(query("03-07"))
        sched["03-05"]["deadline_jst"] = "13:30"
        self.assertFalse(query("03-07"))

    def test_x(self):
        self.assertEqual(len(set(xplus("4"))), 16)
        self.assertEqual({x[:2] for x in xplus("4")}, {"14","15","41","45"})
        self.assertIn("451", xplus("4"))
        with self.assertRaises(ValueError):
            xplus("6")

    def test_windows(self):
        c = datetime.fromisoformat("2026-12-30T11:30:00+09:00")
        x = dict(status="saved", cutoff=c.isoformat(), calculated_at="2026-12-30T11:15:00+09:00",
                 probabilities=obs()["prob"], key="01-01")
        def test(sec):
            return forecast(x, x["key"], c, c.timestamp()-sec)
        self.assertEqual(test(480)[0], 8)
        self.assertEqual(test(479)[0], 5)
        self.assertFalse(test(299))
        x["retrospective"] = True
        self.assertFalse(test(500))

    def test_eligibility(self):
        a = obs()
        a["ex"]["6"][2] = "-0.5"
        self.assertEqual(run(a)["rule"], "tilt6")
        a["weather"] = None
        p = run(a)
        self.assertEqual((p["rule"],p["dry_rule"]), ("no_weather","tilt6"))
        self.assertEqual(p["plans"]["E"][0], p["plans"]["E"][1])
        a["weather"] = [5, 0]
        self.assertEqual(run(a)["rule"], "rough_water")
        a["ex"]["1"][1], a["ex"]["2"][1] = 2, 1
        self.assertEqual(run(a)["rule"], "moved")

    def test_profiles(self):
        a, h = obs(), History()
        a["ex"]["4"][0] = 665
        a["entry"]["4"][3] = .14
        for s in "34":
            h.player["400"+s,int(s)].update(n=3, rank=6 if s=="4" else 12)
        self.assertEqual(run(a,h)["rule"], "st_attack")
        h.player["4004",4]["まくり"] = 1
        p = run(a,h)
        self.assertEqual(p["rule"],"sweep45")
        self.assertEqual(len(p["plans"]["sweep45"][1]),8)
        h.recent["4004","02"] = [("2026-12-25",2),("2026-12-26",3)]
        self.assertEqual(run(a,h)["rule"], "xplus_short")

    def test_venue(self):
        a = obs()
        a["entry"]["1"][4:7] = [6.5,6,35]
        self.assertEqual(run(a,v="24")["rule"],"inside")
        self.assertEqual(run(a,v="02")["rule"],"neutral")

    def test_settlement_isolation(self):
        y = dict(w="456", refund="1", pay=20000, pay2=5000, known=2000000000, racers={})
        data = {"2026-12-30":{"01-01":[obs(),y],"01-02":[obs(),{"missing":"cancelled"}]}}
        p, outcomes, _, _ = freeze(data)
        rows = score(p,outcomes)
        self.assertEqual(len(rows),1)
        self.assertEqual(stats(rows,"E")["ref"]["hits"],0)
        self.assertEqual(stats(rows,"E")["ref"]["refunds"],500)
        y["w"] = "234"
        self.assertEqual(p,freeze(data)[0])

    def test_event_is_not_ticket_hit(self):
        base = dict(rule="sweep2", dry="sweep2", win="234", style="まくり")
        g = [base,dict(base,style="差し"),dict(base,rule="neutral"),dict(base,style="")]
        self.assertEqual(diagnostics(g)["sweep2"],dict(calls=2, hit=1, events=2, evaluated=3, head=2))


if __name__ == "__main__":
    unittest.main()
