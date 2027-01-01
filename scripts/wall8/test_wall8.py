import unittest
from copy import deepcopy
from datetime import datetime
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import live_wall8 as w
from x20_turn_test import example
from x20_five_starters import SPACES

def example_grid(cut,excluded):
    pages={}
    for market,space in SPACES.items():
        odds={t:None if excluded in t else 1+(i%13) for i,t in enumerate(sorted(space))}
        pages[market]=dict(page=market,source=f"https://www.boatrace.jp/owpc/pc/race/{market}?hd={cut:%Y%m%d}&jcd=01&rno=1",
            status="partial",deadline=cut.isoformat(),fetched_at=(cut-w.timedelta(minutes=15)).isoformat(),
            publisher_at=(cut-w.timedelta(minutes=16)).isoformat(),expected_quotes=len(odds),
            valid_quotes=sum(v is not None for v in odds.values()),odds=odds)
    return dict(slot=15,deadline=cut.isoformat(),pages=pages)

class TestWall(unittest.TestCase):
    def test_attack(self):
        d=w.START
        engine=w.Engine()
        engine.day=d
        k="01-01"
        cut=w.cut_for(d,{"deadline_jst":"10:00"})
        t=cut.timestamp()
        for no_info in [False,True]:
            x,y=example()
            if no_info:
                x.update(ex=None,entry=None,st={})
            x.update(cut=t,at=t-480,provenance={"book":[t-910,t-912]})
            expected,_=engine.predict(d,k,x)
            original=engine.wall
            with patch.object(w,"capture",return_value=x),patch.object(w.time,"time",return_value=t-280):
                z=w.lock(d,k,cut,{}, {},t-280,engine,"id")
            self.assertIs(engine.wall,original)
            self.assertEqual({key:z[key] for key in expected},expected)
            a=z["attack"]
            self.assertEqual(a["paths"][0],[a["boat"],a["move"],a["prob"]])
            self.assertEqual({r[1] for r in a["paths"]},{"差し","まくり","まくり差し"})
            self.assertEqual(next(r for r in a["paths"] if r[1]=="まくり"),[z["best"],"まくり",z["sweep"]])
            self.assertNotEqual(a["boat"],z["inside"])
            self.assertNotEqual(a["boat"],a["follow"])
            self.assertNotIn("attackMatch",z)
            win=a["boat"]+"".join(i for i in "123456" if i!=a["boat"])[:2]
            samples=[]
            for style,actual,refund in [(a["move"],win,""),("抜き",win,""),
                                        (a["move"],win[::-1],""),(a["move"],win,"6"),("",win,"")]:
                copy=deepcopy(z)
                with patch.object(w,"outcome",return_value=dict(y,w=actual,known=t+55,style=style,refund=refund)):
                    w.grade(copy,d,k,cut,{},t+88)
                samples.append(copy)
            self.assertEqual([q.get("attackMatch") for q in samples],[True,False,False,None,None])
            m=w.metrics([(str(i),q) for i,q in enumerate(samples+[z])])
            self.assertEqual([m["attackHits"],m["attackGraded"],m["graded"]],[1,3,5])

    def test_scenario(self):
        d,k=w.START,"05-01"
        cut=w.cut_for(d,{"deadline_jst":"10:00"})
        t=cut.timestamp()
        model=w.Engine()
        model.day=d
        x,y=example()
        x.update(cut=t,at=t-480,provenance={"entry":[t-800,t-805]})
        with patch.object(w,"capture",return_value=x),patch.object(w.time,"time",return_value=t-320):
            record=w.lock(d,k,cut,{}, {},t-320,model,"id")
        plan=record["scenario"]
        self.assertEqual(plan["ranked"][0],record["attack"]["paths"][0])
        self.assertEqual(len({(a,m) for a,m,p in plan["ranked"]}),3)
        self.assertEqual(plan["move"],"逃げ")
        self.assertNotIn("scenarioMatch",record)
        def settle(boat,move,legacy=False):
            copy=deepcopy(record)
            if legacy:copy.pop("scenario")
            win=boat+"".join(b for b in "123456" if b!=boat)[:2]
            with patch.object(w,"outcome",return_value=dict(y,w=win,known=t+5,style=move)):
                w.grade(copy,d,k,cut,{},t+10)
            return copy
        rows=[settle(record["inside"],"逃げ"),settle(record["inside"],"抜き")]
        rows.extend(settle(a,m) for a,m,p in plan["ranked"])
        rows.append(settle(record["inside"],"逃げ",True))
        self.assertEqual([z.get("scenarioMatch") for z in rows],[True,False,False,False,False,None])
        self.assertEqual([z.get("attackRank") for z in rows],[0,0,1,2,3,None])
        totals=w.metrics(list(enumerate(rows+[record])),cancelled=[3])
        self.assertEqual([totals[h] for h in ("scenarioGraded","scenarioHits","rankedHits","attackGraded","attackHits")],[4,1,2,5,1])
        self.assertEqual(totals["rankedHitR"],[2,4])
        _,_,f,dist=w.observe(model,d,k,x)
        for a,r in f['rows'].items():r['win']=.95 if a=='3' else .01
        a,_=w.rank_attack(f,dist,model.past,"05")
        trial=w.scenario(f,a)
        self.assertEqual([trial["boat"],trial["move"],trial["prob"]],a["paths"][0])
        self.assertEqual(w.judge(trial,'312',a['move']),(True,1))

    def test_main_runner(self):
        d,k=w.START,"05-01"
        cut=w.cut_for(d,{"deadline_jst":"10:00"})
        t=cut.timestamp()
        model=w.Engine()
        model.day=d
        x,y=example()
        x.update(cut=t,at=t-480,provenance={"entry":[t-800,t-805]})
        with patch.object(w,"capture",return_value=x),patch.object(w.time,"time",return_value=t-320):
            record=w.lock(d,k,cut,{}, {},t-320,model,"id")
        self.assertNotIn("runnerMatch",record)
        self.assertEqual(w.runner({"boat":"1","move":"逃げ"},{},{"123":.36,"132":.29,"134":.26})["boat"],"3")
        a=record["attack"]
        self.assertEqual(w.runner(a,a,{})["boat"],a["follow"])
        s=record["scenario"]
        pair=s["boat"]+record["mainRunner"]["boat"]
        win=pair+next(b for b in "123456" if b not in pair)
        group=[]
        for actual,style,refund in [(win,s["move"],""),(win,"抜き",""),(win[0]+win[2]+win[1],s["move"],""),(win,s["move"],"6")]:
            z=deepcopy(record)
            with patch.object(w,"outcome",return_value=dict(y,w=actual,style=style,known=t+5,refund=refund)):
                w.grade(z,d,k,cut,{},t+20)
            group.append(z)
        self.assertEqual([z.get("runnerMatch") for z in group],[True,False,False,None])
        self.assertEqual([z.get("scenarioMatch") for z in group],[True,False,True,None])
        older=deepcopy(group[0])
        older.pop("mainRunner")
        older.pop("runnerMatch")
        wrong=dict(group[0],runnerMatch=False)
        m=w.metrics(list(enumerate(group+[record,older,wrong])))
        self.assertEqual((m["runnerHits"],m["runnerGraded"],m["runnerHitR"]),(1,3,[0]))
        self.assertEqual(m["scenarioGraded"],5)
        self.assertEqual(w.metrics(list(enumerate(group)),{0})["runnerHits"],0)

    def test_five(self):
        d=w.START
        k="01-01"
        r={"deadline_jst":"10:00"}
        cut=w.cut_for(d,r)
        t=cut.timestamp()
        rel=f"live/{d}/timed/{k}/1000-15.json"
        for lane in "123456":
            grid=example_grid(cut,lane)
            with patch.object(w,"read",return_value=grid),patch.object(w.time,"time",return_value=t-480),patch.object(w,"capture",side_effect=AssertionError("wrong route")):
                z=w.lock(d,k,cut,{k:r},{rel:t-810},t-480,None,"signature")
                self.assertTrue(w.valid(z))
                self.assertEqual(z["excluded"],lane)
                self.assertEqual(z["m"],8)
                self.assertEqual(z["p"],sorted(z["p"],key=lambda key:(z["odds"][key],key)))
                self.assertTrue(all(lane not in key for key in z["p"]))
                self.assertFalse(w.valid(dict(z,excluded=z["p"][0][0])))
                self.assertIsNone(w.lock(d,k,cut,{k:r},{rel:t-810},t-120,None,"signature"))
        self.assertEqual(w.five_market(grid,k,cut,t-315,t-300)["m"],5)
        for saved in (0,t-299,t-950):
            self.assertIsNone(w.five_market(grid,k,cut,saved,t-300))
        for market,field,val in (("odds3f","closing",True),("odds3t","valid_quotes",59),
                                 ("odds3t","source","other"),("odds3t","publisher_at",cut.isoformat())):
            bad=deepcopy(grid)
            bad["pages"][market][field]=val
            self.assertIsNone(w.five_market(bad,k,cut,t-810,t-480))
        bad=deepcopy(grid)
        bad["pages"]["odds3f"]=example_grid(cut,"3")["pages"]["odds3f"]
        self.assertIsNone(w.five_market(bad,k,cut,t-810,t-480))
        pair=deepcopy(grid)
        pair["pages"]["odds2tf"]["odds"]["1-6"]=1.2
        self.assertIsNone(w.five_market(pair,k,cut,t-810,t-480))
        del pair["pages"]["odds2tf"]
        self.assertEqual(w.five_market(pair,k,cut,t-810,t-480)["excluded"],"6")
        del pair["pages"]["odds3f"]
        self.assertIsNone(w.five_market(pair,k,cut,t-810,t-480))
        bad=deepcopy(grid)
        book=bad["pages"]["odds3t"]["odds"]
        book["1-2-6"],book["1-2-3"]=book["1-2-3"],None
        self.assertIsNone(w.five_market(bad,k,cut,t-810,t-480))

    def test_cancellations(self):
        d=w.START
        t=w.dawn(d)+600*60
        sch={k:{"deadline_jst":"10:00"} for k in ["09-01","10-04","21-08","21-09"]}
        sch["21-09"]["deadline_jst"]="09:00"
        engine=w.Engine()
        engine.day=d
        x,_=example()
        x.update(cut=t,at=t-480,provenance={"ex":[t-540,t-540]})
        with TemporaryDirectory() as temp,patch.object(w,"PUBLISH",Path(temp)),patch.object(w,"LIVE",Path(temp)),patch.object(w,"capture",side_effect=[x,{"missing":"no_verified_input"}]),patch.object(w.time,"time",return_value=t-480) as clock:
            results=Path(temp)/"live"/d/"results"
            results.mkdir(parents=True)
            root=Path(temp)/d/"wall8.json"
            (results/"09-01.json").write_text('{"status":"cancelled"}')
            w.sync(d,sch,{},engine,"id")
            initial=w.read(root)
            self.assertEqual(list(initial["races"]),["10-04"])
            self.assertEqual(initial["total"]["pending"],1)
            (results/"10-04.json").write_text('{"status":"cancelled"}')
            clock.return_value=t+60
            w.sync(d,sch,{},engine,"id")
            final=w.read(root)
            self.assertEqual(initial["races"],final["races"])
            self.assertEqual(final["cancelled"],["09-01","10-04"])
            self.assertEqual(final["unsaved"],["21-08"])
            self.assertEqual(final["total"]["pending"],0)
            self.assertEqual(final["total"]["stake"],0)
            self.assertEqual(final["venues"]["10"]["saved"],0)
            self.assertEqual(final["venues"]["21"]["unsaved"],1)

    def test_publication(self):
        d=w.START
        k="01-01"
        t=w.dawn(d)+600*60
        sch={k:{"deadline_jst":"10:00"},"02-02":{"deadline_jst":"10:00"}}
        engine=w.Engine()
        engine.day=d
        x,y=example()
        x.update(cut=t,at=t-480,provenance={"ex":[t-540,t-540]})
        with TemporaryDirectory() as temp,patch.object(w,"PUBLISH",Path(temp)),patch.object(w,"capture",return_value=x) as capture,patch.object(w.time,"time",return_value=t-480) as clock:
            root=Path(temp)/d/"wall8.json"
            clock.return_value=t-481
            w.sync(d,sch,{},engine,"id")
            self.assertFalse(w.read(root)["races"])
            clock.return_value=t-480
            w.sync(d,sch,{},engine,"id")
            z=w.read(root)["races"][k]
            self.assertTrue(w.valid(z))
            self.assertEqual(len(z["p"]),8)
            self.assertEqual(w.read(root)["venues"]["01"]["pending"],1)
            clock.return_value=t-300
            w.sync(d,sch,{},engine,"id")
            self.assertEqual(z,w.read(root)["races"][k])
            clock.return_value=t-120
            self.assertIsNone(w.lock(d,k,w.cut_for(d,sch[k]),sch,{},t-120,engine,"id"))
            cap=dict(x,entry=None)
            capture.return_value=cap
            clock.return_value=t-320
            self.assertIsNone(w.lock(d,k,w.cut_for(d,sch[k]),sch,{},clock.return_value,engine,"id"))
            clock.return_value=t-299
            self.assertIsNotNone(w.lock(d,k,w.cut_for(d,sch[k]),sch,{},clock.return_value,engine,"id"))
            y.update(known=t+100,pay=3170,w=z["p"][0])
            clock.return_value=t+150
            with patch.object(w,"outcome",return_value=y):
                w.sync(d,sch,{},engine,"id")
                batch=w.read(root)
                self.assertEqual(batch["total"]["hits"],2)
                self.assertEqual(batch["total"]["stake"],1600)
                self.assertEqual(batch["venues"]["01"]["paid"],3170)
                self.assertEqual(batch["venues"]["01"]["hitR"],[k])
                self.assertEqual(batch["races"][k]["p"],z["p"])
                y["pay"]=9990
                w.sync(d,sch,{},engine,"id")
                self.assertEqual(batch,w.read(root))
            with patch.object(w,"outcome",return_value=dict(y,w="654",refund="1")):
                z["p"]=["123","124","125","126","132","134","135","136"]
                w.grade(z,d,k,w.cut_for(d,sch[k]),{},t+160)
                self.assertEqual(z["result"],[0,800,800])
                self.assertEqual(z["refund"],800)
            engine.save(Path(temp)/"model.gz")
            other=w.Engine.read(Path(temp)/"model.gz")
            self.assertEqual(other.predict(d,k,x)[0],engine.predict(d,k,x)[0])

if __name__=="__main__":
    unittest.main()
