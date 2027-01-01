import unittest
from datetime import datetime
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import live_wall8 as w
from x20_turn_test import example

class TestWall(unittest.TestCase):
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
