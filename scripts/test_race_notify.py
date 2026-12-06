import json, os, sys, tempfile, unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from race_notify import Notifier, eligible, JST, send_ntfy

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "2026-12-06"
        self.key = "12-09"
        self.row = {"status": "scheduled", "deadline_jst": "15:32"}
        self.now = datetime(2026,12,6,15,24,35,tzinfo=JST)
        self.path = self.root / "prediction_timed" / self.key / "formal-1532.json"
        self.path.parent.mkdir(parents=True)
        self.data = {"venue":12,"race":9,"cutoff":"2026-12-06T15:32:00+09:00",
                     "calculated_at":"2026-12-06T15:24:33+09:00","source_odds":"2026-12-06T15:24:22+09:00",
                     "quality":"formal","source_slot":8,"model":"v0.3",
                     "display":{"decision":"buy","combination":"1-3-5","observed_odds":5.8,"expected_return":1.125}}
        self.write()
    def tearDown(self):
        self.tmp.cleanup()
    def write(self):
        self.path.write_text(json.dumps(self.data))
    def test_valid_and_expired(self):
        self.assertIsNotNone(eligible(self.root,self.key,self.row,self.now))
        self.assertIsNone(eligible(self.root,self.key,self.row,self.now+timedelta(minutes=8)))
        self.assertIsNone(eligible(self.root,self.key,self.row,self.now+timedelta(minutes=2)))
    def test_skip_and_reference_and_late(self):
        self.data["display"]["decision"]="skip"; self.write()
        self.assertIsNone(eligible(self.root,self.key,self.row,self.now))
        self.data["display"]["decision"]="buy"; self.data["quality"]="reference"; self.write()
        self.assertIsNone(eligible(self.root,self.key,self.row,self.now))
        self.data["quality"]="formal"; self.data["source_slot"]=15; self.write()
        self.assertIsNone(eligible(self.root,self.key,self.row,self.now))
    def test_dedup_and_restart(self):
        sent=[]
        with patch.dict(os.environ,{"BOATRACE_PUSH_URL":"https://example.invalid/topic","BOATRACE_PUSH_TOKEN":"test"}):
            for _ in range(2):
                n=Notifier(self.root, sender=lambda *args:sent.append(args), clock=lambda:self.now)
                n.consider(self.key,self.row); n.consider(self.key,self.row); n.close()
        self.assertEqual(len(sent),1)
        journal=json.loads((self.root/"notification_events"/(self.key+".json")).read_text())
        self.assertEqual(journal["status"],"accepted_by_push_service")
        self.assertNotIn("example.invalid",json.dumps(journal))
    def test_notification_opens_official_page_only_on_tap(self):
        event = eligible(self.root, self.key, self.row, self.now)
        with patch("race_notify.urlopen") as call:
            call.return_value.__enter__.return_value.status = 200
            send_ntfy("https://example.invalid/topic", "test", event)
            req = call.call_args.args[0]
            self.assertEqual(req.full_url, "https://example.invalid/topic")
            self.assertEqual(req.get_header("Click"), "https://spweb.brtb.jp/")
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(call.call_count, 1)
    def test_no_config(self):
        with patch.dict(os.environ,{"BOATRACE_PUSH_URL":""}):
            n=Notifier(self.root, sender=lambda *args:self.fail("unexpected network"), clock=lambda:self.now)
            n.consider(self.key,self.row); n.close()
        journal=json.loads((self.root/"notification_events"/(self.key+".json")).read_text())
        self.assertEqual(journal["status"],"not_configured")
    def test_ambiguous_delivery_not_retried(self):
        calls=[]
        def fail(*args):
            calls.append(1); raise TimeoutError
        with patch.dict(os.environ,{"BOATRACE_PUSH_URL":"https://example.invalid/topic"}):
            for _ in range(2):
                n=Notifier(self.root,sender=fail,clock=lambda:self.now)
                n.consider(self.key,self.row); n.close()
        self.assertEqual(len(calls),1)
if __name__ == "__main__":
    unittest.main()
