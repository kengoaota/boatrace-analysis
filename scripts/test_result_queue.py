from datetime import date,datetime
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from result_queue import priority,result_delay,unresolved

class TestResults(unittest.TestCase):
    def test_priority(self):
        now=datetime(2027,1,1,12,30)
        items=[('A',dict(deadline_jst='12:15',status='scheduled')),
               ('B',dict(deadline_jst='12:20',status='result_posted')),
               ('C',dict(deadline_jst='12:01',status='scheduled')),
               ('D',dict(deadline_jst='12:19',result_posted=True))]
        order=sorted(items,key=lambda i:priority(i,now,now.date(),
                         lambda d,t:datetime.fromisoformat(d.isoformat()+'T'+t)))
        self.assertEqual([k for k,r in order],['C','D','B','A'])
    def test_transient(self):
        error='ValueError: official detail does not yet show a confirmed result'
        self.assertEqual(result_delay(dict(status='result_posted'),error),30)
        self.assertEqual(result_delay(dict(status='scheduled'),error),60)
        self.assertEqual(result_delay(dict(result_posted=True),'HTTPError: 403'),60)
    def test_closed(self):
        a,b,c=[str(v) for v in (('result','01-01'),('result','01-02'),('entry','01-03'))]
        self.assertEqual(unresolved({a:1,b:2,c:3},[('01-02',{})]),{b:2,c:3})
if __name__=='__main__':unittest.main()
