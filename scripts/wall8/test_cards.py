import unittest
import tempfile
from pathlib import Path
from datetime import datetime
from copy import deepcopy
from x20_card_restore import candidate,restore
from x20_scene_source import encode
from unittest.mock import patch
from x20_turn_test import example
import live_wall8 as w

D='2027-01-01'
K='16-09'
C=datetime.fromisoformat(D+'T14:46:00+09:00')
T=C.timestamp()
R=dict(venue=16,race=9,deadline_jst='14:46',deadline_status='official_index',deadline_observed_at=D+'T13:33:55+09:00')
P=dict(page='racelist',source='https://www.boatrace.jp/owpc/pc/race/racelist?hd=20270101&jcd=16&rno=9',
       status='saved',deadline=D+'T14:45:00+09:00',fetched_at=D+'T03:30:21+09:00',
       tables=[[[str(i),'',f'{4200+i} / A2','F0 L0 '+st,'5.6 40 50','4.1 33 42','22 46.0 53.0']
               for i,st in enumerate(['0.18','0.21','0.14','0.16','0.17','-'],1)]])
class Cards(unittest.TestCase):
    def test_live(self):
        model=w.Engine()
        model.day=D
        x,_=example()
        x.update(entry=None,at=T-480,cut=T,
                 provenance={'ex':[T-550,T-590]})
        base=model.predict(D,K,x)[0]
        rel=f'live/{D}/morning_entries/{K}.json'
        with tempfile.TemporaryDirectory() as tmp,patch.object(w,'LIVE',Path(tmp)),patch.object(w,'capture',return_value=x),patch.object(w.time,'time',return_value=T-455):
            file=Path(tmp)/rel
            file.parent.mkdir(parents=True)
            file.write_bytes(encode(P))
            z=w.lock(D,K,C,{K:R},{rel:T-820},T-455,model,'test')
            self.assertEqual(z['cardSource']['st'],{'6':.17})
            self.assertTrue(z['card'] and z['cardSource']['revised'])
            for key in ['hash','p','odds','ranks','pair','extra','line','book']:
                self.assertEqual(z[key],base[key])
            self.assertNotEqual(z['hash'],z['readingHash'])
            self.assertEqual(w.metrics([(K,z)])['cardRecovered'],1)
            self.assertIsNone(w.lock(D,K,C,{K:R},{rel:T-455},T-455,model,'test'))
            self.assertIsNone(w.lock(D,K,C,{K:R},{rel:T-820},T-120,model,'test'))

    def test_one(self):
        _,_,a,info=candidate(P,T-600,D,K,C,R,T-480)
        self.assertTrue(info['revised'])
        self.assertEqual(info['st'],{'6':.17})
        self.assertEqual([v[3] for v in a.values()],[.18,.21,.14,.16,.17,.17])
        self.assertEqual(a['6'][0],'4206')
        _,_,_,info=candidate(dict(P,deadline=C.isoformat()),T-600,D,K,C,R,T-480)
        self.assertFalse(info['revised'])
    def test_reject(self):
        for page in [dict(P,source=P['source']+'0'),dict(P,closing=True),dict(P,status='partial'),
                     dict(P,fetched_at=D+'T14:40:00+09:00'),dict(P,deadline='2026-12-31T14:45:00+09:00')]:
            self.assertFalse(candidate(page,T-600,D,K,C,R,T-480))
        for r in [dict(R,venue=15),dict(R,race=8),dict(R,deadline_status='provisional'),
                  dict(R,deadline_observed_at=D+'T14:39:00+09:00')]:
            self.assertFalse(candidate(P,T-600,D,K,C,r,T-480))
        for field,val in [(3,'F0 L0 bad'),(2,'4201 / A1'),(0,'3')]:
            p=deepcopy(P)
            p['tables'][0][-1][field]=val
            self.assertFalse(candidate(p,T-600,D,K,C,R,T-480))
        self.assertFalse(candidate(P,T-459,D,K,C,R,T-480))
    def test_restore(self):
        rel=f'live/{D}/morning_entries/{K}.json'
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/rel).parent.mkdir(parents=True)
            (base/rel).write_bytes(encode(P))
            x=dict(entry=None,at=T-480,ex={'1':[700,1]},book={'123':11},provenance={'ex':[T-500,T-505]})
            stamps={rel:T-800}
            v=restore(x,D,K,C,R,stamps,base)
            self.assertEqual(x['book'],v['book'])
            self.assertEqual(x['ex'],v['ex'])
            self.assertIsNone(x['entry'])
            self.assertEqual(len(v['entry']),6)
            self.assertIs(v,restore(v,D,K,C,R,stamps,base))
            self.assertIs(x,restore(x,D,K,C,R,{},base))
if __name__=='__main__':unittest.main()
