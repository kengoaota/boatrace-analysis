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
    def test_price_check(self):
        from x20_net_quotes import reference,TRIPLES
        model=w.Engine()
        model.day=D
        x,_=example()
        x.update(at=T-480,cut=T,provenance={'ex':[T-550,T-590]})
        def page(slot):
            plan=C-w.timedelta(minutes=slot)
            planned=plan.isoformat()
            odds={"-".join(t):7.9 for t in TRIPLES}
            data=dict(page='odds3t',source='https://www.boatrace.jp/owpc/pc/race/odds3t?hd=20270101&jcd=16&rno=9',
                      status='saved',deadline=C.isoformat(),planned_at=planned,expected_quotes=120,
                      matrix_complete=True,valid_quotes=120,odds=odds,publisher_at=planned,
                      fetched_at=(plan+w.timedelta(seconds=10)).isoformat())
            return dict(slot=slot,deadline=C.isoformat(),planned_at=planned,pages={'odds3t':data})
        a=page(9)
        at=C-w.timedelta(minutes=8)
        test=lambda doc,stamp=T-480:reference(doc,K,C,at,stamp,9)
        self.assertTrue(test(a))
        self.assertFalse(test(a,T-479))
        self.assertFalse(test(a,T-531))
        bad=[dict(source='wrong'),dict(closing=True),dict(publisher_at=C.isoformat()),
             dict(status='partial'),dict(odds={}),dict(valid_quotes=119),dict(matrix_complete=False),
             dict(deadline=''),dict(odds={**a['pages']['odds3t']['odds'],'1-2-3':-10})]
        for change in bad:
            b=deepcopy(a)
            b['pages']['odds3t'].update(change)
            self.assertFalse(test(b))
        for bad_value in (0,.9,True,'7.9',float('nan'),float('inf')):
            b=deepcopy(a)
            b['pages']['odds3t']['odds']['1-2-3']=bad_value
            self.assertFalse(test(b))
        with tempfile.TemporaryDirectory() as tmp,patch.object(w,'LIVE',Path(tmp)),patch.object(w,'capture',return_value=x),patch.object(w.time,'time',return_value=T-455):
            stamps={}
            before=w.lock(D,K,C,{},stamps,T-455,model,'id')
            for slot in (9,8):
                rel=f'live/{D}/timed/{K}/1446-{slot:02d}.json'
                path=Path(tmp)/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(encode(page(slot)))
                stamps[rel]=T-slot*60+30
            label=w.lock(D,K,C,{},stamps,T-455,model,'id')
            price=label.pop('priceCheck')
            self.assertEqual(label,before)
            self.assertEqual(price['slot'],9)
            self.assertEqual(price['odds'],{t:7.9 for t in label['p']})
            self.assertEqual(w.latest(Path(tmp),w.read,stamps,D,K,C,5)['slot'],8)
            self.assertEqual(w.lock(D,K,C,{},dict.fromkeys(stamps,T-479),T-455,model,'id'),before)
            self.assertFalse(w.lock(D,K,C,{},stamps,T-120,model,'id'))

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

    def test_card_alone(self):
        engine=w.Engine()
        engine.day=D
        rel=f'live/{D}/morning_entries/{K}.json'
        with tempfile.TemporaryDirectory() as tmp,patch.object(w,'LIVE',Path(tmp)),patch.object(w.time,'time') as clock:
            file=Path(tmp)/rel
            file.parent.mkdir(parents=True)
            file.write_bytes(encode(P))
            def lock(rem,delay,info=R):
                clock.return_value=T-rem
                return w.lock(D,K,C,{K:info},{rel:T-delay},T-rem,engine,'id')
            self.assertIsNone(lock(301,500))
            self.assertIsNone(lock(120,500))
            self.assertIsNone(lock(240,299))
            self.assertIsNone(lock(240,500,dict(R,race=2)))
            self.assertIsNone(lock(240,500,dict(R,deadline_observed_at=D+'T14:44:00+09:00')))
            z=lock(300,300)
            self.assertTrue(w.valid(z))
            self.assertEqual(z['cardSource']['scope'],'card-only')
            self.assertEqual(z['m'],5)
            self.assertFalse(z['ex'] or z['book'] or z['odds'])
            self.assertFalse(w.valid(dict(z,book=True)))
            self.assertFalse(w.valid(dict(z,cardSource=dict(z['cardSource'],recorded=[T-50,T-350]))))
            self.assertEqual(len(set(z['p'])),8)
            self.assertEqual(w.metrics([(K,z)])['fallbackSaved'],1)
            self.assertNotIn('headRank',z)
            self.assertEqual(w.metrics([(K,z)])['headGraded'],0)
            self.assertEqual(w.metrics([(K,z)],{K})['fallbackSaved'],0)
            _,y=example()
            h=z['headForecast']
            self.assertEqual(h['outside'],next(i for i in h['order'] if i!=z['inside']))
            self.assertAlmostEqual(sum(h['prob']),1,places=5)
            cases=[]
            for i in [0,1,4]:
                b=h['order'][i]
                win=b+''.join(a for a in '123456' if a!=b)[:2]
                item=deepcopy(z)
                with patch.object(w,'outcome',return_value=dict(y,w=win,known=T+100)):
                    w.grade(item,D,K,C,{},T+110)
                self.assertEqual(item['headRank'],i+1)
                self.assertEqual(item['gradedAt'],T+110)
                self.assertEqual(item['p'],z['p'])
                cases.append(item)
            old=deepcopy(cases[0])
            del old['headForecast'],old['headRank']
            stats=w.metrics(list(enumerate(cases+[old])))
            self.assertEqual((stats['headGraded'],stats['headHits'],stats['headTop2Hits']),(3,1,2))
            self.assertEqual(stats['fallbackGraded'],4)
            self.assertEqual(stats['outsideHits'],1)
            file.write_bytes(encode(dict(P,status='partial')))
            self.assertIsNone(lock(240,500))

    def test_original_and_cancelled(self):
        model=w.Engine()
        model.day=D
        with tempfile.TemporaryDirectory() as temp,patch.object(w,'PUBLISH',Path(temp)),patch.object(w,'LIVE',Path(temp)),patch.object(w.time,'time',return_value=T-220):
            rel=f'live/{D}/morning_entries/{K}.json'
            f=Path(temp)/rel
            f.parent.mkdir(parents=True)
            f.write_bytes(encode(P))
            for r in [dict(R,result_posted=True),dict(R,cancelled=True)]:
                w.sync(D,{K:r},{rel:T-400},model,'test')
                self.assertFalse(w.read(Path(temp)/D/'wall8.json')['races'])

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
