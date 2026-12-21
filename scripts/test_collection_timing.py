"""Replay simultaneous market windows using saved schedules and a simulated slow clock."""
from datetime import datetime, timedelta
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fast_live as live

def collision(f, slots=(8,15), latency=20):
    clock = datetime(2026,12,16,17,26,tzinfo=f.JST)
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock + timedelta(seconds=cls.second_tick)
        second_tick = 0.0
    def advance(seconds):
        Clock.second_tick += seconds
    jobs=[]
    class Job:
        def __init__(self, end, value):
            self.end=end
            self.value=value
        def done(self):
            return Clock.second_tick>=self.end
        def result(self):
            return self.value
    class Pool:
        def __init__(self,max_workers):
            pass
        def submit(self,fn,*args):
            nonlocal next_request
            start=max(Clock.second_tick,next_request)
            next_request=start+.75
            end=start+latency
            if fn.__name__ in ('fetch_guard','fetch_page','fetch_delayed'):
                if fn.__name__=='fetch_guard':
                    row,page,cutoff,planned=args
                    key=row['venue']
                    calls.append((key,page,round(start,2)))
                elif fn.__name__=='fetch_page':
                    _,key,_,page,cutoff=args
                    planned=clock
                else:
                    row,page,cutoff=args
                    key=row['venue']
                    planned=clock
                got=clock+timedelta(seconds=end)
                result={'page':page,'status':'saved','fetched_at':got.isoformat(),
                        'deadline':cutoff.isoformat(),'publisher_at':planned.isoformat()}
                if page in ('odds3t','odds3f'):
                    keys = permutations if page=='odds3t' else combinations
                    result['odds']={'-'.join(map(str,k)):2.5 for k in keys(range(1,7),3)}
                if page=='odds2tf':
                    result['odds']={'-'.join(map(str,k)):2.5 for k in combinations(range(1,7),2)}
                    result['exacta']=dict(result,closing=False,valid_quotes=30,odds={'-'.join(map(str,k)):2.5 for k in permutations(range(1,7),2)})
            elif fn.__name__=='schedule':
                result=rows
            elif fn.__name__=='fetch_timetable':
                result={}
            elif fn.__name__=='fetch_exhibition':
                result={'status':'missing'}
            else:
                raise AssertionError(fn.__name__)
            assert sum(not j.done() for j in jobs)<4
            jobs.append(Job(end,result))
            return jobs[-1]
        def shutdown(self,wait):
            if jobs:Clock.second_tick=max(Clock.second_tick,max(job.end for job in jobs))

    with TemporaryDirectory() as tmp:
        root=Path(tmp)/str(clock.date())
        rows={}
        calls=[]
        next_request=0
        for i,slot in enumerate(slots,1):
            key=f'{i:02}-01'
            cutoff=clock+timedelta(minutes=slot)
            rows[key]={'venue':i,'race':1,'status':'scheduled','deadline_jst':cutoff.strftime('%H:%M')}
            f.write_json(root/'morning_entries'/f'{key}.json',{'status':'saved'})
            exhibition={'status':'saved','deadline':cutoff.isoformat(),'fetched_at':(clock-timedelta(seconds=30)).isoformat(),
                        'preview':{'boats':[{'boat':v,'exhibition_time':6.8} for v in range(1,7)]}}
            f.write_json(root/'exhibition_live'/key/f'{cutoff:%H%M}.json',{'pages':{'beforeinfo':exhibition}})
        f.write_json(root/'schedule.json',{'races':rows})
        with patch.dict(os.environ, BOATRACE_TRANSPORT='http_first'), patch.object(f,'datetime',Clock), \
             patch.object(f,'ThreadPoolExecutor',Pool), patch.object(f,'sleep',advance), \
             patch.object(f,'transport_allowed',return_value=True), patch.object(f,'monotonic',lambda:500+Clock.second_tick):
            f.run(root,1.7 if latency==12 else 0.9)
        observations=[]
        for i,slot in enumerate(slots,1):
            path=root/'timed'/f'{i:02}-01'/f'{clock+timedelta(minutes=slot):%H%M}-{slot:02}.json'
            data=f.read(path,{})
            eligible=[p for p,v in data.get('pages',{}).items() if f.eligible(v,clock,clock+timedelta(minutes=slot))]
            required={p for p in f.slot_pages(slot) if not f.optional_page(slot,p)}
            assert (data.get('status')=='complete') == required.issubset(eligible), (data,required)
            observations.append((data.get('status'),eligible))
        if latency==12:
            for i in (1,):
                for page in ('odds3f','odds3t'):
                    saved=f.read(root/'current_odds_reference'/f'{i:02}-01'/f'{page}.json',{})
                    assert saved['status']=='saved' and saved['capture_phase']=='later_reacquisition'
                    assert saved['publisher_at']==clock.isoformat()
                    assert saved['fetched_at']!=saved['publisher_at']
        return observations,calls

if __name__=='__main__':
    assert 'odds3f' not in live.slot_pages(20) and 'odds3f' not in live.slot_pages(10)
    assert live.slot_pages(15)==('odds3f','odds3t','odds2tf')
    obs,calls=collision(live)
    assert obs[0][0]=='complete' and {'odds3t','odds3f'}<=set(obs[0][1]),(obs,calls)
    assert [(k,page) for k,page,_ in calls[:3]]==[(1,'odds2tf'),(1,'odds3t'),(1,'odds3f')]
    assert 'odds2tf' in obs[0][1], (obs,calls)
    assert len(set((k,p) for k,p,_ in calls))==len(calls)
    fast,_=collision(live,(8,15),12)
    assert all(s=='complete' for s,_ in fast), fast
    obs,calls=collision(live,(8,15),20)
    assert obs[0][0]=='complete' and {'odds3t','odds3f'}<=set(obs[0][1]), (obs,calls)
    # Current 15-minute slots require the unordered book, not retired
    # ordered pages. Completeness is checked against actual required pages above.
    assert set(obs[1][1])<=set(live.slot_pages(15)), (obs,calls)
    assert any(p=='odds3f' for _,p,_ in calls), calls
    assert len(set((k,p) for k,p,_ in calls))==len(calls)
    print('PASS: slow concurrent 8/15-minute observations, no duplicate or over-limit requests')
