"""Offline production recorder, cache, coverage and compact-display contracts."""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import sys
import json
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import exacta_reference as exacta, exacta_exclusion as review
from model import next_races
from race_json import read_json
from model.exacta_score import score_data
from collect_live import write_json
from fast_live import entry_request,finish_revision
from race_json import revision_entry

day="2026-12-17"
cut=datetime.fromisoformat(day+"T12:00:00+09:00")
now=cut-timedelta(minutes=9,seconds=42)
at=now.isoformat()
keys=["01-01","02-02","03-03","04-04"]
schedule={"date":day,"races":{k:dict(status="scheduled",deadline_jst="12:00",
            venue=int(k[:2]),race=int(k[3:])) for k in keys}}
common=dict(status="saved",deadline=cut.isoformat(),fetched_at=at)
entry=dict(common,tables=[[[str(i),"",str(4200+i)+" / A1","","5.00 39.90 60","","",""] for i in range(1,7)]])
ex=dict(common,preview=dict(boats=[dict(boat=i,exhibition_time=6.70+i/100,exhibition_course=i,
       exhibition_st_raw=".14") for i in range(1,7)]))
q=dict(common,closing=False,valid_quotes=30,publisher_at=(now-timedelta(seconds=18)).isoformat(),
       odds={k:float(i+2) for i,k in enumerate(review.PAIRS)})
book={"slot":10,"deadline":cut.isoformat(),"pages":{"odds2tf":{"exacta":q}}}
def store(root,key,odds):
    write_json(root/"morning_entries"/(key+".json"),entry)
    write_json(root/"exhibition_live"/key/"1200.json",dict(pages=dict(beforeinfo=ex)))
    write_json(root/"timed"/key/"1200-10.json",odds)

with TemporaryDirectory() as tmp:
    # Like Naruto 2R, the official cutoff moves three minutes after the
    # original card was saved and the new 20-minute opportunity has passed.
    root=Path(tmp)/day
    key=keys[0]
    write_json(root/"schedule.json",schedule)
    store(root,key,book)
    first=root/"morning_entries"/(key+".json")
    write_json(first,dict(entry,deadline=(cut-timedelta(minutes=3)).isoformat()))
    original=first.read_bytes()
    assert entry_request(root,key,cut,cut-timedelta(minutes=20)) is None
    assert entry_request(root,key,cut,now)=="revision"
    assert entry_request(root,key,cut,cut-timedelta(minutes=2)) is None
    exacta.tick(root,lambda:now)
    assert not read_json(root/"exacta_latest.json")["production_exclusion5"]["races"]
    card=revision_entry(root,key,cut)
    write_json(card,dict(attempts=1,attempted_at=at,status="pending"))
    assert not finish_revision(root,key,cut,dict(entry,page="racelist",fetched_at=cut.isoformat()))
    assert entry_request(root,key,cut,now+timedelta(seconds=29)) is None
    assert entry_request(root,key,cut,now+timedelta(seconds=30))=="revision"
    write_json(card,dict(attempts=2,attempted_at=at,status="pending"))
    assert entry_request(root,key,cut,now+timedelta(seconds=60)) is None
    assert finish_revision(root,key,cut,dict(entry,page="racelist"))
    assert entry_request(root,key,cut,now) is None and first.read_bytes()==original
    exacta.tick(root,lambda:now)
    assert len(read_json(root/"exacta_latest.json")["production_exclusion5"]["races"])==1
    assert first.read_bytes()==original
    # A complete current timed entry already satisfies the revised race.
    write_json(root/"morning_entries"/(keys[1]+".json"),read_json(first))
    write_json(root/"timed"/keys[1]/"1200-20.json",dict(pages=dict(racelist=entry)))
    assert entry_request(root,keys[1],cut,now) is None
    print("PASS: changed-cutoff recovery, bounded retries, no duplicate card and no history overwrite")

with TemporaryDirectory() as tmp:
    root=Path(tmp)/day
    # Replacements with the same byte count and mtime must invalidate the
    # cache. An absent file can become available on the next collector tick.
    cache_path=Path(tmp)/"entry.json"
    assert read_json(cache_path) is None
    cache_path.write_text('{"n":1}')
    assert read_json(cache_path)["n"]==1
    import os
    replacement=cache_path.with_suffix(".tmp")
    replacement.write_text('{"n":2}')
    os.utime(replacement,ns=(cache_path.stat().st_atime_ns,cache_path.stat().st_mtime_ns))
    replacement.replace(cache_path)
    assert read_json(cache_path)["n"]==2
    write_json(root/"schedule.json",schedule)
    for key,change in zip(keys,[{},{"valid_quotes":29},{"closing":True},{"fetched_at":cut.isoformat()}]):
        data=deepcopy(book)
        data["pages"]["odds2tf"]["exacta"].update(change)
        store(root,key,data)
    exacta.tick(root,lambda:now)
    original=read_json(root/"exacta_latest.json")["production_exclusion5"]
    assert len(original["races"])==1 and len(original["waiting"])==3
    p=original["races"][0]
    assert p["key"]=="01-01" and review.valid(p,p["key"],cut,now)
    assert p["source_slot"]==10 and p["quote_count"]==30 and p["reviewed_excluded_count"]==25
    assert len(p["ranked"])==5 and p["ranked"][0]["combination"]=="1-2"
    assert not review.valid(dict(p,policy="exacta-exclusion-review-provisional-v1"),p["key"],cut,now)
    assert not review.valid(dict(p,calculated_at=cut.isoformat()),p["key"],cut,cut)
    assert not review.valid(dict(p,odds_at=(now+timedelta(seconds=1)).isoformat()),p["key"],cut,now)
    snap=root/"exacta_exclusion5"/keys[0]/"1200.json"
    original_bytes=snap.read_bytes()
    changed=deepcopy(book)
    changed["pages"]["odds2tf"]["exacta"]["odds"]["1-2"]=1000.
    store(root,keys[0],changed)
    exacta.tick(root,lambda:now+timedelta(seconds=2))
    assert snap.read_bytes()==original_bytes
    # A new in-window book can make another race eligible, never change the first.
    store(root,keys[1],book)
    exacta.tick(root,lambda:now+timedelta(seconds=4))
    data=read_json(root/"exacta_latest.json")["production_exclusion5"]
    assert len(data["races"])==2 and data["races"][0]==p
    store(root,keys[2],book)
    with patch.object(review,"predict",wraps=review.predict) as calculate:
        exacta.tick(root,lambda:cut)
        calculate.assert_not_called()
    assert not (root/"exacta_exclusion5"/keys[2]/"1200.json").exists()
    def result(k):
        return dict(status="cancelled" if k==keys[1] else "confirmed",venue=int(k[:2]),race=int(k[3:]),
                    fetched_at=cut.isoformat(),tables=[[["2連単","1-2","￥980"]],[["返還"],["5"]]])
    score=score_data(day,schedule["races"],[],result,cut,dict(data,races=data["races"]+[p]))
    top="exacta_exclusion_review_top5"
    total=score["metrics"][top]
    assert (total["settled"],total["confirmed"],total["unassessed"],total["cancelled"])==(1,3,2,1)
    assert (total["revenue"],total["hits"],total["stake"],total["refunds"])==(1080,1,500,1)
    assert total["hit_races"]==[keys[0]] and score["by_venue"]["02"][top]["hit_rate"] is None
    assert score["by_venue"]["01"][top]["roi"]==216.0
    assert score_data(day,schedule["races"],[],lambda k:dict(result(k),venue=24),cut,data)["metrics"][top]["settled"]==0

    # A full-day file with large optional model fields is never copied into the small view.
    rows=[dict(key=f"{i//12+1:02}-{i%12+1:02}",cutoff=cut.isoformat(),calculated_at=at,
          methods=dict(current=dict(combination="1-2-3",observed_odds=5.0),future=dict(combination="2-3-1",calculated_at=cut.isoformat())),
          probabilities=[0.001]*120) for i in range(168)]
    write_json(root/"trifecta_latest.json",dict(date=day,races=rows))
    assert next_races.publish(root,now+timedelta(seconds=5))
    packet=read_json(root/"next_races.json")
    assert [r["key"] for r in packet["races"]]==keys[:3]
    assert packet["races"][0]["production_exclusion5"]==p
    assert packet["races"][0]["trifecta"]["current"]["combination"]=="1-2-3"
    assert "future" not in packet["races"][0]["trifecta"]
    assert "probabilities" not in json.dumps(packet)
    assert (root/"next_races.json").stat().st_size < (root/"trifecta_latest.json").stat().st_size/10
    with patch.object(Path,"read_bytes",side_effect=AssertionError("unchanged JSON parsed twice")):
        assert not next_races.publish(root,now+timedelta(seconds=6))
    independent=Path(tmp)/"research"
    write_json(independent/day/"latest.json",dict(date=day,races=[dict(rows[0],methods={"A_current14":dict(status="saved",calculated_at=at,trifecta="1-2-3")})]))
    write_json(independent/day/"x20_latest.json",dict(date=day,races=[dict(rows[0],status="saved",trifecta="2-1-3",production_axis8=dict(calculated_at=at,tickets=["213"]))]))
    assert next_races.publish(root,now+timedelta(seconds=6),independent)
    second=read_json(independent/day/"next_research.json")
    assert second["races"][0]["x20"]["trifecta"]=="2-1-3"
    assert second["races"][0]["independent"]["A_current14"]["combination"]=="1-2-3"
    assert "live_fallback" not in second
    # A monitor that has already started on older code owns the live branch.
    # Mirror its saved picks only until it hands over to the new collector.
    primary=root/"next_races.json"
    primary.rename(root/"original.json")
    assert next_races.publish(root,now+timedelta(seconds=7),independent)
    transition=read_json(independent/day/"next_research.json")
    assert transition["live_fallback"]["races"]==packet["races"] and not primary.exists()
    assert not next_races.publish(root,now+timedelta(seconds=8),independent)
    (root/"original.json").rename(primary)
    assert next_races.publish(root,now+timedelta(seconds=8),independent)
    assert "live_fallback" not in read_json(independent/day/"next_research.json")
    # Resolve the actual two generated packets as a read-only consumer.
    js="""
      import {resolveSavedForecasts} from './scripts/resolve_saved_forecasts.mjs';
      import fs from 'node:fs';
      import assert from 'node:assert/strict';
      const [input, now, transition] = JSON.parse(fs.readFileSync(0,'utf8'));
      let r=resolveSavedForecasts(input,now);
      assert.equal(r.length,3);assert.equal(r[0].production_exclusion5.ranked.length,5);
      assert.equal(r[0].methods.current.combination,'1-2-3');
      assert.equal(r[0].methods.A_current14.combination,'1-2-3');
      assert.equal(r[0].x20.trifecta,'2-1-3');
      assert.deepEqual(resolveSavedForecasts({schedule:input.schedule,researchView:transition},now),r);
      assert.equal(resolveSavedForecasts(input,'2026-12-16T13:00:00+09:00').length,0);
      const wrong = structuredClone(input);
      wrong.liveView.races[0].production_exclusion5.source_slot=8;
      assert.ok(!resolveSavedForecasts(wrong,now)[0].production_exclusion5);
      input.schedule.races['01-01'].deadline_jst='11:59';
      assert.ok(!resolveSavedForecasts(input,now)[0].production_exclusion5);
      assert.equal(resolveSavedForecasts(input,'2026-12-17T12:01:00+09:00').length,0);
    """
    subprocess.run(["node","--input-type=module","-e",js],text=True,
                   input=json.dumps([dict(schedule=schedule,liveView=packet,researchView=second),
                                     (now+timedelta(seconds=7)).isoformat(),transition]),check=True)
    revised=deepcopy(schedule)
    revised["races"][keys[0]]["deadline_jst"]="11:59"
    revised["races"][keys[1]]["status"]="cancelled"
    write_json(root/"schedule.json",revised)
    assert next_races.publish(root,now+timedelta(seconds=9))
    updated=read_json(root/"next_races.json")
    assert "production_exclusion5" not in updated["races"][0]
    assert keys[1] not in [r["key"] for r in updated["races"]]
    assert next_races.publish(root,cut) and not read_json(root/"next_races.json")["races"]
    print("PASS: immutable five picks, no substitute, refunds, H/E and H/N, cached views and display resolver")

from test_exacta_delayed import run as test_delayed_recovery
test_delayed_recovery()
