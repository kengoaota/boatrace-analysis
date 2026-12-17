"""Offline regression for reusing one complete actual delayed exacta book."""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import exacta_exclusion as review, next_races
from model.exacta_score import score_data


def run():
    cut = datetime.fromisoformat("2026-12-17T12:00:00+09:00")
    now = cut-timedelta(minutes=2)
    at = cut-timedelta(minutes=3)
    day, key = str(cut.date()), "08-04"
    race = dict(status="scheduled", deadline_jst="12:00", venue=8, race=4)
    schedule = dict(date=day, races={key:race})
    common = dict(status="saved", deadline=cut.isoformat(), fetched_at=at.isoformat())
    q = dict(common, closing=False, valid_quotes=30, matrix_complete=True,
             publisher_at=(at-timedelta(seconds=10)).isoformat(),
             odds={k:float(i+2) for i,k in enumerate(review.PAIRS)})
    delayed = dict(common, status="partial", page="odds2tf", exacta=q,
                   publisher_at=q["publisher_at"], missed_slot=8,
                   original_planned_at=(cut-timedelta(minutes=8)).isoformat(),
                   quality="delayed_reference_only", purpose="missed_timed_slot_not_a_formal_capture")
    entry = dict(common, tables=[[[str(i),"",f"{4200+i} / A1","","5.00 39.90 60","","",""] for i in range(1,7)]])
    exhibition = dict(common, preview=dict(boats=[dict(boat=i, exhibition_time=6.70+i/100,
                    exhibition_course=i, exhibition_st_raw=".14") for i in range(1,7)]))
    with TemporaryDirectory() as temp:
        root = Path(temp)/day
        def write(rel, data):
            target = root/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(data),encoding="utf-8")
        write("schedule.json",schedule)
        write(f"morning_entries/{key}.json",entry)
        write(f"exhibition_live/{key}/1200.json",dict(pages=dict(beforeinfo=exhibition)))
        target = f"delayed_odds/{key}/1200/odds2tf.json"
        incomplete = deepcopy(delayed)
        incomplete["exacta"]["valid_quotes"] = 29
        bad = [incomplete, dict(delayed, publisher_at=now.isoformat()),
               dict(delayed, quality="timed"), dict(delayed, missed_slot=10),
               dict(delayed, deadline=(cut+timedelta(minutes=1)).isoformat())]
        for invalid in bad:
            write(target,invalid)
            try:
                review.record(root,key,race,cut,lambda:now)
            except ValueError as exc:
                assert str(exc)=="no_complete_exacta"
            else:
                raise AssertionError("invalid delayed book accepted")
        write(target,delayed)
        assert review.record(root,key,race,cut,lambda:cut) is None
        saved = review.record(root,key,race,cut,lambda:now)
        assert saved["source_kind"]=="delayed" and saved["source_slot"]==8
        assert saved["odds_at"]==at.isoformat() and len(saved["ranked"])==5
        assert review.valid(saved,key,cut,now)
        assert not review.valid(dict(saved,source_kind="timed"),key,cut,now)
        assert not review.valid(dict(saved,odds_at=cut.isoformat()),key,cut,cut)
        assert not review.valid(dict(saved,calculated_at=cut.isoformat()),key,cut,cut)
        # First forecast remains unchanged when another collected snapshot appears.
        write(target,incomplete)
        assert review.record(root,key,race,cut,lambda:now+timedelta(seconds=1))==saved
        write("exacta_latest.json",dict(date=day,races=[],production_exclusion5=dict(
            date=day, policy=review.POLICY, races=[saved], waiting={})))
        next_races.publish(root,now)
        packet=json.loads((root/"next_races.json").read_text())
        assert packet["races"][0]["production_exclusion5"]==saved
        js='''import {resolveSavedForecasts} from './scripts/resolve_saved_forecasts.mjs';
import assert from 'node:assert/strict'; import fs from 'node:fs';
const [input, now]=JSON.parse(fs.readFileSync(0,'utf8'));
assert.equal(resolveSavedForecasts(input,now)[0].production_exclusion5.ranked.length,5);
input.liveView.races[0].production_exclusion5.source_kind='timed';
assert.equal(resolveSavedForecasts(input,now)[0].production_exclusion5,undefined);'''
        subprocess.run(["node","--input-type=module","-e",js],check=True,text=True,
                       input=json.dumps([dict(schedule=schedule,liveView=packet),now.isoformat()]),
                       cwd=Path(__file__).resolve().parents[1])
        winner=saved["ranked"][0]["combination"]
        result=dict(status="confirmed",venue=8,race=4,fetched_at=cut.isoformat(),
                    tables=[[["2連単",winner,"￥980"]]])
        scores=score_data(day,schedule["races"],[],lambda _:result,cut,
                         dict(date=day,policy=review.POLICY,races=[saved]))
        metric=scores["metrics"]["exacta_exclusion_review_top5"]
        assert metric["settled"]==metric["hits"]==metric["confirmed"]==1
    print("PASS: actual delayed 30-quote recovery, first record, cutoff, compact display and settlement")


if __name__=="__main__":
    run()
