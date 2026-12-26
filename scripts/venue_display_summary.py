"""Compact same-day venue display statistics; no prediction generation."""
import datetime
import json
import re
from pathlib import Path

import x20_settlement as x

FORWARD = ("normal", "20_50", "50_100", "100_plus", "tail_split", "exacta_x20_top5")
EXACTA = ("exacta_market", "exacta_market_15m", "trifecta_market_marginal",
          "trifecta_market_marginal_15m", "exacta_exclusion_review")
KEY = re.compile(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])")


def before(row, key, cut, now, parent=None):
    if not isinstance(row, dict):
        return False
    try:
        at = x.stamp(row["calculated_at"])
        return (row.get("key", key) == key
                and x.stamp(row.get("cutoff", cut.isoformat())) == cut
                and row.get("retrospective") is not True
                and at < cut and at <= now
                and (parent is None or x.stamp(parent["calculated_at"]) <= at))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def pair(values):
    try:
        if not isinstance(values, list) or len(values) != 2:
            return None
        lanes = [int(v["lane"] if isinstance(v, dict) else v) for v in values]
        return lanes if len(set(lanes)) == 2 and all(1 <= v <= 6 for v in lanes) else None
    except (KeyError, TypeError, ValueError):
        return None


def metric(n, hit_races, stake=None, paid=None):
    hits = sorted(set(hit_races))
    if len(hits) > n:
        raise ValueError("hit count exceeds evaluated count")
    return dict(n=n, hits=len(hits), hit_races=hits,
                hit_pct=round(100 * len(hits) / n, 1) if n else None,
                stake=stake, paid=paid,
                roi_pct=round(100 * paid / stake, 1) if stake and paid is not None else None,
                profit=paid-stake if stake is not None and paid is not None else None)


def coverage(m, saved, confirmed, skipped=()):
    saved = set(saved)
    confirmed = set(confirmed)
    skipped = set(skipped) & confirmed
    m.update(saved_n=len(saved), confirmed_saved_n=len(saved & confirmed),
             confirmed_unassessed_n=len(confirmed)-m["n"]-len(skipped),
             confirmed_without_saved_n=len(confirmed-saved-skipped),
             skip_n=len(skipped))
    # All confirmed races share one denominator, even when a method was not saved.
    # Do not call missing forecasts wrong predictions; retain conditional hit_pct separately.
    total = len(confirmed)
    m.update(all_race_n=total, all_race_hit_pct=round(100*m["hits"]/total, 1) if total else None,
             confirmed_save_pct=round(100*len(saved & confirmed)/total, 1) if total else None,
             evaluation_pct=round(100*m["n"]/total, 1) if total else None)
    if m["confirmed_unassessed_n"] < 0:
        m["confirmed_unassessed_n"] = None
    return m


def build(day, schedule, latest, exacta, forward, exacta_report, inputs, now):
    if any(d.get("date") != day for d in
           (schedule, latest, exacta, forward, exacta_report)):
        raise ValueError("source date mismatch")
    if not isinstance(schedule.get("races"), dict):
        raise ValueError("schedule unavailable")
    for name in FORWARD:
        if name not in forward.get("methods", {}):
            raise ValueError("forward method missing: "+name)
    pmap = {p["key"]: p for p in latest["races"]}
    emap = {p["key"]: p for p in exacta["races"]}
    review = exacta.get("production_exclusion5") or {}
    reviews = {p["key"]:p for p in review.get("races", [])} if (
        review.get("date")==day and review.get("policy")=="exacta-exclusion-review-live-v1") else {}
    cuts = {}
    for key, r in schedule["races"].items():
        if KEY.fullmatch(key) and r.get("deadline_jst"):
            cuts[key] = x.stamp(f"{day}T{r['deadline_jst']}:00+09:00")
    out = dict(policy="venue-display-daily-v2", date=day, virtual_only=True,
               scope="same_day_same_venue_saved_forecasts_only", by_venue={})
    for venue in sorted({k[:2] for k in cuts}):
        keys = sorted(k for k in cuts if k.startswith(venue+"-"))
        confirmed, cancelled, actual = set(), set(), {}
        saved = {m: set() for m in (*FORWARD, *EXACTA, "exclusion", "fixed_axis")}
        skips = set()
        pair_rows = {"exclusion": {}, "fixed_axis": {}}
        for key in keys:
            cut = cuts[key]
            raw = inputs.get(key, (None, None))[0] or {}
            try:
                valid_result = (int(raw["venue"]) == int(key[:2])
                                and int(raw["race"]) == int(key[3:])
                                and cut <= x.stamp(raw["fetched_at"]) <= now)
            except (KeyError, TypeError, ValueError):
                valid_result = False
            if valid_result and raw.get("status") == "cancelled":
                cancelled.add(key)
            if valid_result and raw.get("status") == "confirmed":
                confirmed.add(key)
                try:
                    win, _, _ = x.payout(raw)
                    refunds = {int(v) for tab in raw.get("tables", [])
                               if tab and tab[0] and x.norm(tab[0][0]) == "返還"
                               for line in tab[1:] for cell in line
                               for v in re.findall("[1-6]", x.norm(cell))}
                    if not refunds.intersection(win):
                        actual[key] = set(win)
                except (KeyError, TypeError, ValueError):
                    pass
            p = pmap.get(key, {})
            valid_p = (p.get("status") == "saved" and p.get("virtual_only") is True
                       and before(p, key, cut, now))
            if valid_p:
                lanes = pair((p.get("exclusion24") or {}).get("excluded"))
                if lanes:
                    saved["exclusion"].add(key)
                    if key in actual:
                        pair_rows["exclusion"][key] = [v not in actual[key] for v in lanes]
                axis = p.get("production_fixed_axis") or p.get("production_axis8") or {}
                lanes = pair(axis.get("lanes"))
                if lanes and before(axis, key, cut, now, p):
                    saved["fixed_axis"].add(key)
                    if key in actual:
                        pair_rows["fixed_axis"][key] = [v in actual[key] for v in lanes]
                for method, field in (("normal", "production_variable2"),):
                    s = p.get(field) or {}
                    picks = s.get("tickets") if method == "normal" else s.get("ranked")
                    if picks and before(s, key, cut, now):
                        saved[method].add(key)
                s = p.get("research_high_forward") or {}
                if before(s, key, cut, now):
                    for method in ("20_50", "50_100", "100_plus"):
                        b = s.get("bands", {}).get(method, {})
                        if b.get("status") == "saved" and b.get("tickets"):
                            saved[method].add(key)
            # A newly saved exacta has its own real pre-cutoff timestamp,
            # including when its already-existing X20 source was backfilled.
            pair_forecast = p.get("research_exacta_x20") or {}
            if (p.get("status")=="saved" and p.get("virtual_only") is True
                    and pair_forecast.get("ranked") and before(pair_forecast,key,cut,now,p)):
                saved["exacta_x20_top5"].add(key)
            tail = p.get("production_tail") or {}
            if before(tail, key, cut, now):
                if tail.get("status") == "saved" and tail.get("tickets"):
                    saved["tail_split"].add(key)
                elif tail.get("status") == "skip":
                    skips.add(key)
            five = reviews.get(key,{})
            if (five.get("policy") == "exacta-exclusion-review-live-v1" and five.get("date")==day
                    and five.get("virtual_only") is True and five.get("display_enabled") is True
                    and five.get("status")=="saved" and len(five.get("ranked") or [])==5 and before(five,key,cut,now)):
                saved["exacta_exclusion_review"].add(key)
            e = emap.get(key, {})
            if (e.get("date") == day and e.get("virtual_only") is True
                    and e.get("retrospective") is False
                    and before(e, key, cut, now)):
                for method in EXACTA:
                    s = e.get("methods", {}).get(method, {})
                    if len(s.get("ranked") or []) >= 5 and before(s, key, cut, now):
                        saved[method].add(key)
        v = dict(scheduled_n=len(keys), confirmed_n=len(confirmed),
                 cancelled_n=len(cancelled), results_pending_n=sum(
                     cuts[k] <= now and k not in confirmed and k not in cancelled for k in keys),
                 methods={})
        for method in FORWARD:
            rows = {r["key"]: r for r in forward["methods"][method]["races"]
                    if r.get("official") is True and r["key"] in confirmed}
            m = metric(len(rows), [k for k, r in rows.items() if r["hit"]],
                       sum(r["stake"] for r in rows.values()),
                       sum(r["paid"] for r in rows.values()))
            v["methods"][method] = coverage(m, saved[method], confirmed,
                                             skips if method == "tail_split" else ())
        for method in EXACTA:
            z = exacta_report.get("by_venue", {}).get(venue, {}).get(method+"_top5")
            if z is None:
                v["methods"][method] = None
                continue
            n = z["settled"]
            hits = z["hit_races"]
            if (n > len(confirmed) or len(set(hits)) != z["hits"]
                    or not set(hits) <= confirmed):
                # Different source cohort: never use stale or mismatched figures.
                v["methods"][method] = None
                continue
            v["methods"][method] = coverage(
                metric(n, hits, z["stake"], z["revenue"]), saved[method], confirmed)
        for name, rows in pair_rows.items():
            v[name] = {label: coverage(metric(len(rows), [
                k for k, vals in rows.items() if (all(vals) if i == 2 else vals[i])
            ]), saved[name], confirmed) for i, label in enumerate(("first", "second", "joint"))}
        out["by_venue"][venue] = v
    return out


def publish(folder, day, latest, inputs, forward, now, signature):
    schedule, _ = x.get("origin/boatrace-live", f"live/{day}/schedule.json")
    exacta, _ = x.get("origin/boatrace-live", f"live/{day}/exacta_latest.json")
    path = folder / "exacta_venue_daily_v1.json"
    if not schedule or not exacta or not path.is_file():
        print("Venue display summary not updated: source unavailable")
        return
    exacta_report = json.loads(path.read_text())
    # Reuse existing result reads. Only fill missing keys whose cutoff has passed.
    for key, r in schedule["races"].items():
        if (KEY.fullmatch(key) and key not in inputs and r.get("deadline_jst")
                and x.stamp(f"{day}T{r['deadline_jst']}:00+09:00") <= now):
            inputs[key] = x.get("origin/boatrace-live", f"live/{day}/results/{key}.json")
    report = build(day, schedule, latest, exacta, forward, exacta_report, inputs, now)
    report["input_signature"] = signature
    target = folder / "venue_display_daily_v1.json"
    old = json.loads(target.read_text()) if target.exists() else {}
    if {k: v for k, v in old.items() if k != "updated_at"} != report:
        report["updated_at"] = now.isoformat()
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":"),
                                  sort_keys=True)+"\n")
        tmp.replace(target)
    print("Venue display summary:", day, len(report["by_venue"]), "venues")


def selftest():
    day = "2026-12-15"
    cut = day+"T12:00:00+09:00"
    at = day+"T11:50:00+09:00"
    now = x.stamp(day+"T13:00:00+09:00")
    keys = ("01-01", "01-02", "01-03", "02-01")
    schedule = dict(date=day, races={k: dict(deadline_jst="12:00") for k in keys})
    def pred(k, excluded, axes):
        return dict(key=k, status="saved", virtual_only=True, cutoff=cut, calculated_at=at,
                    exclusion24=dict(excluded=excluded),
                    production_fixed_axis=dict(lanes=axes, calculated_at=at),
                    production_variable2=dict(tickets=["123"], calculated_at=at))
    def result(k, status="confirmed"):
        return dict(venue=int(k[:2]), race=int(k[3:]), status=status, fetched_at=cut,
                    tables=[[["勝式"], ["3連単", "123", "800"], ["3連複", "123", "300"]]])
    latest = dict(date=day, races=[pred(keys[0], [5,6], [1,2]),
                                 pred(keys[1], [2,4], [3,4]),
                                 pred(keys[2], [5,6], [1,2])])
    inputs = {k: (result(k, "cancelled" if k==keys[2] else "confirmed"), "sha") for k in keys}
    forward = dict(date=day, methods={m: dict(races=[]) for m in FORWARD})
    forward["methods"]["normal"]["races"] = [
        dict(key=keys[0], official=True, hit=True, stake=100, paid=800),
        dict(key=keys[1], official=True, hit=False, stake=100, paid=0)]
    exacta = dict(date=day, races=[])
    er = dict(date=day, by_venue={})
    a = build(day, schedule, latest, exacta, forward, er, inputs, now)["by_venue"]
    v = a["01"]
    assert v["confirmed_n"] == 2 and v["cancelled_n"] == 1
    assert v["exclusion"]["first"]["hit_races"] == ["01-01"]
    assert v["exclusion"]["second"]["hit_pct"] == 100
    assert v["fixed_axis"]["joint"]["hit_pct"] == 50
    assert v["methods"]["normal"]["roi_pct"] == 400
    assert a["02"]["exclusion"]["first"]["hit_pct"] is None
    assert a["02"]["methods"]["normal"]["confirmed_without_saved_n"] == 1
    assert v["methods"]["normal"]["all_race_n"] == 2
    assert v["methods"]["normal"]["all_race_hit_pct"] == 50
    assert a["02"]["methods"]["normal"]["all_race_hit_pct"] == 0
    assert a["02"]["methods"]["normal"]["hit_pct"] is None
    partial = coverage(metric(5, ["01-01", "01-02", "01-03"]),
                       [f"01-{i:02}" for i in range(1,6)],
                       [f"01-{i:02}" for i in range(1,11)])
    assert partial["all_race_n"] == 10 and partial["all_race_hit_pct"] == 30
    assert partial["hit_pct"] == 60 and partial["confirmed_save_pct"] == 50
    print("Venue display summary: PASS")


if __name__ == "__main__":
    selftest()
