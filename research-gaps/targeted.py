"""Resolve missing research history using only official identity and archived preview evidence."""
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

from collect_live import JST, request, result, tables
from model.runtime import boat_data
from scripts.research_shadow import entry, parse_results, records


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    live, previous_file, day, output = sys.argv[1:]
    day = date.fromisoformat(day)
    now = datetime.now(JST)
    if day >= now.date():
        raise ValueError("The recovery target must have closed")
    previous_file = Path(previous_file)
    previous = read(previous_file)
    root = Path(live) / str(day)
    schedule = read(root / "schedule.json")["races"]
    targets = []
    for key, spec in schedule.items():
        cutoff = datetime.fromisoformat(f"{day}T{spec['deadline_jst']}:00+09:00")
        raw = read(root / "results" / f"{key}.json")
        if raw.get("status") == "cancelled":
            continue
        card, _ = entry(root, key, records(root, key, cutoff.strftime("%H%M")), cutoff - timedelta(microseconds=1))
        if not card:
            targets.append((key, raw))
    required = sum(x.get("entry_missing", 0) for x in previous["venues"].values())
    if len(targets) != required:
        raise ValueError(f"Original missing race cohort differs: {len(targets)} vs {required}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    from historical_exhibition_import import fetch, normalize
    _, doc, archive_url, source_sha, error = fetch(day)
    # The historical archive is permitted only when identical to the signed parent evidence.
    if error or source_sha != previous["source_sha256"]:
        raise ValueError(f"Historical source unavailable or changed: {error}")
    outcomes = {}
    recovered = {}
    absences = {}
    for key, raw in targets:
        v, r = map(int, key.split("-"))
        meta = {}
        outcomes[key] = meta
        try:
            if raw.get("status") not in ("confirmed", "cancelled"):
                raw = result(day, v, r)
            if raw.get("status") == "cancelled":
                meta.update(status="official_cancelled", source=raw["source"], retrieved_at=raw["fetched_at"])
                continue
            soup, at, url = request("racelist", day, v, r)
            grids = tables(soup)
            cards = [boat_data({"tables": [table]}) for table in grids]
            complete = [c for c in cards if set(c) == set(range(1, 7)) and len({c[l][0] for l in c}) == 6]
            if len(complete) != 1:
                raise ValueError("official historical program has no unique six-boat card")
            card = complete[0]
            meta.update(entry_source=url, entry_retrieved_at=at.isoformat())
            race = doc["programs"]["stadiums"][str(v)]["races"][str(r)]
            result_rows = parse_results(raw)
            if result_rows and any(result_rows[l][0] != card[l][0] for l in card):
                raise ValueError("official entry/result identity mismatch")
            excluded = []
            n = lambda value: unicodedata.normalize("NFKC", str(value)).strip()
            for table in raw["tables"]:
                if table and list(map(n, table[0][:3])) == ["着", "枠", "ボートレーサー"]:
                    excluded += [int(n(row[1])) for row in table[1:]
                                 if len(row) >= 2 and n(row[0]) == "欠" and n(row[1]) in set("123456")]
            if excluded:
                absences[key] = sorted(set(excluded))
                meta.update(status="official_absence", absent_lanes=absences[key], result_source=raw["source"])
                continue
            if not result_rows:
                raise ValueError("official race lacks six identifiable finishers")
            exhibition = normalize(str(day), v, r, race)
            if any(card[l][0] != reg for l, reg, *_ in exhibition):
                raise ValueError("archive exhibition/official entry identity mismatch")
            official_source = raw["source"]
            record = dict(exhibition=[list(x) for x in exhibition], official_program=card,
                          official_entry_url=url, official_result_url=official_source,
                          entry_retrieved_at=at.isoformat())
            meta["status"] = "recovered_exhibition"
            recovered[key] = record
            official = race.get("result", {})
            actual = []
            if (official.get("date"), official.get("stadium_number"), official.get("race_number")) == (str(day), v, r):
                try:
                    for l, (reg, finish, start) in sorted(result_rows.items()):
                        a = official["racers"][str(l)]
                        source_start = a.get("start_timing")
                        source_start = float(source_start) if source_start is not None and 0 <= float(source_start) <= .5 else None
                        if (int(a["number"]), int(a["place_number"]), source_start) != (reg, finish, start):
                            raise ValueError("result provenance differs")
                        actual.append([l, reg, finish, int(a["course_number"]), start])
                except (KeyError, TypeError, ValueError):
                    actual = []
            if sorted(row[3] for row in actual) == list(range(1, 7)):
                record["actual_result"] = actual
                meta["status"] = "recovered_exhibition_and_course"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            meta.update(status="unresolved", cause=str(e))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"date": str(day), "research_only": True, "retrospective": True, "retrieved_at": now.isoformat(),
              "source_sha256": source_sha, "source": archive_url,
              "parent_manifest_sha256": hashlib.sha256(previous_file.read_bytes()).hexdigest(),
              "target_races": len(targets), "recovered_exhibition": len(recovered),
              "recovered_actual_course": sum("actual_result" in x for x in recovered.values()),
              "official_absences": absences, "per_race": outcomes}
    dump(output / "summary.json", report)
    dump(output / "history-supplement.json", {"date": str(day), "retrospective": True, "races": recovered,
                                              "official_absences": absences, "source_sha256": source_sha})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
