"""Look up original forecasts and comparable settled records from one database."""
from backtest import stats
from unified.normalize import LABELS

NAMES={"M1":"旧方式 v0.2","M2":"現行方式 v0.3","M3":"Adaptive V1.0","M4":"Quant V2.0","M5":"Quant V3.0"}


def annual_source(db,refs):
    ref="three-model-replay-20261204"
    return db.execute("""SELECT i.id FROM inputs i JOIN sources s USING(sha,path)
        WHERE s.path='annual_race_ledger.csv.gz' AND generation=?""",(ref+"@"+refs[ref],)).fetchone()[0]


def quant_version(db,refs):
    last=db.execute("SELECT max(day) FROM races").fetchone()[0]
    return refs["boatrace-data"]+"@"+refs["backfill-2026-odds"]+"@"+last


def quant_exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='quant_races'").fetchone()


def lookup(db,refs,models,key):
    output={}
    live="boatrace-live@"+refs["boatrace-live"]
    for m in models:
        historical=db.execute("""SELECT prediction,result,stake,paid,provenance FROM ledger
          WHERE input=? AND day=? AND venue=? AND race=? AND model=?""",(annual_source(db,refs),*key,m)).fetchone()
        forecasts=db.execute("""SELECT market,method,quality,at,cutoff,combination,decision FROM forecasts f
          JOIN inputs i ON f.input=i.id JOIN sources s USING(sha,path)
          WHERE generation=? AND day=? AND venue=? AND race=? AND family=? ORDER BY at,method""",
          (live,*key,m)).fetchall()
        q=None
        if m=="M4" and quant_exists(db):
            q=db.execute("SELECT combination FROM quant_races WHERE version=? AND day=? AND venue=? AND race=?",
                         (quant_version(db,refs),*key)).fetchone()
        output[m]=dict(name=NAMES[m],archived_trio=historical,live_evidence=forecasts,
                       native_replay_trio=q[0] if q else None,
                       state="available" if historical or forecasts or q else
                       ("original_not_identified" if m=="M1" else "no matching evidence"))
    return output


def paired_cohort(db,refs,models):
    # Include a model only if its original record was evaluated, including explicit skips.
    # Report the same race set for every selected model, at a flat virtual stake.
    common={}
    version=quant_version(db,refs)
    for m in models:
        if m in LABELS:
            rows=db.execute("""SELECT day,venue,race,prediction,stake,paid FROM ledger
              WHERE input=? AND model=? AND stake IS NOT NULL ORDER BY day,venue,race""",
              (annual_source(db,refs),m))
        elif m=="M4" and quant_exists(db):
            rows=db.execute("""SELECT day,venue,race,CASE WHEN combination=winner THEN '○' ELSE '×' END,
              100,CASE WHEN combination=winner THEN payout ELSE 0 END FROM quant_races
              WHERE version=? ORDER BY day,venue,race""",(version,))
        else:
            rows=()
        common[m]={tuple(row[:3]):row[3:] for row in rows}
    keys=sorted(set.intersection(*(set(rows) for rows in common.values())))
    return dict(cohort="historical flat-stake; observation types and cutoffs vary",
                matched_races=len(keys),coverage={m:len(rows) for m,rows in common.items()},
                scores={m:stats([rows[k] for k in keys]) for m,rows in common.items()})
