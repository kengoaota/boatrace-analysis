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
        legacy=[]
        if m=="M1":
            legacy=db.execute("SELECT study,prediction,result,stake,paid FROM legacy_v02 WHERE day=? AND venue=? AND race=? ORDER BY study",key).fetchall()
        output[m]=dict(legacy_studies=legacy,name=NAMES[m],archived_trio=historical,live_evidence=forecasts,
                       native_replay_trio=q[0] if q else None,
                       state="available" if historical or forecasts or q or legacy else
                       "no matching evidence")
    return output


def paired_cohort(db,refs,models,legacy_study="A"):
    # Include a model only if its original record was evaluated, including explicit skips.
    # Report the same race set for every selected model, at a flat virtual stake.
    common={}
    version=quant_version(db,refs)
    for m in models:
        if m=="M1":
            # Preserve native multi-ticket exposure. B has separate dates and distinct conditions.
            rows=db.execute("""SELECT day,venue,race,CASE WHEN stake=0 THEN '見送り'
                WHEN paid>0 THEN '○' ELSE '×' END,stake,paid FROM legacy_v02
                WHERE study=? ORDER BY day,venue,race""",(legacy_study,))
        elif m in LABELS:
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
    return dict(legacy_study=legacy_study,cohort="same historical race keys; original M1 study stakes, other models flat stakes; observation windows differ",
                matched_races=len(keys),coverage={m:len(rows) for m,rows in common.items()},
                budget_100_per_purchased_race={
                    m:stats([(pred,100,100*paid/cost) if cost else (pred,cost,paid)
                             for pred,cost,paid in (rows[k] for k in keys)])
                    for m,rows in common.items()},
                monthly={month:{m:stats([rows[k] for k in keys if k[0].startswith(month)]) for m,rows in common.items()} for month in sorted({k[0][:7] for k in keys})},
                venue={venue:{m:stats([rows[k] for k in keys if k[1]==venue]) for m,rows in common.items()} for venue in sorted({k[1] for k in keys})},
                scores={m:stats([rows[k] for k in keys]) for m,rows in common.items()})
