"""Race-level access to published research trials and ordered-reference parity."""
from collections import Counter
import gzip
import hashlib
import io
import json
import math

from .cache import cached

# These are independent study outputs. Their family names cannot identify M1–M5.
STUDIES=("five_no_odds_predictions.jsonl.gz","five_bias_calibration_predictions.jsonl.gz",
         "rank_interactions_predictions.jsonl.gz","annual_weekly_candidates.jsonl.gz",
         "rolling_quant_annual_predictions.jsonl.gz","annual_quant_v20_predictions.jsonl.gz")


def project(db):
    db.executescript("""
      CREATE TABLE IF NOT EXISTS study_sources(sha TEXT PRIMARY KEY REFERENCES objects,rows INTEGER);
      CREATE TABLE IF NOT EXISTS study_races(sha TEXT,day TEXT,venue INTEGER,race INTEGER,
        evidence TEXT NOT NULL,PRIMARY KEY(sha,day,venue,race)) WITHOUT ROWID;
      CREATE INDEX IF NOT EXISTS study_race_lookup ON study_races(day,venue,race);
    """)
    for path in STUDIES:
        for sha,payload in db.execute("""SELECT DISTINCT s.sha,o.payload FROM sources s
              JOIN objects o USING(sha) WHERE path=? AND NOT EXISTS(
              SELECT 1 FROM study_sources t WHERE t.sha=s.sha)""",(path,)):
            n=0
            with db,gzip.GzipFile(fileobj=io.BytesIO(payload)) as lines:
                for line in lines:
                    row=json.loads(line)
                    d,v,r=row["date"],row["venue"],row["race"]
                    if not (1<=v<=24 and 1<=r<=12):
                        raise ValueError(f"Invalid archived study race {path}")
                    if row.get("training_through") and row["training_through"]>=d:
                        raise ValueError(f"Training cutoff collision {path} {d}")
                    db.execute("INSERT INTO study_races VALUES(?,?,?,?,?)",(sha,d,v,r,line.decode().strip()))
                    n+=1
                db.execute("INSERT INTO study_sources VALUES(?,?)",(sha,n))


def ordered(db,gen):
    from model.trifecta import candidate
    def run():
        counts=Counter()
        src="""SELECT l.day,l.venue,l.race,o.payload FROM live_records l JOIN inputs i
          ON i.id=l.input JOIN sources s ON s.path=i.path AND s.sha=i.sha
          JOIN objects o ON o.sha=i.sha WHERE s.generation=? AND l.kind=?"""
        quotes={}
        for day,v,r,raw in db.execute(src,(gen,"timed")):
            page=json.loads(raw).get("pages",{}).get("odds3t",{})
            if page.get("odds"):
                quotes[day,v,r,page.get("fetched_at")]=page["odds"]
        for day,v,r,raw in db.execute(src,(gen,"trifecta_reference")):
            record=json.loads(raw)
            for label,x in record["methods"].items():
                if not x.get("combination"):
                    counts["no_original_candidate"]+=1
                    continue
                odds=quotes.get((day,v,r,record.get("odds_at")))
                if not odds:
                    counts["missing_exact_snapshot"]+=1
                    continue
                trio=dict(combination=x.get("trio_combination"),probability=x.get("trio_probability"))
                y=candidate(label,trio,odds,x.get("source_at"),x.get("source_slot"))
                if y.get("combination")!=x["combination"] or not math.isclose(
                        y["probability"],x["probability"],rel_tol=1e-12):
                    raise ValueError(f"Ordered reference mismatch {day} {v} {r} {label}")
                counts["exact"]+=1
        return dict(counts)
    return cached(db,"ordered-market-reference",[gen,1],run)
