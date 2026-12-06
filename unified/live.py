"""Project saved live quotes and original prediction evidence without relabeling methods."""
import json
from datetime import datetime

SCHEMA="""
CREATE TABLE IF NOT EXISTS live_projection(input INTEGER PRIMARY KEY REFERENCES inputs);
CREATE TABLE IF NOT EXISTS forecasts(
 input INTEGER REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,market TEXT,
 method TEXT,family TEXT,quality TEXT,at TEXT,cutoff TEXT,combination TEXT,
 probability REAL,decision TEXT,PRIMARY KEY(input,market,method)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS forecasts_by_race ON forecasts(day,venue,race,family);
CREATE TABLE IF NOT EXISTS preview(input INTEGER PRIMARY KEY REFERENCES inputs,
 day TEXT,venue INTEGER,race INTEGER,at TEXT,details TEXT);
CREATE TABLE IF NOT EXISTS research_catalog(generation TEXT,path TEXT,sha TEXT,
 topic TEXT,PRIMARY KEY(generation,path)) WITHOUT ROWID;
"""
FAMILIES={"v0.3":"M2","v0.3-fixed-weather-free":"M2","quant-v3.0-fixed-rule":"M5",
          "quant-v3.0-weekly-venue":"M5"}
TOPICS=(("popularity","popularity and rank changes"),("ten_ticket","ten-ticket studies"),
        ("nine_alternatives","nine alternative tickets"),("two_of_three","two of three"),
        ("dropout","missed boat"),("near-miss","near miss"),("v4","V4 research"),
        ("odds","odds and market distribution"),("quant","quantitative research"),
        ("adaptive","adaptive methods"),("venue","venue studies"),("axis","anchor boat"),
        ("monthly","monthly performance"),("audit","validation"),("learning","learning"))


def prior(at,cutoff):
    try:
        a,c=map(datetime.fromisoformat,(at,cutoff))
        return a.tzinfo is not None and c.tzinfo is not None and a<c
    except (TypeError,ValueError):
        return False


def project(db):
    db.executescript(SCHEMA)
    rows=db.execute("""SELECT l.input,l.day,l.venue,l.race,l.kind,o.payload
      FROM live_records l JOIN inputs i ON l.input=i.id JOIN objects o USING(sha)
      WHERE NOT EXISTS(SELECT 1 FROM live_projection p WHERE p.input=l.input)""")
    with db:
        for source,day,v,r,kind,raw in rows:
            key=(source,day,v,r)
            doc=json.loads(raw)
            if kind in ("timed","current_odds_history","closing"):
                pages=doc.get("pages",{}) if kind=="timed" else {doc.get("page"):doc}
                for market,page in pages.items():
                    if not isinstance(page,dict):
                        continue
                    if market=="beforeinfo" and page.get("preview"):
                        db.execute("INSERT INTO preview VALUES(?,?,?,?,?,?)",
                                   (*key,page.get("fetched_at"),json.dumps(page["preview"],ensure_ascii=False)))
                    if market not in ("odds3f","odds3t") or not page.get("odds"):
                        continue
                    at=page.get("fetched_at")
                    deadline=page.get("deadline") or doc.get("deadline")
                    status="final" if kind=="closing" else ("live_precutoff" if prior(at,deadline) else "unverified")
                    db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?)",
                               (*key,{"odds3f":"trio","odds3t":"tierce"}[market],status,
                                page.get("publisher_at"),at,page.get("source"),json.dumps(page["odds"])))
            if kind in ("prediction_timed","trifecta_reference","comparison_weather_free"):
                market="tierce" if kind=="trifecta_reference" else "trio"
                records=doc.get("methods") or {doc.get("model","unidentified"):doc.get("display",{})}
                for label,record in records.items():
                    if not isinstance(record,dict):
                        continue
                    method=record.get("model") or label
                    db.execute("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (*key,market,method,FAMILIES.get(method),doc.get("quality"),
                                doc.get("calculated_at"),doc.get("cutoff"),record.get("combination"),
                                record.get("probability"),record.get("decision")))
            db.execute("INSERT INTO live_projection VALUES(?)",(source,))
        for gen,path,sha in db.execute("""SELECT generation,path,sha FROM sources s WHERE
          NOT EXISTS(SELECT 1 FROM research_catalog c WHERE c.generation=s.generation AND c.path=s.path)
          AND path NOT LIKE 'live/%' AND path NOT LIKE 'raw/%' AND path NOT LIKE 'shadow/%'"""):
            if not path.endswith((".py",".md",".json",".npz",".txt")) or path.startswith(("historical-odds/","restore-staging/")):
                continue
            topic=next((name for term,name in TOPICS if term in path.lower()),None)
            if topic:
                db.execute("INSERT INTO research_catalog VALUES(?,?,?,?)",(gen,path,sha,topic))
