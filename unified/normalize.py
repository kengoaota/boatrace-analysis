"""Race-level projections of pinned originals. Retain competing source versions."""
import csv
import gzip
import io
import json
import re
import tempfile
from pathlib import Path

from model import archives

SCHEMA = """
CREATE TABLE IF NOT EXISTS inputs(
 id INTEGER PRIMARY KEY, path TEXT NOT NULL, sha TEXT NOT NULL REFERENCES objects,
 UNIQUE(path,sha));
CREATE TABLE IF NOT EXISTS races(
 day TEXT,venue INTEGER CHECK(venue BETWEEN 1 AND 24),race INTEGER CHECK(race BETWEEN 1 AND 12),
 PRIMARY KEY(day,venue,race)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS entries(
 input INTEGER REFERENCES inputs, day TEXT,venue INTEGER,race INTEGER,lane INTEGER,
 registration INTEGER,name TEXT,grade TEXT,national REAL,local REAL,motor_rate REAL,boat_rate REAL,
 PRIMARY KEY(input,day,venue,race,lane)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS finishes(
 input INTEGER REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,lane INTEGER,
 registration INTEGER,finish,course INTEGER,start REAL,
 PRIMARY KEY(input,day,venue,race,lane)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS payouts(
 input INTEGER REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,market TEXT,combination TEXT,yen INTEGER,
 PRIMARY KEY(input,day,venue,race,market,combination)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS observations(
 input INTEGER REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,market TEXT,
 timing TEXT,observed TEXT,retrieved TEXT,provider TEXT,quotes TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS odds_by_race ON observations(day,venue,race,market,timing);
CREATE VIEW IF NOT EXISTS prices AS
 SELECT o.input,o.day,o.venue,o.race,o.market,o.timing,o.observed,o.retrieved,o.provider,
 j.key AS combination,j.value AS odds FROM observations o,json_each(o.quotes) j;
CREATE TABLE IF NOT EXISTS live_records(
 input INTEGER PRIMARY KEY REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,kind TEXT);
CREATE INDEX IF NOT EXISTS live_by_race ON live_records(day,venue,race,kind);
CREATE TABLE IF NOT EXISTS ledger(
 input INTEGER REFERENCES inputs,day TEXT,venue INTEGER,race INTEGER,model TEXT,result TEXT,prediction TEXT,
 stake INTEGER,paid INTEGER,provenance TEXT,PRIMARY KEY(input,day,venue,race,model)) WITHOUT ROWID;
"""
LABELS = {"M2":"v0.3","M3":"V1.0","M5":"クオンツV3.0"}
OFFICIAL = re.compile(r"(?:^|/)([BK])(\d{6})\.lzh$",re.I)
LIVE = re.compile(r"live/(\d{4}-\d\d-\d\d)/([^/]+)/(\d\d)-(\d\d)(?:/.*|\.json)$")


def add_race(db, key):
    db.execute("INSERT OR IGNORE INTO races VALUES(?,?,?)",key)


def official(db, source, match, data):
    kind, stamp = match.groups()
    day = f"20{stamp[:2]}-{stamp[2:4]}-{stamp[4:]}"
    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        raw = archives.text(f.name)
    items = archives.program(raw) if kind == "B" else archives.results(raw)
    for (venue,race), value in items.items():
        key = (day,venue,race)
        add_race(db,key)
        if kind == "B":
            db.executemany("INSERT INTO entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           [(source,*key,lane,*entry) for lane,entry in value.items()])
        else:
            lanes, payouts, _ = value
            db.executemany("INSERT INTO finishes VALUES(?,?,?,?,?,?,?,?,?)",
                           [(source,*key,lane,*row) for lane,row in lanes.items()])
            db.executemany("INSERT INTO payouts VALUES(?,?,?,?,?,?,?)",
                           [(source,*key,market,"-".join(map(str,combo)),yen)
                            for market,values in payouts.items() for combo,yen in values.items()])


def quotes(db, source, path, data):
    obj = json.loads(gzip.decompress(data))
    meta = obj.get("metadata",{})
    day = meta.get("date") or obj["date"]
    for row in obj["races"]:
        key = day,int(row["venue"]),int(row["race"])
        add_race(db,key)
        observations = []
        if path.startswith("historical-odds/"):
            for market, series in row.get("series",{}).items():
                for item in series.get("observations",[]):
                    observations.append((market,"final" if item.get("final") else "minute_proxy",
                                         item.get("time"),meta.get("retrieved_at_utc"),
                                         meta.get("source"),item.get("odds",{})))
        else:
            for provider,snap in row.get("snapshots",{}).items():
                for market,odds in snap.get("odds",{}).items():
                    observations.append((market,"untimed",snap.get("observed_at"),None,provider,odds))
        db.executemany("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?)",
                       [(source,*key,*x[:-1],json.dumps(x[-1],separators=(",",":")))
                        for x in observations])


def ledger(db,source,data):
    rows = csv.DictReader(io.StringIO(gzip.decompress(data).decode("utf-8-sig")))
    for row in rows:
        venue,race = re.fullmatch(r"(.+?)(\d+)R",row["会場・R"]).groups()
        key = row["営業日"],archives.VENUES.index(venue)+1,int(race)
        add_race(db,key)
        for model,label in LABELS.items():
            value = lambda field: None if row[label+field]=="—" else int(row[label+field])
            db.execute("INSERT INTO ledger VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (source,*key,model,row["結果出目"],row[label+"予測・判定"],
                        value("投資額"),value("回収額"),row["v0.3出典"] if model=="M2" else "年間台帳"))


def project(db):
    db.executescript(SCHEMA)
    db.execute("CREATE INDEX IF NOT EXISTS input_by_digest ON inputs(sha,path)")
    rows = db.execute("""SELECT DISTINCT s.path,s.sha FROM sources s
        WHERE (lower(s.path) LIKE '%.lzh' OR s.path LIKE 'live/%.json'
               OR s.path LIKE 'historical-odds/%.json.gz' OR s.path LIKE 'alternate_untimed_odds/%.json.gz'
               OR s.path='annual_race_ledger.csv.gz')
        AND NOT EXISTS(SELECT 1 FROM inputs i WHERE i.sha=s.sha
          AND (i.path=s.path OR (lower(s.path) LIKE '%.lzh'
               AND substr(s.path,-length(i.path)-1)='/'||i.path)))
        ORDER BY s.path,s.sha""").fetchall()
    for path,sha in rows:
        arc = OFFICIAL.search(path)
        live = LIVE.fullmatch(path)
        odds = path.startswith(("historical-odds/","alternate_untimed_odds/")) and path.endswith(".json.gz")
        annual = path=="annual_race_ledger.csv.gz"
        if not (arc or odds or annual or live):
            continue
        # Equivalent official archives in multiple staging directories share the projection.
        name = Path(path).name if arc else path
        with db:
            record = db.execute("INSERT OR IGNORE INTO inputs(path,sha) VALUES(?,?)",(name,sha))
            if not record.rowcount:
                continue
            source = record.lastrowid
            if live:
                day,kind,venue,race = live.groups()
                key = day,int(venue),int(race)
                if not (1 <= key[1] <= 24 and 1 <= key[2] <= 12):
                    continue
                add_race(db,key)
                db.execute("INSERT INTO live_records VALUES(?,?,?,?,?)",(source,*key,kind))
            else:
                data = db.execute("SELECT payload FROM objects WHERE sha=?",(sha,)).fetchone()[0]
                if arc:
                    official(db,source,arc,data)
                elif odds:
                    quotes(db,source,path,data)
                elif annual:
                    ledger(db,source,data)
