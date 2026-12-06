"""Memoize successful deterministic research by source fingerprints, retain failed attempts."""
import hashlib
import json


def cached(db,task,inputs,calculate):
    db.execute("""CREATE TABLE IF NOT EXISTS experiments(
      id INTEGER PRIMARY KEY,task TEXT,signature TEXT,state TEXT,result TEXT,
      created_utc TEXT DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS successful_experiment ON
      experiments(task,signature) WHERE state='verified'""")
    signature=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    row=db.execute("SELECT result FROM experiments WHERE task=? AND signature=? AND state='verified'",
                   (task,signature)).fetchone()
    if row:
        return json.loads(row[0])
    try:
        value=calculate()
        state,payload="verified",json.dumps(value,allow_nan=False,ensure_ascii=False)
    except Exception as error:
        with db:
            db.execute("INSERT INTO experiments(task,signature,state,result) VALUES(?,?,?,?)",
                       (task,signature,"failed",str(error)))
        raise
    with db:
        db.execute("INSERT INTO experiments(task,signature,state,result) VALUES(?,?,?,?)",
                   (task,signature,state,payload))
    return value
