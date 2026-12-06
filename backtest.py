"""Reconcile archived flat-stake race ledgers against independent published totals."""
import json
from collections import defaultdict
from model.archives import VENUES
from unified.normalize import LABELS


def stats(rows):
    stake = paid = hits = bets = skipped = unavailable = high = drawdown = largest = 0
    for prediction, cost, returned in rows:
        if cost is None:
            unavailable += 1
        elif cost == 0:
            skipped += int("見送り" in prediction)
        else:
            stake += cost
            paid += returned
            bets += 1
            hits += int(prediction.endswith("○"))
            largest = max(largest,returned)
            high = max(high,paid-stake)
            drawdown = max(drawdown,high-(paid-stake))
    return dict(bets=bets,hits=hits,stake=stake,**{"return":paid},profit=paid-stake,
                roi_percent=100*paid/stake if stake else None,skips=skipped,unavailable=unavailable,
                rows=len(rows),hit_percent=100*hits/bets if bets else None,
                roi_ex_largest=100*(paid-largest)/stake if stake else None,
                drawdown_ledger_order=drawdown)


def reconcile(db,generation):
    def source(path):
        return db.execute("SELECT sha FROM sources WHERE generation=? AND path=?",(generation,path)).fetchone()[0]
    report=json.loads(db.execute("SELECT payload FROM objects WHERE sha=?",(source("three_model_report.json"),)).fetchone()[0])
    q="""SELECT day,venue,race,model,prediction,stake,paid FROM ledger
         JOIN inputs ON inputs.id=ledger.input WHERE inputs.sha=? ORDER BY day,venue,race"""
    rows=db.execute(q,(source("annual_race_ledger.csv.gz"),))
    groups=defaultdict(list)
    for day,venue,_,model,prediction,cost,paid in rows:
        for level,key in [("all","all"),("monthly",day[:7]),("venue",VENUES[venue-1])]:
            groups[level,key,model].append((prediction,cost,paid))
    summary={}
    for (level,key,model),items in groups.items():
        actual=stats(items)
        ref=report["annual_flat"][level]
        expected=(ref if level=="all" else ref[key])[LABELS[model]]
        if any(actual[k]!=v for k,v in expected.items()):
            raise ValueError(f"Ledger parity mismatch {level} {key} {model}")
        summary.setdefault(level,{}).setdefault(key,{})[model]=actual
    return summary
