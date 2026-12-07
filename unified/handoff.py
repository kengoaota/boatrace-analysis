"""Compact, stable research-state fingerprint for ChatGPT readers."""
import hashlib
import json
from collections import Counter


def encode(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()


def compact(summary):
    learning=summary["learning"]
    state={"schema":1,"status":summary["status"],"through":summary["last"],
           "races":summary["counts"]["races"],"flat_roi_pct":{
               m:round(s["roi_percent"],2) if s["roi_percent"] is not None else None
               for m,s in summary["flat_stake"].items()},
           "learning_date":learning.get("date"),"settled":learning.get("settled"),
           "decisions":dict(Counter(learning.get("decisions",{}).values())),
           "missing_days":learning.get("missing_days"),"issues":summary["issues"]}
    state["research_questions"]=[q["reason"] for q in summary.get("research_questions",[])]
    state["detail_hash"]=hashlib.sha256(encode(summary)).hexdigest()
    return state


def changes(state,previous):
    if previous==state.get("detail_hash"):
        return {"changed":False}
    return state
