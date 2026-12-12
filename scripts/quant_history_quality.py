"""Narrow, explicit exception for four known missing historical entry records."""
FULL="verified_saved_history"
PARTIAL="coverage_limited_saved_history"
BLOCK="blocked_incomplete_history"
REASON="no verified cached entry; do not retry refused historical racelist automatically"
ALLOWED={("2026-12-08",k) for k in ("10-01","10-02","14-01","14-02")}
def missing_records(days):
    return sorted([str(d["day"]),str(k),str(reason)] for d in days for k,reason in d.get("missing",[]))
def classify(records):
    if not records:return FULL
    try:
        pairs={(d,k) for d,k,reason in records if reason==REASON}
        if len(records)==len(pairs) and pairs<=ALLOWED:return PARTIAL
    except (TypeError,ValueError):pass
    return BLOCK
def history_status(manifest,state,through):
    if not manifest.get("days"):return BLOCK
    records=missing_records(manifest["days"])
    quality=classify(records)
    if quality==BLOCK or manifest.get("status")!=quality:return BLOCK
    if manifest.get("history_through")!=through or state.get("history_through")!=through:return BLOCK
    if not manifest.get("source_commit") or state.get("source_commit")!=manifest["source_commit"]:return BLOCK
    if quality==PARTIAL and (state.get("history_status")!=quality or state.get("history_missing")!=records or manifest.get("history_missing")!=records):return BLOCK
    if not isinstance(state.get("histories"),list) or not state["histories"]:return BLOCK
    return quality
