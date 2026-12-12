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

def confirmed_nonstandard(raw,reason):
    """Explicit official result evidence only; call after identity/time checks."""
    import unicodedata,re
    if raw.get("status")!="confirmed":return False
    norm=lambda s:unicodedata.normalize("NFKC",str(s)).strip()
    tables=raw.get("tables",[])
    refund=set()
    ranks={}
    special=False
    for table in tables:
        if not table or not table[0]:continue
        header=norm(table[0][0])
        if header=="着":
            for row in table[1:]:
                if len(row)<3:continue
                lane=norm(row[1])
                if lane not in "123456" or len(lane)!=1:continue
                if lane in ranks:return False
                ranks[lane]=norm(row[0])
        elif header=="返還":
            for row in table[1:]:
                refund.update(re.findall("[1-6]",norm(" ".join(map(str,row)))))
        elif header=="勝式":
            for row in table[1:]:
                if len(row)>=3 and norm(row[1]) in ("特払","不成立"):
                    amount=re.sub("[^0-9]","",norm(row[2]))
                    if amount and int(amount)>0:special=True
    if set(ranks)!=set("123456"):return False
    if reason=="6艇の通常着順なし":
        abnormal={lane for lane,rank in ranks.items() if rank in ("F","L","欠")}
        return bool(abnormal and abnormal<=refund)
    if reason=="7券種の通常払戻未照合":
        return special
    return False
