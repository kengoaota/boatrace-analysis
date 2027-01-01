"""Optional, independent 3T reference from a frozen pre-forecast snapshot."""
from datetime import timedelta
from x20_turn_input import valid,ts,ordered,TRIPLES


def reference(doc,k,cut,at,saved,slot):
    try:
        planned=cut-timedelta(minutes=slot)
        if not (slot in (8,9) and doc["slot"]==slot and ts(doc["deadline"])==cut
                and ts(doc["planned_at"])==planned and 0<saved<=at.timestamp()):
            return
        p=doc["pages"]["odds3t"]
        url=f"https://www.boatrace.jp/owpc/pc/race/odds3t?hd={cut:%Y%m%d}&jcd={k[:2]}&rno={int(k[-2:])}"
        if (p["page"]!="odds3t" or p["source"]!=url or not valid(p,cut,at)
                or not p["matrix_complete"] or p["valid_quotes"]!=120 or p["expected_quotes"]!=120):
            return
        f,pub=ts(p["fetched_at"]),ts(p["publisher_at"])
        if not (planned<=f<=planned+timedelta(seconds=60) and f.timestamp()<=saved
                and planned-timedelta(minutes=1)<=pub<=f and ts(p["planned_at"])==planned):
            return
        raw=p["odds"]
        if (len(raw)!=120 or any(type(v) not in (int,float) or v>99999 or round(v,1)!=v for v in raw.values())
                or any("-".join(t) not in raw for t in TRIPLES)):
            return
        book={t:raw["-".join(t)] for t in TRIPLES}
        if ordered(book,TRIPLES):
            return dict(slot=slot,observed=saved,fetched=f.timestamp(),published=pub.timestamp(),odds=book)
    except (KeyError,ValueError,AttributeError,TypeError,OverflowError):
        return


def latest(root,read,stamps,d,k,cut,m):
    at=cut-timedelta(minutes=m)
    for slot in ((8,9) if m==5 else (9,)):
        path=f"live/{d}/timed/{k}/{cut:%H%M}-{slot:02d}.json"
        saved=stamps.get(path)
        if saved and 0<saved<=at.timestamp():
            ref=reference(read(root/path),k,cut,at,saved,slot)
            if ref:
                return ref
