"""Restore a vetted subset of one immutable Git snapshot from the unified DB."""
import hashlib
from pathlib import Path


def restore(db,generation,target,pattern,strip=False):
    count=0
    for path,sha,raw in db.execute("""SELECT path,sha,payload FROM sources JOIN objects USING(sha)
        WHERE generation=? AND path GLOB ? ORDER BY path""",(generation,pattern)):
        relative=Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid snapshot path")
        if hashlib.sha256(raw).hexdigest()!=sha:
            raise ValueError("Source hash mismatch")
        out=target/(relative.name if strip else relative)
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(raw)
        count+=1
    return count
