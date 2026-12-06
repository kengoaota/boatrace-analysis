"""Check interrupted transaction recovery and explicit immutable-source conflict."""
import sqlite3
import tempfile
from pathlib import Path
from unified.archive import connect,ingest,verify


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        data=root/"data"
        data.mkdir()
        source=data/"original"
        source.write_bytes(b"immutable")
        path=root/"test.sqlite"
        db=connect(path)
        ingest(db,data,"one")
        db.execute("UPDATE objects SET payload=x'00'")
        db.close()
        db=connect(path)
        assert verify(db)=={"one":1}
        source.write_bytes(b"changed")
        try:
            ingest(db,data,"one")
        except ValueError:
            pass
        else:
            raise AssertionError("generation conflict accepted")
        assert verify(db)=={"one":1}
        db.close()
