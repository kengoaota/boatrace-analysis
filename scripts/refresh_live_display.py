"""Rebuild the live display packet immediately after odds integration."""
import sys
from datetime import datetime
from pathlib import Path

from model.next_races import publish
from model.runtime import JST

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: refresh_live_display.py LIVE_ROOT")
    root = Path(sys.argv[1])
    now = datetime.now(JST)
    print("updated" if publish(root / str(now.date()), now, None) else "unchanged")
