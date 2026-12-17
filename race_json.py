"""Read-only, per-worker cache for atomically replaced JSON files."""
from collections import OrderedDict
import json
from pathlib import Path
from threading import Lock

_cache = OrderedDict()
_lock = Lock()
_bytes = 0
# Bound both the number of paths and their combined encoded size. A full
# 24-venue summary can touch more than 2,000 small files per pass.
_budget = 32 * 1024 * 1024


def revision_entry(root, key, deadline):
    """A change of cutoff must never replace the original race card."""
    return root / "entry_revisions" / key / f"{deadline:%H%M}.json"


def read_json(path, default=None):
    """Borrow a read-only value. Keep only the newest revision for each path."""
    global _bytes
    try:
        path = Path(path)
        st = path.stat()
        revision = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        with _lock:
            hit = _cache.get(path)
            if hit and hit[0] == revision:
                _cache.move_to_end(path)
                return hit[1]
        data = json.loads(path.read_bytes())
        if st.st_size > _budget:
            return data
        with _lock:
            old = _cache.pop(path, None)
            if old:
                _bytes -= old[0][1]
            _cache[path] = (revision, data)
            _bytes += st.st_size
            while len(_cache) > 3072 or _bytes > _budget:
                _bytes -= _cache.popitem(last=False)[1][0][1]
        return data
    except (FileNotFoundError, NotADirectoryError):
        return default
