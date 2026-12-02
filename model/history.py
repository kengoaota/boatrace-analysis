"""Build the pre-day feature history from matched official B/K races."""
from collections import defaultdict, deque
import gzip
import json
from pathlib import Path

from .archives import program, results, text, validate


def load_history(raw=None):
    seed = Path(__file__).with_name('history_seed.json.gz')
    payload = json.loads(gzip.decompress(seed.read_bytes())) if seed.exists() else {'through': '', 'riders': {}}
    history = defaultdict(lambda: deque(maxlen=20), {
        tuple(map(int, key.split('-'))): deque(values, maxlen=20)
        for key, values in payload['riders'].items()
    })
    through = payload['through']
    if raw:
        for b_path in sorted(Path(raw).rglob('B*.lzh'), key=lambda p: p.name):
            day = '20'+b_path.stem[1:]
            if day <= through:
                continue
            k_path = b_path.with_name('K'+b_path.name[1:])
            if not k_path.is_file():
                continue
            programs = program(text(b_path))
            for (venue, race), (lanes, pay, _) in sorted(results(text(k_path)).items()):
                boats = programs.get((venue, race), {})
                if validate(boats, lanes, pay) != '分析対象':
                    continue
                for lane, (registration, finish, course, start) in sorted(lanes.items()):
                    history[venue, registration].append((lane, finish, course, start))
            through = day
    return through, history


def create_seed(raw, output):
    through, history = load_history(raw)
    payload = {'through': through, 'riders': {f'{v}-{i}': list(rows) for (v, i), rows in sorted(history.items())}}
    Path(output).write_bytes(gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), mtime=0))
