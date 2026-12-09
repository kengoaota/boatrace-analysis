"""Carry a persisted official access cooldown across JST date boundaries."""
import json
import sys
import tempfile
import time
from datetime import date,timedelta
from pathlib import Path

def read(path):
    try:
        d=json.loads(path.read_text())
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError):return {}

def carry(root,day,now=None):
    now=time.time() if now is None else now
    target=root/day.isoformat()/'http_transport_state.json'
    current=read(target)
    candidates=[current]
    for folder in root.iterdir() if root.is_dir() else ():
        if not folder.is_dir():continue
        try:d=date.fromisoformat(folder.name)
        except ValueError:continue
        if d>day:continue
        for p in (folder/'http_transport_state.json',folder/'collector_status.json'):
            value=read(p)
            if p.name=='collector_status.json':value=value.get('transport',{})
            if isinstance(value,dict):candidates.append(value)
    def until(s):
        try:return float(s.get('pause_until_epoch',0) or 0)
        except (ValueError,TypeError):return 0
    best=max(candidates,key=until)
    if until(best)>now and until(best)>until(current):
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.tmp')
        # Preserve the current transport preference; only inherit the binding pause.
        tmp.write_text(json.dumps({**current,'pause_until_epoch':until(best),'reason':best.get('reason','inherited official access cooldown')}))
        tmp.replace(target)
    return max(until(best),until(current))

def test():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);y=root/'2026-12-09';y.mkdir()
        (y/'http_transport_state.json').write_text(json.dumps({'pause_until_epoch':200,'reason':'HTTP 403'}))
        t=date(2026,12,10);assert carry(root,t,100)==200
        assert read(root/'2026-12-10'/'http_transport_state.json')['reason']=='HTTP 403'
        assert carry(root,t,300)==200
    print('Cross-date source cooldown tests passed')

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:test()
    else:carry(Path(sys.argv[1]),date.fromisoformat(sys.argv[2]))
