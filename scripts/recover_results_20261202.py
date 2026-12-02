import sys,json
from pathlib import Path
from datetime import date
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect_live import request,race_index,result,write_json
from scheduled_live import schedule
from model.runtime import audit
from model.score_day import write_day
from scheduled_live import read

root=Path(sys.argv[1])/'2026-12-02'
day=date.fromisoformat(root.name)
previous=read(root/'schedule.json',{}).get('races',{})
active=schedule(root,day,previous)
pending={k:r for k,r in active.items() if r.get('status')=='result_posted' and not (root/'results'/f'{k}.json').is_file()}
errors={}
with ThreadPoolExecutor(max_workers=3) as pool:
    futures={pool.submit(result,day,r['venue'],r['race']):k for k,r in pending.items()}
    for f in as_completed(futures):
        k=futures[f]
        try:write_json(root/'results'/f'{k}.json',f.result())
        except (OSError,ValueError) as e:errors[k]=str(e)
saved={p.stem:json.loads(p.read_text())['status'] for p in (root/'results').glob('*.json')}
missing=sorted(set(active)-set(saved))
summary={'date':root.name,'scheduled':len(active),'confirmed':sum(v=='confirmed' for v in saved.values()),'cancelled':sum(v=='cancelled' for v in saved.values()),'saved':len(saved),'missing':missing,'errors':errors}
write_json(root/'result_recovery.json',summary)
write_day(root)
write_json(root/'manifest_timed.json',audit(root,active,errors))
print(json.dumps(summary,ensure_ascii=False))
raise SystemExit(bool(missing or errors))
