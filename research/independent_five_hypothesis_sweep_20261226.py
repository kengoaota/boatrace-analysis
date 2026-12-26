#!/usr/bin/env python3
"""Fixed hypothesis sweep. Tune only on Dec 1-18; reserve Dec 19-25."""
import sys,json,subprocess
from pathlib import Path
script=Path(__file__).with_name("independent_five_exacta_20261226.py")
source=script.read_text()
configs={"base":(1.0,7.0),"lane_half":(.5,7.0),"lane_high":(1.5,7.0),"exhibition_weak":(1.0,3.0),"exhibition_strong":(1.0,12.0)}
# Run same validated program with variations in memory without rewriting sources.
for name,(lane,ex) in configs.items():
    s=source.replace('LANE=(0,1.25,.35,.15,-.1,-.35,-.6)',f'LANE=tuple(x*{lane} for x in (0,1.25,.35,.15,-.1,-.35,-.6))')
    s=s.replace('LANE[c]+7*(mean-t)',f'LANE[c]+{ex}*(mean-t)')
    cmd=[sys.executable,"-c",s,"--root",sys.argv[1]]
    p=subprocess.run(cmd,text=True,capture_output=True,check=True)
    report=json.loads(p.stdout)
    print(json.dumps({"hypothesis":name,"coverage":report["coverage"],"same_races":report["same_races"],"mean_jaccard":report["mean_jaccard"]},ensure_ascii=False),flush=True)
