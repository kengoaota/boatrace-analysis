"""Use the native paired-quote extractor, freezing exactly the arrays supplied to the replay."""
import gzip
import json
import os
from datetime import datetime
from pathlib import Path
import numpy as np
from scripts import replay_three_models as engine



def run():
    root=Path.cwd()
    pair_file=root/"external-pairs.json.gz"
    saved=pair_file.exists()
    pairs=json.loads(gzip.decompress(pair_file.read_bytes())) if saved else {}
    original=engine.archive_pair
    def archive_pair(public,day,cutoffs):
        if not saved:
            found=original(public,day,cutoffs)
            pairs[str(day)]=[[v,r,a.tolist(),b.tolist(),g,t.isoformat()] for (v,r),(a,b,g,t) in sorted(found.items())]
            return found
        return {(v,r):(np.array(a),np.array(b),g,datetime.fromisoformat(t))
                for v,r,a,b,g,t in pairs[str(day)]}
    engine.archive_pair=archive_pair
    result=engine.run(root/"raw",root/"historical-odds",Path(os.environ["UNIFIED_PREVIEWS"]),root/"live",
                      engine.read(root/"generations/v3.0/quant_v3_report.json")["weights"])
    # Use the native row representation. Verify against its presentation ledger independently.
    ledger=sorted(result.pop("ledger"),key=lambda row:row[:3])
    import csv
    from model.archives import VENUES
    with (root/"expected.csv").open(encoding="utf-8-sig",newline="") as f:
        expected=csv.reader(f)
        header=next(expected)
        count=0
        mismatch_count=0
        examples=[]
        from itertools import zip_longest
        for race,row in zip_longest(ledger,expected):
            if race is None or row is None:
                raise ValueError("M2/M3/M5 replay coverage differs")
            day,v,r,y,src,*xs=race
            fields=[day,VENUES[v-1]+str(r)+"R",y or "未確認"]
            fields.extend(" ".join(str(t) for t in x[:3] if t) for x in xs)
            fields.extend(str(t) if t is not None else "—" for x in xs for t in x[3:])
            fields.append(src)
            if row!=fields:
                mismatch_count+=1
                if len(examples)<3:
                    examples.append({"race":[day,v,r],"fields":[(h,a,b) for h,a,b in zip(header,row,fields) if a!=b]})
            count+=1
    if not saved:
        pair_file.write_bytes(gzip.compress(json.dumps(pairs,separators=(",",":")).encode(),mtime=0))
    print(json.dumps({"rows":count,"verified_races":count-mismatch_count,"mismatch_count":mismatch_count,"examples":examples,"fixed_external_pairs":sum(map(len,pairs.values()))}))


if __name__=="__main__":
    run()
