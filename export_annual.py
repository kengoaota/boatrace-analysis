"""Export the exact frozen v11 cohort; no fitting, prediction or wagering."""
import argparse, collections, csv, gzip, hashlib, io, json, math, re, sys, unicodedata
from datetime import date
from pathlib import Path

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    for k in ("source","primary","supplement","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    from model.archives import text,program,results,validate
    prior=json.loads((a.source/"research-odds-trajectory/annual-program-v6-6c3c473b10ce44ae634c7ec33b1474c7c3dfba10.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True,exist_ok=False)
    coverage=collections.Counter()
    boats_rows=[]; results_rows=[]; exclusions=[]; provenance={}
    def read(folder,kind,d,info,manifest):
        p=folder/f"{kind}{d:%y%m%d}.lzh"
        digest=sha(p)
        if info["verification"]=="manifest_sha_and_venue":
            m=manifest["files"][kind]
            if manifest.get("date")!=str(d) or m["filename"]!=p.name or digest!=m["sha256"]:
                raise ValueError("manifest mismatch "+str(p))
        elif digest!=info[kind+"_sha256"]:
            raise ValueError("frozen digest mismatch "+str(p))
        s=text(p);ls=s.splitlines()
        if not ls or ls[0].strip()!=f"START{kind}" or ls[-1].strip()!=f"FINAL{kind}":
            raise ValueError("archive boundary mismatch "+str(p))
        if info["verification"]!="manifest_sha_and_venue":
            z=unicodedata.normalize("NFKC",s)
            dates={date(int(y),int(m),int(day)) for y,m,day in re.findall(r"(?<!\d)(20\d{2})\s*(?:年|/|\.|-)\s*(\d{1,2})\s*(?:月|/|\.|-)\s*(\d{1,2})(?!\d)",z)}
            if dates!={d}:raise ValueError("archive date mismatch "+str(p))
        return s,digest
    for ds,info in sorted(prior["archive_provenance"].items()):
        d=date.fromisoformat(ds); folder=(a.primary if info["source"]=="primary" else a.supplement)/ds
        m=json.loads((folder/"manifest.json").read_text(encoding="utf-8")) if info["verification"]=="manifest_sha_and_venue" else None
        bt,bsha=read(folder,"B",d,info,m);kt,ksha=read(folder,"K",d,info,m)
        b,k=program(bt),results(kt)
        if m and ({v for v,r in b}!=set(m["files"]["B"]["venues"]) or {v for v,r in k}!=set(m["files"]["K"]["venues"])):
            raise ValueError("venue mismatch "+ds)
        if not m and not {v for v,r in k}<={v for v,r in b}:raise ValueError("venue mismatch "+ds)
        provenance[ds]={"source":info["source"],"verification":info["verification"],"B_sha256":bsha,"K_sha256":ksha}
        for (v,r),boats in sorted(b.items()):
            key={"date":ds,"venue":v,"race":r}
            coverage["program_races"]+=1
            reason="no_result" if (v,r) not in k else validate(boats,*k[v,r][:2])
            if reason!="分析対象":
                coverage["no_result" if reason=="no_result" else "excluded/"+reason]+=1
                exclusions.append(dict(key,reason=reason));continue
            lanes,pay,method=k[v,r]
            if any(not math.isfinite(float(row[3])) or not 0<=float(row[3])<=10 for row in boats.values()):
                coverage["invalid_national_rate"]+=1;exclusions.append(dict(key,reason="invalid_national_rate"));continue
            (first,second),yen=next(iter(pay["２連単"].items()))
            for lane,(reg,name,grade,n,local,motor,hull) in sorted(boats.items()):
                boats_rows.append(dict(key,lane=lane,registration=reg,grade=grade,national_win_rate=n,local_win_rate=local,motor_two_rate=motor,hull_two_rate=hull,archive_source=info["source"]))
            results_rows.append(dict(key,first=first,second=second,exacta_payout_yen=yen,finish_order="-".join(str(i) for i in sorted(lanes,key=lambda i:lanes[i][1])),winning_method=method,actual_courses="-".join(str(lanes[i][2]) for i in range(1,7)),actual_st_json=json.dumps([lanes[i][3] for i in range(1,7)])))
            coverage["valid_races"]+=1
    expected=prior["coverage"]["all"]["valid_races"]
    if coverage["valid_races"]!=expected or expected!=47587 or len(boats_rows)!=6*expected or len(results_rows)!=expected:
        raise ValueError("cohort count mismatch "+str(coverage))
    import pyarrow as pa
    import pyarrow.parquet as pq
    for name,rows in (("entries",boats_rows),("settlements",results_rows),("excluded",exclusions)):
        table=pa.Table.from_pylist(rows)
        pq.write_table(table,a.out/(name+".parquet"),compression="zstd")
        with gzip.open(a.out/(name+".csv.gz"),"wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    meta={"schema_version":1,"period":["2026-01-01","2026-12-15"],"cohort":"frozen v11 archive cohort; v8 additions separate and not included","source_commits":{"parser":"25c0db851903387cb20e1c147c144313bf089d0d","primary":"6c3c473b10ce44ae634c7ec33b1474c7c3dfba10","supplement":"fa0d89f7d3a8938b016013ac47758167c2659ceb"},"coverage":dict(coverage),"archive_provenance":provenance,"limitations":["Historical program fields; publication timestamps not independently verified.","Actual finish, winning method, actual course and actual ST are settlement-only, never same-race inputs.","Exhibition, timed odds, live predictions and additional 2160 races not in this base export.","No imputed data; no fitting or production changes."]}
    (a.out/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    (a.out/"SHA256SUMS").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(a.out.iterdir()) if f.is_file()),encoding="utf-8")
    print(json.dumps({"coverage":dict(coverage),"entry_rows":len(boats_rows),"settlement_rows":len(results_rows)},ensure_ascii=False))
if __name__=="__main__":main()
