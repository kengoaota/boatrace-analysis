"""Descriptive annual gender/composition audit with official sex field.
No inferred sex, no individual ranking, no production predictions or bet selection."""
import collections as C
import ctypes
import datetime as dt
import hashlib
import json
import math
import re
import tempfile
import urllib.request
from pathlib import Path
from model import archives as ar
from nirentan_annual import git,read,obj,strict_k,START,END,PAIRS
from nirentan_december_backtest import load,matrix
from nirentan_market_balance import normalize

def unpack_bytes(path):
    h=ar.new();entry=ar.ptr()
    try:
        if ar.support(h)<0 or ar.opening(h,str(path).encode(),16384)<0 or ar.header(h,ctypes.byref(entry))<0:
            raise ValueError("invalid LZH")
        chunks=[];buf=ctypes.create_string_buffer(65536)
        while (n:=ar.contents(h,buf,len(buf)))>0:chunks.append(buf.raw[:n])
        if n<0:raise ValueError("invalid archive data")
        return b"".join(chunks)
    finally:ar.free(h)

def roster(path):
    rows={};conflicts=set();invalid=0
    for raw in unpack_bytes(path).splitlines():
        if not raw.strip():continue
        if len(raw)<49 or not re.fullmatch(rb"[0-9]{4}",raw[:4]) or raw[48:49] not in (b"1",b"2"):
            invalid+=1;continue
        n=int(raw[:4]);g="M" if raw[48:49]==b"1" else "F"
        if n in rows and rows[n]!=g:conflicts.add(n)
        rows[n]=g
    for n in conflicts:rows.pop(n,None)
    if len(rows)<1000 or len(conflicts)>0 or not 50<sum(x=="F" for x in rows.values())<600:
        raise ValueError("official roster layout/coverage validation failed")
    return rows,dict(total=len(rows),female=sum(x=="F" for x in rows.values()),invalid=invalid)

def download_rosters(tmp):
    maps=[];meta={}
    for label,file in (("2026H1","fan2510.lzh"),("2026H2","fan2604.lzh")):
        url="https://boatrace.jp/static_extra/pc_static/download/data/kibetsu/"+file
        req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
        with urllib.request.urlopen(req,timeout=45) as resp:raw=resp.read(5_000_001)
        if len(raw)>5_000_000:raise ValueError("roster too large")
        path=Path(tmp)/file;path.write_bytes(raw)
        rows,m=roster(path);maps.append(rows);meta[label]=dict(m,url=url,sha256=hashlib.sha256(raw).hexdigest())
    conflicts={k for k in maps[0].keys()&maps[1].keys() if maps[0][k]!=maps[1][k]}
    if conflicts:raise ValueError("conflicting official sex fields")
    return maps,meta

def ratio(c):
    n=c["n"]
    return dict(c,first_pct=100*c["first"]/n if n else None,
                second_pct=100*c["second"]/n if n else None,
                third_pct=100*c["third"]/n if n else None,
                top2_pct=100*(c["first"]+c["second"])/n if n else None)
def category(g):
    return "".join(g)

def main():
    refs=[git("rev-parse",r).decode().strip() for r in ("origin/boatrace-data","origin/research-archive")]
    indices={r:set(git("ls-tree","-r","--name-only",r,"raw").decode().splitlines()) for r in refs}
    counts=C.Counter();race_groups=C.defaultdict(C.Counter);boat_groups=C.defaultdict(C.Counter)
    pairs=C.defaultdict(C.Counter);triples=C.defaultdict(C.Counter);market=C.defaultdict(C.Counter)
    # Prior-day pooled reference stratified by frame, grade, national-win band, mixed/single-sex.
    base=C.defaultdict(C.Counter);adjusted=C.defaultdict(C.Counter)
    with tempfile.TemporaryDirectory() as tmp:
        rosters,meta=download_rosters(tmp)
        archive=Path(tmp)/"official.lzh"
        for i in range((END-START).days+1):
            day=str(START+dt.timedelta(days=i));d=dt.date.fromisoformat(day)
            def unpack(kind,parse):
                name=f"raw/{day}/{kind}{d:%y%m%d}.lzh"
                ref=next((r for r in refs if name in indices[r]),None)
                if not ref:return None
                b=read(ref,name);m=f"raw/{day}/manifest.json"
                if m in indices[ref]:
                    sha=obj(ref,m).get("files",{}).get(kind,{}).get("sha256")
                    if sha and hashlib.sha256(b).hexdigest()!=sha:raise ValueError("checksum "+name)
                archive.write_bytes(b);return parse(ar.text(archive))
            b=unpack("B",ar.program);k=unpack("K",ar.results)
            if b is None or k is None:counts["missing_archive_days"]+=1;continue
            odds_path=Path("baseline")/(day+".json.gz")
            odds=load(odds_path).get("races",{}) if odds_path.exists() else {}
            updates=C.defaultdict(C.Counter)
            for key,(lanes,pay,_) in k.items():
                counts["listed"]+=1
                if key not in b or ar.validate(b[key],lanes,pay)!="分析対象":
                    counts["unverified"]+=1;continue
                boats=b[key];counts["verified"]+=1
                roster_now=rosters[int(d.month>=7)]
                # Earlier official identity remains valid if missing from a later roster; never use a future roster.
                genders={l:roster_now.get(boats[l][0],rosters[0].get(boats[l][0]) if d.month>=7 else None) for l in range(1,7)}
                if any(x is None for x in genders.values()):counts["unknown_gender_races"]+=1;continue
                counts["classified"]+=1
                nf=sum(g=="F" for g in genders.values());mixed=0<nf<6
                t=tuple(l for pos in (1,2,3) for l,z in lanes.items() if z[1]==pos)
                if len(t)!=3:raise ValueError("unexpected verified result")
                comp=str(nf);typ="mixed" if mixed else "female_only" if nf==6 else "male_only"
                c=race_groups[comp];c.update(n=1,lane1_win=int(t[0]==1),female_first=int(genders[t[0]]=="F"),female_second=int(genders[t[1]]=="F"),female_third=int(genders[t[2]]=="F"))
                if genders[1]=="F":c.update(female_lane1_n=1,female_lane1_wins=int(t[0]==1))
                else:c.update(male_lane1_n=1,male_lane1_wins=int(t[0]==1))
                for l,g in genders.items():
                    finish=lanes[l][1]
                    for group in (f"{typ}/{g}",f"{typ}/{g}/lane{l}",f"{typ}/{g}/grade{boats[l][2]}"):
                        boat_groups[group].update(n=1,first=int(finish==1),second=int(finish==2),third=int(finish==3))
                    if mixed:
                        stratum=(l,boats[l][2],min(9,max(0,int(boats[l][3]))))
                        prior=base[stratum]
                        if prior["n"]>=50:
                            z=adjusted[g];z.update(n=1,first=int(finish==1),second=int(finish==2),third=int(finish==3),
                                expected_first=prior["first"]/prior["n"],expected_second=prior["second"]/prior["n"],expected_third=prior["third"]/prior["n"])
                        updates[stratum].update(n=1,first=int(finish==1),second=int(finish==2),third=int(finish==3))
                pairwin=category(genders[l] for l in t[:2]);triwin=category(genders[l] for l in t)
                pkeys=C.Counter(category(genders[l] for l in p) for p in PAIRS)
                import itertools
                tkeys=C.Counter(category(genders[l] for l in p) for p in itertools.permutations(range(1,7),3))
                for cat,n in pkeys.items():
                    for group in (typ+"/",f"female_count_{nf}/"):
                        pairs[group+cat].update(races=1,available_combinations=n,uniform_expected=n/30,actual=int(cat==pairwin))
                for cat,n in tkeys.items():
                    for group in (typ+"/",f"female_count_{nf}/"):
                        triples[group+cat].update(races=1,available_combinations=n,uniform_expected=n/120,actual=int(cat==triwin))
                q=matrix(odds.get(f"{key[0]:02}-{key[1]:02}",{}))
                if q is not None and mixed:
                    counts["mixed_complete_market"]+=1
                    pr=normalize(q);group_prob=C.Counter()
                    for p,val in pr.items():group_prob[category(genders[l] for l in p)]+=val
                    for cat,prob in group_prob.items():
                        market[cat].update(races=1,market_expected=prob,actual=int(cat==pairwin))
            for k,c in updates.items():base[k].update(c)
    res=dict(research_only=True,range=[str(START),str(END)],source_sha=refs,roster=meta,coverage=dict(counts),
        composition={k:dict(v) for k,v in race_groups.items()},boats={k:ratio(v) for k,v in boat_groups.items()},
        adjusted_mixed={k:dict(ratio(v),expected_first_pct=100*v["expected_first"]/v["n"],expected_second_pct=100*v["expected_second"]/v["n"]) for k,v in adjusted.items()},
        exacta_patterns={k:dict(v) for k,v in pairs.items()},trifecta_patterns={k:dict(v) for k,v in triples.items()},
        historical_market_mixed={k:dict(v,actual_pct=100*v["actual"]/v["races"],expected_pct=100*v["market_expected"]/v["races"]) for k,v in market.items()},
        limitations=["Official sex field only; unmatched races excluded, no guessed gender.",
          "Stratification controls frame, grade, national-win band only; not causal and not fully adjusted.",
          "Historical market timestamps unverified. No wager recommendations or live predictions.",
          "Weather, exhibition, actual course and weight are not jointly modeled in this stage."])
    Path("nirentan_gender_audit.json").write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
    for k in ("roster","coverage","composition","adjusted_mixed","historical_market_mixed"):
        print("GENDER_"+k.upper(),json.dumps(res[k]),flush=True)
    print("GENDER_MIXED_BOATS",json.dumps({k:v for k,v in res["boats"].items() if k in ("mixed/F","mixed/M")}),flush=True)
    print("GENDER_MIXED_EXACTA",json.dumps({k:v for k,v in res["exacta_patterns"].items() if k.startswith("mixed/")}),flush=True)
    print("GENDER_MIXED_TRIFECTA",json.dumps({k:v for k,v in res["trifecta_patterns"].items() if k.startswith("mixed/")}),flush=True)
if __name__=="__main__":main()
