"""Annual fixed program-field reference audit. No fitting or live predictions."""
import argparse, collections, hashlib, json, math, sys, re, unicodedata
from datetime import date,timedelta
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.archives import text, program, results, validate
from entry_market_reference_audit import fixed_models
from odds_trajectory_research import load,PAIRS

def checked_file(folder,kind,day,manifest):
    m=manifest["files"][kind]
    name=f"{kind}{day:%y%m%d}.lzh"
    if manifest.get("date")!=str(day) or m["filename"]!=name:
        raise ValueError("manifest date/name mismatch")
    p=folder/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=m["sha256"]:
        raise ValueError("manifest SHA mismatch")
    s=text(p)
    ls=s.splitlines()
    if not ls or ls[0].strip()!=f"START{kind}" or ls[-1].strip()!=f"FINAL{kind}":
        raise ValueError("archive boundary mismatch")
    return s

def supplemental_file(folder,kind,day):
    p=folder/f"{kind}{day:%y%m%d}.lzh"
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    s=text(p)
    ls=s.splitlines()
    if not ls or ls[0].strip()!=f"START{kind}" or ls[-1].strip()!=f"FINAL{kind}":
        raise ValueError("archive boundary mismatch")
    # Verify document's own dates; do not trust filename alone.
    z=unicodedata.normalize("NFKC",s)
    dates=set()
    for y,m,d in re.findall(r"(?<!\d)(20\d{2})\s*(?:年|/|\.|-)\s*(\d{1,2})\s*(?:月|/|\.|-)\s*(\d{1,2})(?!\d)",z):
        dates.add(date(int(y),int(m),int(d)))
    if dates!={day}:raise ValueError("supplemental internal date not verified")
    return s,digest

def tie_score(p,win):
    """Expected fractional top-five capture under unbiased boundary ties."""
    v=p[win]
    gt=sum(x>v and not math.isclose(x,v,rel_tol=1e-12,abs_tol=1e-15) for x in p.values())
    eq=sum(math.isclose(x,v,rel_tol=1e-12,abs_tol=1e-15) for x in p.values())
    return max(0,min(1,(5-gt)/eq)),1+gt+(eq-1)/2

def accum(c,p,win,yen):
    hit,rank=tie_score(p,win)
    c["n"]+=1;c["expected_hits"]+=hit;c["rank_sum"]+=rank
    c["logloss_sum"]-=math.log(max(p[win],1e-15))
    c["brier_sum"]+=sum((p[k]-(k==win))**2 for k in PAIRS)
    c["expected_paid"]+=hit*yen
    c["largest_expected_paid"]=max(c["largest_expected_paid"],hit*yen)

def summarize(c):
    n=c["n"]
    if not n:return {"n":0}
    return dict(n=n,expected_hits=round(c["expected_hits"],3),
        expected_hit_pct=round(100*c["expected_hits"]/n,3),
        mean_winner_rank=round(c["rank_sum"]/n,4),
        mean_logloss=round(c["logloss_sum"]/n,6),
        mean_brier=round(c["brier_sum"]/n,6),
        virtual_stake=500*n,expected_virtual_paid=round(c["expected_paid"],2),
        expected_roi_pct=round(100*c["expected_paid"]/(500*n),3),
        expected_roi_without_largest=round(100*(c["expected_paid"]-c["largest_expected_paid"])/(500*n),3))

def run(root,start,end,supplement=None):
    coverage=collections.defaultdict(collections.Counter)
    scores=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    missing=[];bad={};d=start;provenance={}
    while d<=end:
        day=d;d+=timedelta(days=1);folder=root/str(day)
        month=f"month/{day:%Y-%m}"
        scopes=("all",month)
        for s in scopes:coverage[s]["calendar_days"]+=1
        source="primary"
        if not folder.exists() and supplement and (supplement/str(day)).exists():
            folder=supplement/str(day)
            source="supplement"
        if not folder.exists():
            missing.append(str(day))
            for s in scopes:coverage[s]["missing_archive_days"]+=1
            continue
        try:
            manifest=load(folder/"manifest.json")
            if source=="primary" or manifest:
                b=program(checked_file(folder,"B",day,manifest))
                k=results(checked_file(folder,"K",day,manifest))
                if set(v for v,r in b)!=set(manifest["files"]["B"]["venues"]):raise ValueError("program venue mismatch")
                if set(v for v,r in k)!=set(manifest["files"]["K"]["venues"]):raise ValueError("result venue mismatch")
                provenance[str(day)]={"source":source,"verification":"manifest_sha_and_venue"}
            else:
                btext,bsha=supplemental_file(folder,"B",day)
                ktext,ksha=supplemental_file(folder,"K",day)
                b=program(btext);k=results(ktext)
                if not set(v for v,r in k)<=set(v for v,r in b):raise ValueError("supplemental result venue mismatch")
                provenance[str(day)]={"source":source,"verification":"internal_date_boundary_and_race_identity","B_sha256":bsha,"K_sha256":ksha}
            if not b or not k:raise ValueError("empty archive parse")
        except (OSError,KeyError,TypeError,ValueError) as e:
            bad[str(day)]=str(e)
            for s in scopes:coverage[s]["invalid_archive_days"]+=1
            continue
        scopes+=(f"source/{source}",)
        for s in scopes:coverage[s]["verified_archive_days"]+=1
        for (v,r),boats in b.items():
            local=scopes+(f"venue/{v:02}",)
            for s in local:coverage[s]["program_races"]+=1
            if (v,r) not in k:
                for s in local:coverage[s]["no_result"]+=1
                continue
            lanes,pay,_=k[v,r]
            reason=validate(boats,lanes,pay)
            if reason!="分析対象":
                for s in local:coverage[s]["excluded/"+reason]+=1
                continue
            data={i:(row[0],float(row[3])) for i,row in boats.items()}
            if any(not math.isfinite(row[1]) or not 0<=row[1]<=10 for row in data.values()):
                for s in local:coverage[s]["invalid_national_rate"]+=1
                continue
            win,yen=next(iter(pay["２連単"].items()))
            win="-".join(map(str,win))
            for s in local:
                coverage[s]["valid_races"]+=1
                for model,p in fixed_models(data).items():accum(scores[s][model],p,win,yen)
        for v,r in set(k)-set(b):
            for s in scopes+(f"venue/{v:02}",):coverage[s]["result_without_program"]+=1
    return dict(policy="annual-fixed-program-reference-v2",retrospective=True,production_eligible=False,
        period=[str(start),str(end)],coverage={s:dict(c) for s,c in coverage.items()},
        metrics={s:{m:summarize(c) for m,c in q.items()} for s,q in scores.items()},
        missing_archive_dates=missing,invalid_archive_dates=bad,archive_provenance=provenance,
        limitations=["Official archived program fields only, actual first publication timestamp not verified.",
            "No odds, same-day results, or fitted parameters used as prediction inputs.",
            "Full six-boat normal settlement required; missing dates and exceptional races not imputed.",
            "Uniform and other probability ties use expected fractional top-five capture, not lane-order tie-breaking; virtual amounts are expectations.",
            "Calendar-day coverage not equivalent to all scheduled race coverage on missing archive dates.",
            "Supplemental archive with no manifest uses internal dates and archive boundaries plus identity/settlement checks; SHA recorded at audit, not an independent official checksum. Sources are reported separately."])

def selftest():
    p={k:1/30 for k in PAIRS}
    h,r=tie_score(p,"1-2")
    assert abs(h-1/6)<1e-10 and r==15.5
    assert tie_score(dict(p,**{"1-2":.8}),"1-2")== (1,1)
    print("annual reference tie tests passed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--start",type=date.fromisoformat,required=True)
    p.add_argument("--end",type=date.fromisoformat,required=True)
    p.add_argument("--source-sha",required=True)
    p.add_argument("--supplement",type=Path)
    p.add_argument("--supplement-sha")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();selftest()
    report=run(a.root,a.start,a.end,a.supplement);report["source_commit"]=a.source_sha
    report["supplement_commit"]=a.supplement_sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"coverage":report["coverage"].get("all",{}),"metrics":report["metrics"].get("all",{}),"invalid_dates":len(report["invalid_archive_dates"])},ensure_ascii=False))
