"""Chronological historical benchmark, not the production X20 model.
Uses only verified previous-day normal results; no odds in probability estimation."""
import argparse,collections,csv,gzip,itertools,json,math,re,unicodedata
from pathlib import Path
ORD=list(itertools.permutations(range(1,7),3))
PAIRS=list(itertools.combinations(range(1,7),2))
def key(r):return r["day"],int(r["venue"]),int(r["race"])
def norm(s):return unicodedata.normalize("NFKC",s).strip()
def table(p):
    with p.open(newline="",encoding="utf-8-sig") as f:yield from csv.DictReader(f)
def num(s):
    s=norm(s)
    return int(s) if s.isdigit() else None
def metrics(rows):
    n=len(rows)
    return {"n":n,"mean_log_loss":sum(r["log_loss"] for r in rows)/n if n else None,"mean_brier":sum(r["brier"] for r in rows)/n if n else None,"axis_hit_pct":100*sum(r["axis_hit"] for r in rows)/n if n else None,"exclusion_hit_pct":100*sum(r["exclusion_hit"] for r in rows)/n if n else None}
def main(a):
    keys={key(r) for r in table(a.annual/"races.csv")}
    assert len(keys)==53796
    finish=collections.defaultdict(lambda:collections.defaultdict(set))
    for r in table(a.annual/"finishes.csv"):
        f=num(r["finish"]);l=num(r["lane"])
        if l in range(1,7):finish[key(r)][l].add(f)
    payout=collections.defaultdict(set)
    for r in table(a.annual/"payouts.csv"):
        if norm(r["market"])!="3連単":continue
        s=norm(r["combination"])
        if re.fullmatch(r"[1-6][-–－][1-6][-–－][1-6]",s):o=tuple(map(int,re.findall(r"[1-6]",s)))
        elif re.fullmatch(r"[1-6]{3}",s):o=tuple(map(int,s))
        else:continue
        y=num(r["yen"].replace(",",""))
        if len(set(o))==3 and y and y>0:payout[key(r)].add((o,y))
    valid={};bad=collections.Counter();months=collections.defaultdict(collections.Counter)
    for k in sorted(keys):
        m=months[k[0][:7]];m["annual"]+=1
        fs=finish[k]
        if set(fs)!=set(range(1,7)) or any(len(v)!=1 for v in fs.values()) or {next(iter(v)) for v in fs.values()}!=set(range(1,7)):
            bad["nonstandard_or_missing_finish"]+=1;m["nonstandard_or_missing_finish"]+=1;continue
        truth=tuple(sorted(fs,key=lambda l:next(iter(fs[l]))))[:3]
        ps=payout[k]
        if len(ps)!=1 or next(iter(ps))[0]!=truth:
            bad["missing_or_conflicting_payout"]+=1;m["missing_or_conflicting_payout"]+=1;continue
        valid[k]=truth;m["verified_normal"]+=1
    assert len(valid)>30000,("unexpected archive parsing coverage",len(valid),dict(bad))
    hist=collections.Counter();venue=collections.defaultdict(collections.Counter)
    byday=collections.defaultdict(list)
    for k,t in valid.items():byday[k[0]].append((k,t))
    scored=[];warm=0
    for d,day in sorted(byday.items()):
        # Fixed benchmark with no tuned parameters: venue frequencies shrunk toward national frequencies.
        # Before 30 calendar days of in-year history, explicitly mark warm-up.
        for k,t in day:
            m=months[d[:7]]
            if d<"2026-01-31":
                warm+=1;m["warmup"]+=1;continue
            v=venue[k[1]];total=sum(hist.values());vn=sum(v.values())
            national=[(hist[o]+1)/(total+120) for o in ORD]
            p=[(v[o]+120*q)/(vn+120) for o,q in zip(ORD,national)]
            assert abs(sum(p)-1)<1e-9
            pair=max(PAIRS,key=lambda z:sum(q for o,q in zip(ORD,p) if set(z)<=set(o)))
            ex=max(PAIRS,key=lambda z:sum(q for o,q in zip(ORD,p) if not set(z)&set(o)))
            i=ORD.index(t);s=sum(q*q for q in p)
            scored.append({"day":d,"venue":k[1],"race":k[2],"log_loss":-math.log(p[i]),"brier":1-2*p[i]+s,"axis_hit":set(pair)<=set(t),"exclusion_hit":not set(ex)&set(t)})
            m["scored"]+=1
        # Update only after all races on day have been evaluated.
        for k,t in day:hist[t]+=1;venue[k[1]][t]+=1
    assert len(scored)+warm+sum(bad.values())==len(keys)
    report={"research_only":True,"range":["2026-01-01","2026-12-12"],"annual_n":len(keys),"verified_normal":len(valid),"warmup":warm,"unscored":dict(bad),"benchmark":"chronological national/venue ordered finish frequencies; fixed shrinkage, no odds or same-day outcomes","overall":metrics(scored),"monthly":{m:{**dict(v),**metrics([r for r in scored if r["day"].startswith(m)])} for m,v in sorted(months.items())},"limitations":["Not a reproduction or replacement of the existing 8-ticket or X20 models. No bets, ticket optimization, estimated ROI, or production changes.","January 1-30 used only for warm-up due to unavailable verified 2025 inputs. Historical entries, exhibition, rider and exact preclose odds require separate reconstruction. Invalid/nonstandard races and unresolved refunds are not treated as losses.","Retrospective chronological benchmark, not proof of actual prior publication or prospective performance."]}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with gzip.open(a.out/"rows.json.gz","wt",encoding="utf8") as f:json.dump(scored,f,separators=(",",":"))
    print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("annual","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
