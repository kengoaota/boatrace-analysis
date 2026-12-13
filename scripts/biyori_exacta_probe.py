"""Single-race public UI audit of explicit exacta history; no inferred odds."""
import datetime as dt
import itertools,json,math,re,time,urllib.robotparser
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
BASE="https://kyoteibiyori.com"
AGENT="HistoricalOddsResearch/1.0"
URL=BASE+"/race_shusso.php?hiduke=20261213&place_no=23&race_no=11&slider=6"
EXPECTED={f"{a}-{b}" for a,b in itertools.permutations(range(1,7),2)}
def lane(c):
    m=re.fullmatch(r"course([1-6])",c["cls"].strip())
    return m[1] if m and c["text"].strip()==m[1] else None
def parse(rows):
    first=None;slots=[];out={}
    for row in rows:
        if not row:continue
        if lane(row[0]) and any(re.search(r"\d+\s*分前",c["text"]) for c in row[1:]):
            first=lane(row[0]);slots=[]
            for c in row[1:]:
                m=re.fullmatch(r"(30|20|15|10|5)\s*分前",c["text"].strip())
                slots.append(m[1] if m else None)
            if len(set(s for s in slots if s))!=sum(s is not None for s in slots):raise ValueError("duplicate time labels")
            continue
        if not first or not slots or not lane(row[0]) or len(row)!=len(slots)+1:continue
        second=lane(row[0]);key=f"{first}-{second}"
        if key not in EXPECTED:continue
        for slot,c in zip(slots,row[1:]):
            if not slot:continue
            try:v=float(c["text"].replace(",",""))
            except ValueError:continue
            if not math.isfinite(v) or v<1:continue
            q=out.setdefault(slot,{})
            if key in q:raise ValueError("duplicate exacta combination")
            q[key]=v
    return out
def main():
    rp=urllib.robotparser.RobotFileParser(BASE+"/robots.txt");rp.read()
    if not rp.can_fetch(AGENT,URL):raise SystemExit("robots restriction; stopped")
    rate=rp.request_rate(AGENT) or rp.request_rate("*")
    floor=max(2.,float(rp.crawl_delay(AGENT) or rp.crawl_delay("*") or 0),rate.seconds/rate.requests if rate else 0)
    report={"date":"2026-12-13","venue":23,"race":11,"source_url":URL,"quality":"source_relative_label_only","status":"not_verified","steps":[]}
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page(user_agent=AGENT)
        events=[]
        page.on("response",lambda r:events.append(r.status) if urlsplit(r.url).hostname in ("kyoteibiyori.com","www.kyoteibiyori.com") and (r.status in (401,403,429,451) or r.status>=500 and r.request.resource_type in ("document","xhr","fetch")) else None)
        def check():
            if events:raise RuntimeError("HTTP restriction or server failure; stopped: "+str(events))
        def wait():
            page.wait_for_timeout(int(floor*1000));check()
        def click(label):
            loc=page.get_by_text(label,exact=True)
            visible=[loc.nth(i) for i in range(loc.count()) if loc.nth(i).is_visible()]
            if not visible:return False
            visible[0].click(timeout=8000);wait();report["steps"].append(label);return True
        r=page.goto(URL,wait_until="domcontentloaded",timeout=30000)
        if not r or r.status>=400:raise RuntimeError("document unavailable; stopped")
        wait()
        click("オッズ一覧")
        # Select only explicit visible exacta controls. No hidden endpoint discovery.
        chosen=next((s for s in ("2連単","２連単","2連単・2連複","２連単・２連複") if click(s)),None)
        if chosen:
            report["market_control"]=chosen
            history=click("オッズ履歴")
            if history:
                tables=page.locator("table.odds_table:visible").evaluate_all("""ts=>ts.map(t=>Array.from(t.rows).map(r=>Array.from(r.cells).map(c=>({text:c.innerText.trim(),rowSpan:c.rowSpan,colSpan:c.colSpan,cls:c.className}))))""")
                report["visible_tables"]=[{"rows":len(t),"time_labels":sorted({c["text"] for row in t for c in row if re.fullmatch(r"(30|20|15|10|5)\\s*分前",c["text"].strip())}),"head":t[:2]} for t in tables]
                # Combined exacta/quinella controls require explicit standalone exacta selection.
                if chosen in ("2連単","２連単"):
                    parsed=[parse(t) for t in tables if len(t)==36]
                    parsed=[q for q in parsed if q and any(set(v)==EXPECTED for v in q.values())]
                    if len(parsed)==1:
                        report["odds"]={s:v for s,v in parsed[0].items() if set(v)==EXPECTED}
                        report["status"]="complete_source_label_matrix"
        report["retrieved_at"]=dt.datetime.now(dt.timezone.utc).isoformat()
        check();browser.close()
    Path("biyori-exacta-probe.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print("BIYORI_EXACTA_PROBE",json.dumps({k:v for k,v in report.items() if k!="odds"},ensure_ascii=False),flush=True)
    print("BIYORI_EXACTA_COMPLETE_SLOTS",list(report.get("odds",{})),flush=True)
if __name__=="__main__":main()
