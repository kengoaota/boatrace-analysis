"""Stable read-only renderer for completed-race historical audit records.
No inference, ranking, ticket construction or prospective display.
"""
import argparse,json,re
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
VERSION="historical-audit-v1.0.0"
JST=timezone(timedelta(hours=9))
VENUES="桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split()
METHODS=("従来型","現行型","オッズなし従来型","オッズなし現行型","展示14型","柔軟市場・従来","柔軟市場・現行","A","B","C","D","E","F","G","H","K","N","O4","Q","T1","T2","T3","U","V","X20","J5","J7","ベイズ型")
SECTIONS=("除外①","除外②","同時除外","固定①","固定②","固定③","全4パターン","全24通り","固定2艇の組み合わせ","厳選8点","除外復活8点")
FIELDS=("3連単","3連複","3単的中率","3単回収率","3単的中R","3複的中率","3複回収率","3複的中R")
MISSING="未取得"
def cell(x):
    if x is None or x=="":return MISSING
    if isinstance(x,(dict,list,bool)):raise ValueError("Expected display scalar")
    return str(x).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("|","\\|").replace("\\n"," ").replace("\\r"," ")
def dt(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:raise ValueError("timestamp requires offset")
    return t
def validate(r,day):
    if r["date"]!=day or not re.fullmatch(r"(0[1-9]|1[0-9]|2[0-4])-(0[1-9]|1[0-2])",r["key"]):raise ValueError("race identity mismatch")
    cutoff=dt(r["cutoff"])
    if cutoff.astimezone(JST).date().isoformat()!=day or cutoff>=datetime.now(JST):raise ValueError("not a closed race")
    if r["result_status"]!="confirmed" or dt(r["result_fetched_at"])<cutoff:raise ValueError("confirmed post-cutoff result required")
    if r.get("source_calculated_at") is not None and dt(r["source_calculated_at"])>=cutoff:raise ValueError("late prediction")
    for m in r.get("methods",{}).values():
        if dt(m["calculated_at"])>=cutoff:raise ValueError("late method")
    for v in r.get("sections",{}).values():
        if dt(v["calculated_at"])>=cutoff:raise ValueError("late historical record")
    if not r.get("source_sha"):raise ValueError("source revision required")
def render(data):
    day=date.fromisoformat(data["date"]).isoformat()
    if day>=datetime.now(JST).date().isoformat():raise ValueError("historical days only")
    races=data["races"]
    for r in races:validate(r,day)
    if len({r["key"] for r in races})!=len(races):raise ValueError("duplicate race")
    lines=[f"# {day} 終了済みレース検証｜{VERSION}","保存済み記録の事後表示。新規予測・再選定なし。",""]
    for r in sorted(races,key=lambda x:(dt(x["cutoff"]),x["key"]))[:3]:
        v,n=map(int,r["key"].split("-"))
        lines += [f"## {VENUES[v-1]}{n}R｜締切{dt(r['cutoff']).astimezone(JST):%H:%M}","",f"確定結果：{cell(r.get('result'))}","", "| 項目 | 保存済み記録 |","|---|---|"]
        for k in SECTIONS[:6]:
            lines.append(f"| {k} | {cell(r.get('sections',{}).get(k,{}).get('value'))} |")
        lines += ["","| 方式 | "+" | ".join(FIELDS)+" |","|---|"+"---|"*len(FIELDS)]
        for k in METHODS:
            m=r.get("methods",{}).get(k)
            if m is None and k not in METHODS[:7]:continue
            lines.append("| "+k+" | "+" | ".join(cell((m or {}).get(f)) for f in FIELDS)+" |")
        lines += ["","| 組み合わせ記録 | 保存値 |","|---|---|"]
        for k in SECTIONS[6:]:lines.append(f"| {k} | {cell(r.get('sections',{}).get(k,{}).get('value'))} |")
        lines += ["",f"出典リビジョン：{cell(r['source_sha'])}","",f"注記：{cell(r.get('limitations'))}","","---",""]
    if not races:lines.append("照合済みレースなし")
    return "\n".join(lines)+"\n"
def main():
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args();s=render(json.loads(a.input.read_text(encoding="utf-8")))
    if a.out:a.out.write_text(s,encoding="utf-8")
    else:print(s,end="")
if __name__=="__main__":main()
