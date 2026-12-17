"""Recover only missing confirmed historical result pages via the existing public collector."""
import argparse,sys,json,shutil
from datetime import date,datetime,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect_live import result,write_json
def main():
    p=argparse.ArgumentParser()
    for name in ('live','cache','previous'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cache-only',action='store_true',help='Use existing saved results without external requests')
    a=p.parse_args();today=datetime.now(ZoneInfo('Asia/Tokyo')).date()
    start=date(2026,12,6);d=start;errors=[];saved=0
    while d<today:
        day=a.live/str(d);schedule=day/'schedule.json'
        if not schedule.exists():
            d+=timedelta(days=1);continue
        for key,r in sorted(json.loads(schedule.read_text())['races'].items()):
            if not r.get('result_posted') and r.get('status')!='result_posted':continue
            dst=day/'results'/f'{key}.json';cache=a.cache/str(d)/f'{key}.json';old=a.previous/str(d)/f'{key}.json'
            if dst.exists():continue
            if old.exists():
                dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,dst)
                cache.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,cache)
                continue
            if a.cache_only:continue
            v,n=map(int,key.split('-'))
            try:
                data=result(d,v,n)
                write_json(cache,data);write_json(dst,data);saved+=1
            except (OSError,ValueError) as e:
                errors.append(dict(day=str(d),key=key,error=str(e)[:300]))
        d+=timedelta(days=1)
    print(json.dumps(dict(saved=saved,errors=errors),ensure_ascii=False))
if __name__=='__main__':main()
