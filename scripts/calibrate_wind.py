"""Pair official historical result arrows with wind direction from K archives."""
import sys
from pathlib import Path
from datetime import date, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collect_live import request, write_json, JST
from model.wind import calibrate

def fetch_pair(sample):
    venue,direction,day,race,speed,wave=sample
    try:
        page,received,url=request('raceresult',day,venue,race)
        box=page.select_one('.weather1_bodyUnit.is-windDirection .weather1_bodyUnitImage')
        if box is None:
            return None
        code=next((re.fullmatch(r'is-wind([1-9]|1[0-6])',c) for c in box.get('class',[])
                   if re.fullmatch(r'is-wind([1-9]|1[0-6])',c)),None)
        weather=page.select_one('.weather1')
        text=(weather or page).get_text(' ',strip=True)
        s=re.search(r'風速\s*(\d+(?:\.\d+)?)\s*m',text)
        w=re.search(r'波高\s*(\d+(?:\.\d+)?)\s*cm',text)
        if code is None or not s or not w or float(s[1])!=speed or float(w[1])!=wave:
            return None
        return {'venue':venue,'direction':direction,'day':day.isoformat(),'race':race,
                'speed':speed,'wave':wave,'code':int(code[1]),'source':url,
                'archive':f'K{day:%y%m%d}.lzh','fetched_at':received.isoformat()}
    except (OSError,ValueError) as exc:
        print(f'{day} {venue}/{race}: {exc}',flush=True)
        return None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    samples=[]
    for line in (Path(__file__).with_name('wind_samples.txt')).read_text().splitlines():
        venue,values=line.split(':')
        for row in values.split(','):
            d,day,r,s,w=map(int,row.split('/'))
            samples.append((int(venue),d,datetime.strptime(str(day),'%y%m%d').date(),r,s,w))
    # Start with Shimonoseki, then other venues; four concurrent requests.
    samples.sort(key=lambda x:(x[0]!=19,x[0]))
    observations=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch_pair,x) for x in samples]):
            if row:=future.result():
                observations.append(row)
    observations.sort(key=lambda r:(r['venue'],r['day'],r['race']))
    venues={str(v):calibrate([r for r in observations if r['venue']==v]) for v in range(1,25)}
    payload={'schema':'wind-archive-pairs-v1','archive_through':max(x[2] for x in samples).isoformat(),
             'generated_at':datetime.now(JST).isoformat(),'source':'official K archive sectors paired with official historical result-page wind arrows, identical speed and wave',
             'venues':venues,'evidence':observations}
    if not observations or not any(x['mapping'] for x in venues.values()):
        raise SystemExit('No verified mappings: do not publish')
    write_json(args.output,payload)
    for v,x in venues.items():
        print(f'{v}: {x["observations"]} pairs, {len(x["mapping"])} codes',flush=True)
    print(f'Shimonoseki code 5: {venues["19"]["mapping"].get("5","UNVERIFIED")}',flush=True)
if __name__=='__main__':
    main()
