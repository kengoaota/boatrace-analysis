"""Verified conversion of screen-relative arrows to archive wind sectors."""
import math
import json
import re
from pathlib import Path

def calibrate(rows):
    # A 16-position clockwise arrow wheel, with unknown venue orientation.
    # A rotation is accepted only when ALL paired archive observations agree.
    # Do not infer if fewer than four distinct arrows or three sectors/dates.
    distinct={r['code'] for r in rows}
    sectors={r['direction'] for r in rows}
    days={r['day'] for r in rows}
    offsets=[]
    if len(distinct)>=4 and len(sectors)>=3 and len(days)>=3:
        offsets=[k for k in range(16) if all(
            ((r['code']-1+k)%16)//2==r['direction'] for r in rows)]
    mapping={}
    for code in range(1,17):
        direct=[r for r in rows if r['code']==code]
        values={r['direction'] for r in direct}
        if len(values)==1 and len({r['day'] for r in direct})>=2:
            mapping[str(code)]=next(iter(values))
        elif offsets:
            choices={((code-1+k)%16)//2 for k in offsets}
            if len(choices)==1:
                mapping[str(code)]=next(iter(choices))
    return {'mapping':mapping,'offset_candidates':offsets,'observations':len(rows),
            'distinct_codes':len(distinct),'distinct_sectors':len(sectors)}

def model_weather(root, venue, race, preview):
    if race==1:
        return (0,0,0), 'opening_race_training_default'
    if not preview or f'{race-1}R時点' not in (preview.get('weather_source_label') or ''):
        return None, 'previous_race_weather_missing'
    met=preview.get('weather',{})
    speed,wave=met.get('wind_m_s'),met.get('wave_cm')
    if speed is None or wave is None:
        return None, 'wind_speed_or_wave_missing'
    if speed==0:
        return (0,wave,0), 'calm'
    code=re.fullmatch(r'is-wind([1-9]|1[0-6])',met.get('wind_direction_css') or '')
    path=root.parent/'wind_calibration.json'
    if not code or not path.is_file():
        return None, 'physical_wind_direction_not_calibrated'
    payload=json.loads(path.read_text())
    if payload.get('schema')!='wind-archive-pairs-v1':
        return None, 'wind_calibration_schema_unverified'
    through=payload.get('archive_through','')
    if not through or through>=root.name:
        return None, 'wind_calibration_not_available_before_race_day'
    sector=payload.get('venues',{}).get(str(venue),{}).get('mapping',{}).get(code[1])
    if not isinstance(sector,int) or not 0<=sector<=7:
        return None, 'physical_wind_direction_not_calibrated'
    return (speed,wave,sector*math.pi/4), 'verified_archive_wind_sector'

def reference_weather(root, venue, race, preview):
    """Keep observed speed/waves; use no directional effect in the official model.
    Do not invent north or any other direction. Retain the arrow/verified sector
    as metadata only; unavailable direction cannot stop inference.
    """
    if race==1:
        return (0,0,None), 'opening_race_training_default', None
    if not preview or f'{race-1}R時点' not in (preview.get('weather_source_label') or ''):
        return None, 'previous_race_weather_missing', None
    met=preview.get('weather',{})
    speed,wave=met.get('wind_m_s'),met.get('wave_cm')
    if speed is None or wave is None:
        return None, 'wind_speed_or_wave_missing', None
    try:
        physical,status=model_weather(root,venue,race,preview)
    except (OSError,ValueError,TypeError,KeyError):
        physical,status=None,'wind_calibration_unreadable'
    reference={'raw_code':met.get('wind_direction_css'),
               'sector_radians':physical[2] if physical and speed else None,
               'status':status,'role':'reference_only'}
    return (speed,wave,None), 'direction_reference_only', reference
