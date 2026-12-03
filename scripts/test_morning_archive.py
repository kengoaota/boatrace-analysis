"""Offline fallback parsing and malformed archive rejection."""
import sys
from pathlib import Path
from datetime import date
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from morning_archive import parse_program
from model.runtime import boat_data

day=date(2026,12,4)
lines=['STARTB','01BBGN','2026年12月4日',' 1R 一般 H1800m 電話投票締切予定10:20']
for i in range(1,7):
    lines.append(f'{i} {4000+i}吉川勇作38長崎55B1 3.12 13.04 3.73 20.91 74 34.91 50 42.11')
lines += ['01BEND','FINALB']
source='\n'.join(lines)
times,boats=parse_program(source,day)
assert times=={(1,1):'10:20'} and len(boats[1,1])==6
payload={'source_kind':'official_B_program','archive_boats':{str(i):[x[0],*x[2:]] for i,x in boats[1,1].items()}}
assert boat_data(payload)[1]==(4001,'B1',3.12,3.73,34.91,42.11)
for invalid in (source.replace('2026年12月4日','2026年12月3日'),source.replace('FINALB',''),source.replace('10:20','99:99')):
    try:parse_program(invalid,day)
    except ValueError:pass
    else:raise AssertionError('invalid B accepted')
print('archive reference tests passed')
