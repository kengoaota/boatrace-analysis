"""Parsers for the official BOAT RACE pre-deadline pages."""
import itertools
import re

from bs4 import BeautifulSoup


def soup(raw):
    return raw if isinstance(raw, BeautifulSoup) else BeautifulSoup(raw, "html.parser")


def clean(element):
    return element.get_text(" ", strip=True)


def grid(table):
    """Expand HTML rowspan/colspan, preserving empty cells."""
    carry={}; rows=[]
    for tr in table.find_all('tr'):
        cells=tr.find_all(['td','th'],recursive=False); pos=0; row={}
        for col,(val,left) in list(carry.items()):
            row[col]=val
            if left<=1: del carry[col]
            else: carry[col]=(val,left-1)
        for cell in cells:
            while pos in row: pos+=1
            v=clean(cell); cs=int(cell.get('colspan',1)); rs=int(cell.get('rowspan',1))
            for col in range(pos,pos+cs):
                row[col]=v
                if rs>1: carry[col]=(v,rs-1)
            pos+=cs
        rows.append([row.get(i,'') for i in range(max(row,default=-1)+1)])
    return rows

def parse_odds(raw,kind):
    # Official matrix: six first-boat blocks, each three cells (second, third, odds).
    expected=set(itertools.combinations(range(1,7),3) if kind=='odds3f' else itertools.permutations(range(1,7),3))
    for table in soup(raw).find_all('table'):
        result={}; invalid=False
        for row in grid(table):
            if len(row)!=18: continue
            for a in range(1,7):
                b,c,x=row[(a-1)*3:a*3]
                if not (b.isdigit() and c.isdigit()): continue
                key=(a,int(b),int(c))
                if key not in expected: continue
                x=x.replace(',','').strip()
                if not re.fullmatch(r'\d+(?:\.\d+)?|[-–—]+|欠場|返還',x): continue
                value=float(x) if re.fullmatch(r'\d+(?:\.\d+)?',x) and float(x)>0 else None
                if key in result and result[key]!=value: invalid=True
                result[key]=value
        if not invalid and set(result)==expected:
            return {'-'.join(map(str,k)):v for k,v in sorted(result.items())}
    raise ValueError('odds matrix does not contain all expected combinations; raw saved')

def parse_preview(raw):
    doc=soup(raw); times={}; starts={}; details={}
    for tr in doc.select('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        if len(cells)<6: continue
        b,t=clean(cells[0]),clean(cells[4])
        if b in '123456' and len(b)==1 and re.fullmatch(r'[5-8]\.\d{2}',t):
            times[int(b)]=float(t)
            adjustment = next((row.find('td') for row in tr.find_next_siblings('tr')
                               if any(clean(cell)=='ST' for cell in row.find_all('td',recursive=False))), None)
            details[int(b)] = {
                'weight_raw': clean(cells[3]),
                'tilt_raw': clean(cells[5]),
                'propeller_raw': clean(cells[6]) if len(cells)>6 else '',
                'parts_raw': clean(cells[7]) if len(cells)>7 else '',
                'adjustment_weight_raw': clean(adjustment) if adjustment else None,
            }
    # The order of displayed boat images is the exhibition course, not the frame number.
    for block in doc.select('.table1_boatImage1'):
        n=block.select_one('.table1_boatImage1Number'); st=block.select_one('.table1_boatImage1Time')
        if n is None or st is None: continue
        b,t=clean(n),clean(st)
        if not re.fullmatch('[1-6]',b) or not re.fullmatch(r'[FL]?\.\d{2}',t): continue
        b=int(b)
        if b in starts: raise ValueError('duplicate exhibition boat')
        starts[b]=(len(starts)+1,t)
    text=clean(doc); weather={}
    for key,pattern in {'air_c':r'気温\s*([+-]?\d+(?:\.\d+)?)\s*℃','water_c':r'水温\s*([+-]?\d+(?:\.\d+)?)\s*℃','wind_m_s':r'風速\s*(\d+(?:\.\d+)?)\s*m','wave_cm':r'波高\s*(\d+(?:\.\d+)?)\s*cm'}.items():
        m=re.search(pattern,text)
        if m: weather[key]=float(m.group(1))
    if set(times)!=set(range(1,7)) or set(starts)!=set(range(1,7)): raise ValueError('preview incomplete or DOM changed; raw retained')
    direction=doc.select_one('.weather1_bodyUnit.is-windDirection .weather1_bodyUnitImage')
    if direction:
        weather['wind_direction_css']=next((tag for tag in direction.get('class',[]) if tag.startswith('is-wind')),None)
    weather_title=doc.select_one('.weather1_title')
    return {'boats':[{'boat':b,'exhibition_time':times[b],'exhibition_course':starts[b][0],
                      'exhibition_st_raw':starts[b][1],**details[b]} for b in range(1,7)],
            'weather':weather,'weather_source_label':clean(weather_title) if weather_title else None,
            'weather_timestamp_verified':False}
