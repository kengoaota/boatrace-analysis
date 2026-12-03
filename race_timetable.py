"""Independent official venue timetable acquisition; no guessed cutoff times."""
from datetime import datetime
from urllib.parse import urlsplit,parse_qs
import re
from collect_live import JST,CLOCK,request,stamp,write_json

def parse_timetable(soup,day,venue):
    # The race-navigation table contains one explicit numbered header and cutoff row.
    # Verify date and venue in each race-navigation link (including historical pages).
    for table in soup.select('.contentsFrame1 table'):
        rows=table.find_all('tr')
        header=None; times=None; identities=set()
        for tr in rows:
            cells=tr.find_all(['th','td'],recursive=False)
            if len(cells)!=13:continue
            texts=[c.get_text(' ',strip=True) for c in cells]
            if texts[0]=='レース' and texts[1:]==[f'{n}R' for n in range(1,13)]:
                header=cells
                for n,c in enumerate(cells[1:],1):
                    for a in c.find_all('a',href=True):
                        u=urlsplit(a['href']);q=parse_qs(u.query)
                        if u.path.split('/')[-1]!='racelist':continue
                        if q.get('hd')!=[day.strftime('%Y%m%d')] or q.get('jcd')!=[f'{venue:02}'] or q.get('rno')!=[str(n)]:
                            raise ValueError('race timetable link identity mismatch')
                        identities.add(n)
            if texts[0]=='締切予定時刻':
                times=texts[1:]
        if header is not None and times is not None and len(identities)>=10:
            return {str(n):t for n,t in enumerate(times,1) if CLOCK.fullmatch(t)}
    raise ValueError('verified venue timetable not found')

def fetch_timetable(root,day,venue):
    doc,at,url=request('racelist',day,venue,1)
    times=parse_timetable(doc,day,venue)
    if not times:raise ValueError('venue timetable has no valid times')
    value={'date':day.isoformat(),'venue':venue,'observed_at':stamp(at),'source':url,
           'kind':'official_racelist_scheduled_cutoff','times':times}
    write_json(root/'venue_timetables'/f'{venue:02}.json',value)
    return value

def enrich(root,day,key,row,old,morning,received,read):
    """Primary official index wins. Never rewrite a historical known cutoff."""
    primary=row.get('deadline_jst')
    if primary and CLOCK.fullmatch(primary):
        if primary==old.get('deadline_jst') and old.get('deadline_source')=='official_pay_index':
            return {k:old[k] for k in ('deadline_jst','deadline_source','deadline_observed_at','deadline_status') if k in old}
        return {'deadline_jst':primary,'deadline_source':'official_pay_index',
                'deadline_observed_at':stamp(received),'deadline_status':'official_index'}
    prior=old if old.get('deadline_jst') else morning
    if prior.get('deadline_jst') and CLOCK.fullmatch(prior['deadline_jst']):
        # A missing/payout-only primary must not erase a valid stored deadline.
        return {'deadline_jst':prior['deadline_jst'],
                'deadline_source':prior.get('deadline_source','previous_official_index'),
                'deadline_observed_at':prior.get('deadline_observed_at'),
                'deadline_status':prior.get('deadline_status','previously_observed')}
    venue,race=map(int,key.split('-'))
    snap=read(root/'venue_timetables'/f'{venue:02}.json',{})
    if snap.get('date')!=day.isoformat() or snap.get('venue')!=venue:return {'deadline_jst':None}
    t=snap.get('times',{}).get(str(race))
    if not t or not CLOCK.fullmatch(t):return {'deadline_jst':None}
    try:
        observed=datetime.fromisoformat(snap['observed_at'])
        cutoff=datetime.fromisoformat(f'{day}T{t}:00+09:00')
        if observed.tzinfo is None or observed>received:return {'deadline_jst':None}
    except (KeyError,TypeError,ValueError):return {'deadline_jst':None}
    return {'deadline_jst':t,'deadline_source':snap['source'],'deadline_observed_at':snap['observed_at'],
            'deadline_status':'official_timetable_predeadline' if observed<cutoff else 'official_timetable_retrospective'}

def merge_missing(root,day,races,read,now):
    """Fill only missing values; preserve confirmed timings and all race statuses."""
    found={}
    for key,row in races.items():
        if row.get('deadline_jst'):
            found[key]=row
        else:
            found[key]=dict(row,**enrich(root,day,key,{},row,{},now,read))
    if found!=races:
        previous=read(root/'schedule.json',{})
        write_json(root/'schedule.json',{**previous,'date':str(day),'races':found,
                   'deadline_repair_at':stamp(now)})
    return found
