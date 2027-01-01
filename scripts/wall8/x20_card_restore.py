"""Recover only time-verified, same-race roster fields. Never retime prices or exhibition."""
from datetime import datetime, timedelta, timezone
from statistics import median
from math import isfinite
from x20_scene_source import entries, norm, ts, read
import re

JST=timezone(timedelta(hours=9))

def parse_card(page):
    raw=entries(page)
    if raw:
        return raw,{}
    # The official '-' means no published average ST. Reject all other malformed fields.
    changed={}
    times=[]
    rows=[]
    seen=set()
    for rec in page['tables'][0]:
        if len(rec)<7 or not re.match(r'^\d{4}\s*/\s*[AB][12]',norm(rec[2])):
            continue
        lane=norm(rec[0])
        if lane not in list('123456') or lane in seen:
            return None,{}
        seen.add(lane)
        row=list(rec)
        rows.append(row)
        f,l,st=norm(row[3]).split()
        if st=='-':
            changed[lane]=(row,f,l)
        elif 0<float(st)<1:
            times.append(float(st))
        else:
            return None,{}
    if len(seen)!=6 or not changed or len(times)<4:
        return None,{}
    neutral=round(median(times),3)
    for row,f,l in changed.values():
        row[3]=f'{f} {l} {neutral}'
    return entries({'tables':[rows]}),{k:neutral for k in changed}

def candidate(page,saved,d,k,cut,r,at):
    try:
        venue,number=k.split('-')
        if (r['venue']!=int(venue) or r['race']!=int(number)
                or r['deadline_jst']!=cut.strftime('%H:%M') or d!=cut.date().isoformat()
                or cut.utcoffset()!=timedelta(hours=9)):
            return
        url=f'https://www.boatrace.jp/owpc/pc/race/racelist?hd={cut:%Y%m%d}&jcd={venue}&rno={int(number)}'
        if page['page']!='racelist' or page['source']!=url or page['status']!='saved' or page.get('closing'):
            return
        old=ts(page['deadline'])
        fetched=ts(page['fetched_at'])
        if not old or not fetched or not old.tzinfo or not fetched.tzinfo or old.astimezone(JST).date()!=cut.date():
            return
        if not (cut.replace(hour=0,minute=0,second=0)<=fetched<min(cut,old)
                and fetched.timestamp()<=saved<=at and saved<old.timestamp()):
            return
        if old!=cut:
            observed=ts(r.get("deadline_observed_at"))
            if (not observed or not observed.tzinfo or observed.timestamp()>at or
                    observed.astimezone(JST).date()!=cut.date() or r.get('deadline_status')!='official_index'):
                return
        arr,means=parse_card(page)
        if not arr or not all(isfinite(t[3]) for t in arr.values()):return
        return (fetched.timestamp(),saved,arr,dict(st=means,original=old.astimezone(JST).strftime('%H:%M'),
                                                  revised=old!=cut))
    except (AttributeError,TypeError,KeyError,IndexError,ValueError,OverflowError):
        return

def restore(x,d,k,cut,r,stamps,root):
    if x.get('entry'):return x
    # As-of time never exceeds the original snapshot. If it had no verified
    # input, the regular card-only path waits for the five-minute window.
    missing=bool(x.get('missing'))
    at=cut.timestamp()-300 if missing else x['at']
    options=[]
    for folder in ('morning_entries','recovery_entries'):
        rel=f'live/{d}/{folder}/{k}.json'
        stamp=stamps.get(rel)
        if stamp and stamp<=at:
            a=candidate(read(root/rel),stamp,d,k,cut,r,at)
            if a:options.append((a,folder))
    if not options:return x
    (fetched,saved,arr,info),folder=max(options,key=lambda t:t[0][:2])
    if missing:
        x=dict(cut=cut.timestamp(),at=at,m=5,ex=None,weather=None,book={},st={},provenance={})
    return dict(x,entry=arr,provenance=dict(x['provenance'],entry=[saved,fetched]),
                cardSource=dict(info,source=folder))
