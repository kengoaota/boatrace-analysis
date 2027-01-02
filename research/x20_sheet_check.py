"""Read the already staged source result sheets only after forecasts have locked."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json, re, unicodedata, subprocess
from x20_forward_audit_v1 import digest


def verify(rows, day, emit):
    base=Path('live-snapshot/live')/day
    if not (base/'schedule.json').exists():
        return  # Entire input restored from cache, no fresh checkout.
    pins=json.loads(Path('research/x20_forward_request.json').read_bytes())
    sha=subprocess.check_output(['git','-C','live-snapshot','rev-parse','HEAD'],text=True).strip()
    if sha!=pins[day]['live']:
        return
    expected={r['k']:[r['k'],r['w'],r['pay'],r['pay2'],r['refund'],r.get('trio')] for r in rows if r['day']==day}
    schedule=json.loads((base/'schedule.json').read_bytes())['races']
    decoded=[]; errors={};partial={};status=Counter()
    for k,r in sorted(schedule.items()):
        path=base/'results'/(k+'.json')
        if not path.is_file():
            status['absent']+=1
            continue
        raw=json.loads(path.read_bytes())
        status[raw.get('status','unknown')]+=1
        if raw.get('status')!='confirmed':continue
        if k not in expected:
            from x20_partial_market import decode
            value=decode(day,k,datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00'))
            if value:partial[k]=value
            else:errors[k]='not_scored'
            continue
        try:
            if (int(raw['venue']),int(raw['race']))!=tuple(map(int,k.split('-'))):
                raise ValueError('key')
            if datetime.fromisoformat(raw['fetched_at'])<=datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00'):
                raise ValueError('time')
            t={};refund=set()
            for table in raw['tables']:
                tab=[[unicodedata.normalize('NFKC',str(v)).strip() for v in cells] for cells in table]
                for i,c in enumerate(tab):
                    if not c:continue
                    if c[0]=='返還':
                        s=''.join(c[1:]) or (''.join(tab[i+1]) if i+1<len(tab) else '')
                        refund.update(re.findall('[1-6]',s))
                    if c[0] in ('3連単','2連単','3連複'):
                        t[c[0]]=(''.join(re.findall('[1-6]',c[1])),int(re.sub('[^0-9]','',c[2])))
            w,p=t['3連単'];pair,p2=t['2連単'];tr,p3=t.get('3連複',('',None))
            if len(w)!=3 or w[:2]!=pair or refund.intersection(w) or min(p,p2)<=0:
                raise ValueError('order')
            if not tr and p3==100:p3=0
            if p3 and sorted(tr)!=sorted(w):raise ValueError('trio')
            line=[k,w,p,p2,''.join(sorted(refund)),p3]
            if expected[k]!=line:raise ValueError('settlement')
            decoded.append(line)
        except (KeyError,ValueError,IndexError,TypeError) as exc:
            errors[k]=str(exc)[:70]
    emit('rawCheck_'+day,dict(source=sha,scheduled=len(schedule),status=dict(status),
         confirmedChecked=len(decoded),errors=errors,voidWithExacta=partial,digest=digest(decoded)))
    emit('receiptRows_'+day,decoded)
