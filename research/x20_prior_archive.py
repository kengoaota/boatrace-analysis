import ctypes as c
def unpack(file):
    lib=c.CDLL('libarchive.so.13')
    lib.archive_read_new.restype=c.c_void_p
    handle=c.c_void_p(lib.archive_read_new())
    try:
        lib.archive_read_support_format_lha(handle)
        assert not lib.archive_read_open_filename(handle,str(file).encode(),10240)
        entry=c.c_void_p()
        assert not lib.archive_read_next_header(handle,c.byref(entry))
        buf=c.create_string_buffer(2048000)
        n=lib.archive_read_data(handle,buf,len(buf))
        assert 0<n<len(buf)
        return buf.raw[:n].decode('cp932','replace')
    finally:lib.archive_read_free(handle)

from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import re,unicodedata,json

MOVES=('まくり','差し','まくり差し','その他')
def parse(raw):
    venue=None
    lines=unicodedata.normalize("NFKC",raw).splitlines()
    for i,line in enumerate(lines):
        if re.match(r'^\d\dKBGN',line):
            venue=line[:2]
        if not (venue and 'レースタイム' in line):continue
        move=''.join(line.split('レースタイム')[-1].split()).replace('捲','まく')
        field={}
        for row in lines[i+2:i+8]:
            m=re.match(r'\s*0([1-6])\s+([1-6])\s+(\d{4})\s+.+?\s+\d\.\d\d\s+([1-6])\s+(0\.\d\d)\s',row)
            if m:
                place,boat,pid,course,st=m.groups()
                field[int(course)]=(int(place),pid,int(st[-2:]))
        if len(field)==6 and len({r[0] for r in field.values()})==6 and move:
            yield venue,move,field

def history(folder):
    tally=defaultdict(Counter)
    days=[]
    moves=Counter()
    errs=Counter()
    for path in sorted(Path(folder).glob('2026-*/K*.lzh')):
        day=path.parent.name
        if day>='2026-12-01':continue
        try:
            manifest=json.loads(path.with_name('manifest.json').read_text())
            stamp=manifest['files']['K']
            if not (day==manifest['date'] and path.name==stamp['filename']=='K'+day.replace('-','')[2:]+'.lzh'
                and sha256(path.read_bytes()).hexdigest()==stamp['sha256']):raise ValueError(day)
            data=unpack(path)
        except Exception as e:
            errs[type(e).__name__]+=1
            continue
        days.append(day)
        for venue,move,field in parse(data):
            moves[move]+=1
            for i,(place,pid,st) in field.items():
                rank=1+sum(int(s<st)+.5*int(s==st) for _,_,s in field.values())-.5
                for who in ('*',venue,pid):
                    z=tally[who+str(i)]
                    z['n']+=1
                    z['rank']+=rank
                    if place==1:
                        z['win']+=1
                        z[move if move in MOVES else 'その他']+=1
    print('DATA history',len(days),days[:1],days[-1:],len(tally),sum(moves.values()),moves.most_common(9),dict(errs),flush=True)
    assert len(days)>=30 and sum(moves.values())>=3000 and all(moves[k]>100 for k in MOVES[:3])
    return tally
if __name__=='__main__':
    path=Path('prior-store')
    path.mkdir(exist_ok=True)
    (path/'predec.json').write_text(json.dumps(history('history/raw'),ensure_ascii=False,sort_keys=True))
