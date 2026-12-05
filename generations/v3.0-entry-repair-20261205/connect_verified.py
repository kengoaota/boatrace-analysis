"""Research-only saved-input connector, immutable output, no new collection."""
import argparse, hashlib, json, math, re, sys, unicodedata
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse, parse_qs
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v3.0-saved-input-connector-20261205'))
from connect_saved import features, history, infer, digest, REPORT_SHA, PARSER_SHA

def canonical(rows):
    if set(rows)!=set(range(1,7)): raise ValueError('incomplete six-boat entry')
    out=[]
    for i in range(1,7):
        rid,_,grade,*stats=rows[i]
        if type(rid)!=int or not 1000<=rid<=9999 or grade not in ('A1','A2','B1','B2') or len(stats)!=4 or any(type(z) not in (int,float) or not math.isfinite(z) or z<0 for z in stats): raise ValueError('invalid entry fields')
        if any(z>lim for z,lim in zip(stats,(10,10,100,100))): raise ValueError('entry fields out of range')
        out.append([i,rid,grade,*map(float,stats)])
    if len({r[1] for r in out})!=6: raise ValueError('duplicate rider')
    return out

def entry_rows(entry,day,v,r):
    if entry.get('status')!='saved' or entry.get('page')!='racelist': raise ValueError('entry not saved')
    u=urlparse(entry['source']); q=parse_qs(u.query)
    if entry.get('source_kind')=='official_B_program':
        if u.scheme!='https' or u.hostname!='www1.mbrace.or.jp' or u.path.lower()!=f'/od2/b/{day:%Y%m}/b{day:%y%m%d}.lzh' or not re.fullmatch('[0-9a-f]{64}',entry.get('sha256','')): raise ValueError('archive provenance invalid')
        rows={int(i):(z[0],'',*z[1:]) for i,z in entry['archive_boats'].items()}
    else:
        if u.scheme!='https' or u.hostname!='www.boatrace.jp' or not u.path.endswith('/racelist') or q.get('hd')!=[day.strftime('%Y%m%d')] or q.get('jcd')!=[f'{v:02}'] or q.get('rno')!=[str(r)]: raise ValueError('web entry provenance invalid')
        rows={}
        for row in entry['tables'][0]:
            if len(row)<8 or not re.fullmatch('[1-6]',unicodedata.normalize('NFKC',row[0])): continue
            m=re.match(r'\s*(\d{4})\s*/\s*([AB][12])\b',row[2])
            # Race-history continuation rows may start with a lane-like digit.
            # Accept only the actual registered-rider row; canonical() enforces all six.
            if not m: continue
            i=int(unicodedata.normalize('NFKC',row[0]));
            if i in rows: raise ValueError('duplicate lane')
            rows[i]=(int(m[1]),'',m[2],float(row[4].split()[0]),float(row[5].split()[0]),float(row[6].split()[1]),float(row[7].split()[1]))
    canonical(rows)
    return rows

def verify_entry(entry,day,v,r,archive_rows,archive_sha):
    rows=entry_rows(entry,day,v,r); data=canonical(rows)
    if archive_rows is not None and data!=canonical(archive_rows): raise ValueError('entry field mismatch')
    return rows,dict(entry_content_sha256=hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest(),entry_archive_sha256=entry.get('sha256'),comparison_archive_sha256=archive_sha,identity='canonical_fields_match' if archive_rows is not None else 'saved_official_entry_only',raw_archive_hash_equal=bool(archive_sha and archive_sha==entry.get('sha256')))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--raw',type=Path,required=True); p.add_argument('--live',type=Path,required=True); p.add_argument('--report',type=Path,required=True); p.add_argument('--parser',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--snapshot-manifest',type=Path,required=True); p.add_argument('--replay',action='store_true'); a=p.parse_args()
    snapshot=json.loads(a.snapshot_manifest.read_text()); a.input_commit=snapshot['source_commits']['boatrace-live']
    if not re.fullmatch('[0-9a-f]{40}',a.input_commit) or snapshot['date']!=a.live.name: raise ValueError('fixed input commit and matching day required')
    hashes=snapshot['file_sha256']
    def checked(path):
        if digest(path)!=hashes.get(path.relative_to(a.live).as_posix()): raise ValueError('saved snapshot hash mismatch')
        return json.loads(path.read_text())
    if not a.replay: raise ValueError('live history availability and publication timing not independently certified; use replay only')
    if digest(a.report)!=REPORT_SHA or digest(a.parser)!=PARSER_SHA: raise ValueError('baseline hash mismatch')
    sys.path.insert(0,str(a.parser.parent)); import archives as parser
    if Path(parser.__file__).resolve()!=a.parser.resolve(): raise ValueError('wrong archive parser')
    day=date.fromisoformat(a.live.name); hist,_=history(a.raw,day,parser); report=json.loads(a.report.read_text())
    if day<=date(2026,9,17): raise ValueError('within baseline evaluation')
    b=a.raw/('B'+day.strftime('%y%m%d')+'.lzh'); pp=parser.program(parser.text(b)) if b.is_file() else None; bh=digest(b) if pp is not None else None
    rows=[]; failures=Counter(); verified=Counter()
    for path in sorted((a.live/'timed').glob('*/*-10.json')):
        key=path.parent.name; v,r=map(int,key.split('-'))
        try:
            rec=checked(path); candidates=[a.live/d/(key+'.json') for d in ('archive_entries','morning_entries','recovery_entries')]; ep=next((p for p in candidates if p.is_file()),None)
            ar=pp.get((v,r),{}) if pp is not None else None
            # Try independently saved official entries; never substitute another race.
            # For fallback timed entries, check the enclosing file hash and time.
            options=[]
            for ep in candidates:
                if ep.is_file(): options.append((ep,checked(ep)))
            for tp in sorted((a.live/'timed'/key).glob('*.json')):
                tr=checked(tp); te=tr.get('pages',{}).get('racelist')
                if te and tr.get('deadline')==rec.get('deadline'): options.append((tp,te))
            if not options: raise ValueError('missing saved entry')
            accepted=[]; reasons=[]
            limit=min(datetime.fromisoformat(rec['deadline'])-timedelta(seconds=540),max(datetime.fromisoformat(rec['pages'][k]['fetched_at']) for k in ('odds3f','odds3t')))
            for ep,entry in options:
                try:
                    et=datetime.fromisoformat(entry['fetched_at'])
                    if et>limit: raise ValueError('entry unavailable at odds observation')
                    boats,audit=verify_entry(entry,day,v,r,ar,bh)
                    accepted.append((et,ep,entry,boats,audit))
                except (ValueError,KeyError,TypeError,IndexError) as e: reasons.append(str(e))
            if not accepted: raise ValueError('no valid entry: '+ '; '.join(sorted(set(reasons))))
            if any(canonical(x[3])!=canonical(accepted[0][3]) for x in accepted[1:]): raise ValueError('saved entries disagree')
            _,ep,entry,boats,audit=max(accepted,key=lambda x:x[0]); verified[audit['identity']]+=1
            pages=rec['pages']; f,t=pages['odds3f'],pages['odds3t']
            if f.get('publisher_at') and f['publisher_at']==t.get('publisher_at') and rec.get('publisher_skew_seconds') is None: rec=dict(rec,publisher_skew_seconds=0)
            row=infer(features(boats,v,hist),v,rec,entry,report,datetime.now().astimezone(),True)
            rows.append(dict(key=key,**row,**audit,entry_file_sha256=digest(ep),odds_file_sha256=digest(path),input_commit=a.input_commit))
        except (ValueError,KeyError,TypeError,FileNotFoundError,IndexError) as e: failures[str(e)]+=1
    payload=dict(date=str(day),model='quant-v3.0-fixed-rule',research_only=True,replay=True,input_commit=a.input_commit,verified=dict(verified),predictions=rows,excluded=dict(failures),production_eligible=False)
    with a.output.open('x') as f: json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in payload.items() if k!='predictions'}|{'predictions':len(rows),'virtual_rule_pass':sum(x['virtual_rule_pass'] for x in rows)},ensure_ascii=False))
if __name__=='__main__': main()
