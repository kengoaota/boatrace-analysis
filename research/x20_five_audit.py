"""Separate pre-race detection from post-race audit. No writes to live branches."""
import json,subprocess,re,unicodedata
from collections import Counter
from pathlib import Path
from datetime import date,datetime,timedelta
from x20_five_starters import five_market
from x20_replay_cash import refund_lanes, settle, summary

root=Path('live-snapshot')
def git(*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True)

def read(path):
    return json.loads((root/path).read_bytes()) if (root/path).is_file() else {}

def observe():
    fields=['schedule.json','timed/*/*-15.json','results/']
    dates=[str(date(2026,12,1)+timedelta(days=i)) for i in range(32)]
    paths=['live/'+day+'/'+f for day in dates for f in fields]
    git('fetch','--no-tags','-q','--filter=blob:none','--shallow-since=2026-11-29T00:00:00+09:00','origin','boatrace-live')
    assert git('rev-parse','HEAD^').strip()
    git('sparse-checkout','set','--no-cone',*['/'+x for x in paths])
    changes=git('log','--first-parent','--format=@%ct','--name-only','--no-renames','--','live/2026-12-*/timed/*/*-15.json','live/2027-01-01/timed/*/*-15.json')
    stamps={}
    for s in changes.splitlines():
        if s.startswith('@'):
            stamp=int(s[1:])
        if s.endswith('-15.json'):
            stamps.setdefault(s,stamp)
    c=Counter()
    cases=[]
    for day in dates:
        races=read(f'live/{day}/schedule.json').get('races',{})
        if races: c['days']+=1
        for k,info in races.items():
            c['scheduled']+=1
            if not info.get('deadline_jst'):continue
            cut=datetime.fromisoformat(day+'T'+info['deadline_jst']+':00+09:00')
            path=f'live/{day}/timed/{k}/{cut:%H%M}-15.json'
            if not stamps.get(path):continue
            c['timed']+=1
            doc=read(path)
            n=doc.get('pages',{}).get('odds3t',{}).get('valid_quotes')
            if n==60:c['with60']+=1
            rec=five_market(doc,k,cut,stamps[path],cut.timestamp()-300)
            if n==60 and not rec:
                sig=[]
                for market in ['odds3t','odds3f','odds2tf']:
                    p=doc['pages'].get(market) or {}
                    def lead(f):
                        return int((cut-datetime.fromisoformat(p[f])).total_seconds()) if p.get(f) else None
                    absent=set('123456')-set(''.join(t for t,v in (p.get('odds') or {}).items() if v!=None))
                    sig.append([p.get('status'),p.get('valid_quotes'),lead('fetched_at'),lead('publisher_at'),''.join(sorted(absent))])
                print('GAP',day,k,int(cut.timestamp()-stamps[path]),sig)
            if rec:
                assert len(set(rec['p']))==8 and all(rec['excluded'] not in t for t in rec['p'])
                cases.append((day,k,cut,rec))
    print('AUDIT',git('rev-parse','HEAD').strip(),dict(c),'matches',len(cases),flush=True)
    return cases

def review(cases):
    tally=Counter()
    scored=[]
    for d,k,cut,z in cases:
        result=read(f'live/{d}/results/{k}.json')
        status=result.get('status')
        if status!='confirmed':
            tally[str(status)]+=1
            continue
        refunds=refund_lanes(result)
        missing={str(r[1]).strip() for tab in result['tables'] for r in tab if len(r)>1 and str(r[0]).strip()=='欠'}
        tally['confirmed']+=1
        tally['refund_match']+=int(z['excluded'] in refunds)
        tally['scratch_match']+=int(z['excluded'] in missing)
        wins={}
        for table in result['tables']:
            for row in table:
                r=[unicodedata.normalize('NFKC',str(a)).strip() for a in row]
                if len(r)>=3 and r[0]=='3連単':
                    wins[re.sub('[^1-6]','',r[1])]=int(re.sub('[^0-9]','',r[2]))
        if len(wins)!=1:continue
        w,pay=next(iter(wins.items()))
        scored.append(settle(dict(day=d,v=k[:2],w=w,pay=pay,refund=refunds),z['p']))
        if d>='2026-12-31' or z['excluded'] not in refunds:
            print('CASE',d,k,'lane',z['excluded'],'window',z['m'],'lead',int(cut.timestamp()-z['observed']),'refund',refunds,'hit',w in z['p'])
    print('STATS',dict(tally),summary(scored))
    print('DEC',summary([r for r in scored if r[0]<'2027-01-01']))
    print('JAN',summary([r for r in scored if r[0]>='2027-01-01']))
    assert tally['confirmed']==tally['refund_match'] and scored
if __name__=='__main__':
    review(observe())
