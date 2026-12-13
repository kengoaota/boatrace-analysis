"""One-time research census. Official K payouts determine outcomes. B inputs only for pre-race groups."""
import collections as C,csv,datetime as dt,gzip,hashlib,io,json,re,subprocess,tempfile,unicodedata
from pathlib import Path
from model import archives as ar

START=dt.date(2026,1,1)
END=dt.date(2026,12,13)
BANDS=['under2000','2000_4999','5000_9999','10000_plus']
def band(y):return BANDS[(y>=2000)+(y>=5000)+(y>=10000)]
def git(*args):
    return subprocess.check_output(['git',*args])
def source(ref,path):
    return git('show',ref+':'+path)
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,obj):
    p.write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
def norm(v):return unicodedata.normalize('NFKC',str(v)).strip()

def live(raw):
    if raw.get('status')!='confirmed':return None
    pays=set()
    for table in raw['tables']:
        if not table or not table[0] or norm(table[0][0])!='勝式':continue
        active=False
        for line in table[1:]:
            if len(line)<3:continue
            if norm(line[0]):active=norm(line[0])=='3連単'
            if active:
                t=tuple(map(int,re.findall('[1-6]',norm(line[1]))))
                yen=re.sub('[^0-9]','',norm(line[2]))
                if len(set(t))==len(t)==3 and yen:pays.add((t,int(yen)))
    if len(pays)!=1:return None
    return next(iter(pays))

def collect(dest,refs):
    frozen=[git('rev-parse',r).decode().strip() for r in refs[:2]]
    prior={}
    saved=C.defaultdict(list)
    if (dest/'manifest.json').exists():
        last=json.loads((dest/'manifest.json').read_text())
        assert sha((dest/'all.csv.gz').read_bytes())==last['files']['all.csv.gz']
        prior={d['day']:d for d in last['days'] if d.get('count') and d.get('files')}
        with gzip.open(dest/'all.csv.gz','rt',encoding='utf-8-sig') as f:
            data=csv.reader(f);assert next(data)==HEADER
            for r in data:
                if r[0] not in prior:continue
                for j in (1,2,4,6,7,13):
                    if r[j]!='':r[j]=int(r[j])
                for j in (10,11,12):
                    if r[j]!='':r[j]=float(r[j])
                saved[r[0]].append(r)
    index={r:set(git('ls-tree','-r','--name-only',r,'raw').decode().splitlines()) for r in refs[:2]}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range((END-START).days+1):
            date=START+dt.timedelta(days=i);day=str(date)
            if day in prior and last['commits'][:2]==frozen:
                assert len(saved[day])==prior[day]['count']
                yield prior[day],saved[day]
                continue
            names={k:f'raw/{day}/{k}{date:%y%m%d}.lzh' for k in 'BK'}
            chosen=next((r for r in index if names['K'] in index[r]),None)
            meta=dict(day=day,source=chosen,errors={},files={})
            rows=[]
            if chosen:
                def parse(k):
                    r=next((z for z in (chosen,*index) if names[k] in index[z]),None)
                    if not r:return {}
                    data=source(r,names[k]);h=sha(data)
                    man=f'raw/{day}/manifest.json'
                    manifest=json.loads(source(r,man)) if man in index[r] else {}
                    check=manifest.get('files',{}).get(k,{}).get('sha256')
                    if check and check!=h:raise ValueError('SHA mismatch '+day+k)
                    meta['files'][k]=dict(sha=h,verified=bool(check),ref=r)
                    path=Path(tmp)/'archive.lzh';path.write_bytes(data)
                    return (ar.program if k=='B' else ar.results)(ar.text(path))
                b=parse('B');results=parse('K')
                meta['listed']=len(set(b)|set(results))
                for key in sorted(set(b)|set(results)):
                    v,n=key
                    if key not in results:meta['errors'][str(key)]='no_result';continue
                    lanes,pay,method=results[key];pays=pay.get('３連単',{})
                    if len(pays)!=1:meta['errors'][str(key)]='no_unique_payout';continue
                    t,y=next(iter(pays.items()))
                    if len(t)!=3 or len(set(t))!=3 or y<70:meta['errors'][str(key)]='invalid';continue
                    ranks={pos:[l for l,x in lanes.items() if x[1]==pos] for pos in range(1,7)}
                    if any(ranks[j] and ranks[j]!=[t[j-1]] for j in (1,2,3)):
                        meta['errors'][str(key)]='result_conflict';continue
                    verified=all(ranks[j]==[t[j-1]] for j in (1,2,3))
                    standard=verified and all(len(ranks[j])==1 for j in range(1,7))
                    boats=b.get(key,{})
                    ok=standard and len(boats)==6 and all(l in boats and boats[l][0]==x[0] for l,x in lanes.items())
                    features=[]
                    if ok:
                        one=boats[1]
                        gap=one[3]-max(boats[l][3] for l in range(2,7))
                        features=[one[2],one[3],round(gap,2),one[5],sum(x[2][0]=='A' for x in boats.values())]
                    rows.append([day,v,n,''.join(map(str,t)),y,band(y),int(verified),int(standard),method,*(features or ['']*5)])
            elif day in ('2026-12-06','2026-12-07','2026-12-08','2026-12-13'):
                ref=refs[2];meta['source']=ref
                root=f'live/{day}'
                races=json.loads(source(ref,root+'/schedule.json'))['races']
                paths=set(git('ls-tree','-r','--name-only',ref,root+'/results').decode().splitlines())
                meta['listed']=len(races)
                for key in sorted(races):
                    v,n=map(int,key.split('-'));p=root+'/results/'+key+'.json'
                    if p not in paths:meta['errors'][key]='not_posted';continue
                    raw=json.loads(source(ref,p))
                    hit=live(raw)
                    if not hit or (int(raw['venue']),int(raw['race']))!=(v,n):
                        meta['errors'][key]='unresolved';continue
                    t,y=hit
                    rows.append([day,v,n,''.join(map(str,t)),y,band(y),'','','',*['']*5])
            else:
                meta.update(listed=0,errors={'day':'archive_missing'})
            meta['count']=len(rows)
            yield meta,rows

HEADER='date venue race trifecta yen band top3_checked standard6 method grade1 national1 gap1 motor1 A_count'.split()
def csvout(path,rows):
    s=io.StringIO();w=csv.writer(s);w.writerow(HEADER);w.writerows(rows)
    path.write_bytes(gzip.compress(s.getvalue().encode('utf-8-sig'),mtime=0))
def stats(rs):
    c=C.Counter(r[5] for r in rs)
    return dict(n=len(rs),bands=dict(c),high_pct=round(100*c['10000_plus']/len(rs),2) if rs else None,
                no_one=sum('1' not in r[3] for r in rs),first=dict(C.Counter(r[3][0] for r in rs)),
                one_position=dict(C.Counter(r[3].find('1')+1 for r in rs)))
def split(rs,key):
    d=C.defaultdict(list)
    for r in rs:d[str(key(r))].append(r)
    return {k:stats(v) for k,v in d.items()}
def analyze(rows):
    high=[r for r in rows if r[4]>=10000]
    normal=[r for r in rows if r[4]<10000]
    matched=[r for r in rows if r[9]]
    def gap(r):return 'behind1+' if r[11]<=-1 else 'ahead1+' if r[11]>=1 else 'close'
    def pre(rs):
        return dict(all=stats(rs),grade=split(rs,lambda r:r[9]),gap=split(rs,gap),
                    grade_gap=split(rs,lambda r:r[9][0]+'_'+gap(r)),
                    motor=split(rs,lambda r:'low' if r[12]<30 else 'high' if r[12]>=40 else 'middle'),
                    venue=split(rs,lambda r:r[1]),race=split(rs,lambda r:r[2]))
    return dict(research_only=True,production_eligible=False,unit_yen=100,all=stats(rows),high=stats(high),other=stats(normal),
        monthly=split(rows,lambda r:r[0][:7]),venue=split(rows,lambda r:r[1]),by_band=split(rows,lambda r:r[5]),
        high_no_one=stats([r for r in high if '1' not in r[3]]),
        high_positions=[dict(C.Counter(r[3][j] for r in high)) for j in range(3)],
        high_top_orders=C.Counter(r[3] for r in high).most_common(12),
        matched=pre(matched),jan_sep=pre([r for r in matched if r[0]<'2026-10-01']),
        oct_dec=pre([r for r in matched if r[0]>='2026-10-01']),
        checked=sum(r[6]==1 for r in rows),standard=sum(r[7]==1 for r in rows))

def test_risk(rows):
    # Smoothing and factors fixed before testing. Fit on program fields only.
    train=[r for r in rows if r[9] and r[0]<'2026-10-01']
    test=[r for r in rows if r[9] and r[0]>='2026-10-01']
    def factors(r):
        return (r[1],r[2],r[9],max(-4,min(4,int(r[11]//.75))),int(r[12]//10),r[13])
    def model(label):
        prior=sum(map(label,train))/len(train)
        counts=C.defaultdict(C.Counter)
        for r in train:
            for j,v in enumerate(factors(r)):counts[j,v][bool(label(r))]+=1
        def score(r):
            z=0
            for j,v in enumerate(factors(r)):
                c=counts[j,v]
                rate=(c[True]+100*prior)/(sum(c.values())+100)
                z+=rate-prior
            return z
        threshold=sorted(map(score,train))[int(.8*len(train))]
        chosen=[r for r in test if score(r)>=threshold]
        return dict(train_n=len(train),threshold=threshold,baseline=stats(test),selected=stats(chosen),
                    monthly=split(chosen,lambda r:r[0][:7]),selected_high=stats([r for r in chosen if r[4]>=10000]))
    return dict(payout=model(lambda r:r[4]>=10000),outside=model(lambda r:'1' not in r[3]))

def run(dest,refs):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    code=sha(Path(__file__).read_bytes()+Path(ar.__file__).read_bytes())
    commits=[git('rev-parse',r).decode().strip() for r in refs]
    manifest=dest/'manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['code']==code and old['commits']==commits:return
    rows=[];days=[]
    for meta,batch in collect(dest,refs):
        rows.extend(batch);days.append(meta)
    assert len({tuple(r[:3]) for r in rows})==len(rows) and len(rows)>45000
    assert all(1<=r[1]<=24 and 1<=r[2]<=12 for r in rows)
    csvout(dest/'all.csv.gz',rows)
    csvout(dest/'high_5000.csv.gz',[r for r in rows if r[4]>=5000])
    result=analyze(rows)
    result['pre_race_test']=test_risk(rows)
    result['listed']=sum(d['listed'] for d in days)
    result['missing_days']=[d['day'] for d in days if not d['count']]
    result['days']=len(days)
    result['excluded']=dict(C.Counter(s for d in days for s in d['errors'].values()))
    result['last_day']=days[-1]
    result['monthly_listed']=dict(C.Counter(d['day'][:7] for d in days for _ in range(d['listed'])))
    result['manifest_verified']=sum(f['verified'] for d in days for f in d['files'].values())
    dump(dest/'summary.json',result)
    dump(manifest,dict(code=code,commits=commits,days=days,files={p.name:sha(p.read_bytes()) for p in dest.iterdir() if p!=manifest}))
    print(result['all'],result['excluded'])

if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2:])
