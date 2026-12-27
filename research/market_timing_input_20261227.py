"""Strict complete 15 and 9/8 minute books; all prices precede decision by time of commit."""
from independent_five_exacta_20261226 import valid,settled,read
from datetime import datetime,timedelta
import gzip,itertools,math,json,subprocess
from pathlib import Path
from collections import Counter
def emit(k,x):print('REP',k,json.dumps(x,separators=(',',':')))
def stamp(s):
 try:return datetime.fromisoformat(s)
 except:return None
def prices(page,size,digits,slot,cut,at):
 if not valid(page,cut,at):return {}
 try:
  f=stamp(page['fetched_at']);pub=stamp(page['publisher_at'])
  if not (slot*60-60<=(cut-f).total_seconds()<=slot*60+60 and slot*60-60<=(cut-pub).total_seconds()<=slot*60+120 and pub<=f):return {}
  book={k.replace('-',''):float(v) for k,v in page['odds'].items()}
  if set(book)!={''.join(o) for o in itertools.permutations('123456',digits)} or len(book)!=size or any(not math.isfinite(v) or v<1 for v in book.values()):return {}
  return book
 except (TypeError,ValueError,KeyError):return {}
def main():
 live={}
 for line in Path('bookchanges.txt').read_text().splitlines():
  if line.startswith('@'):ts=int(line[1:])
  elif line:live.setdefault(line,ts)
 raw=json.loads(gzip.decompress(Path('facts.json.gz').read_bytes()))
 original={(r['day'],r['k']):r for r in raw}
 matched=Counter();missing=Counter()
 root=Path('book-snapshot')
 import sys
 sys.path.insert(0,'research')
 from timing_deep_20261227 import cash
 for d in sorted((root/'live').glob('2026-12-*')):
  if d.name>'2026-12-27':continue
  for k,r in read(d/'schedule.json').get('races',{}).items():
   try:cut=datetime.fromisoformat(d.name+'T'+r['deadline_jst']+':00+09:00')
   except:continue
   at=cut-timedelta(minutes=7);rev=cut.strftime('%H%M')
   row=original.get((d.name,k))
   if not row:
    if d.name!='2026-12-27' or cut.hour*60+cut.minute<=13*60+29:continue
    path=d/'results'/(k+'.json');res=read(path);ts=stamp(res.get('fetched_at'))
    if res.get('status')!='confirmed' or not ts or ts<=cut:continue
    wins,refund=cash(res);two=settled(path)
    if len(wins)!=1 or not two or len(two)!=1 or refund:continue
    win=next(iter(wins));pair=tuple(map(int,win[:2]))
    if pair not in two:continue
    row=dict(day=d.name,k=k,v=k[:2],w=win,pay=wins[win],pay2=two[pair],decision=at.timestamp(),new=True)
    raw.append(row)
   elif at.timestamp()!=row['decision']:missing['cut_changed']+=1;continue
   for slot in [15,9,8]:
    path=d/'timed'/k/(f'{rev}-{slot:02d}.json')
    committed=live.get(str(path.relative_to(root)))
    if not committed or committed>at.timestamp():continue
    src=read(path);pages=src.get('pages',{})
    if src.get('deadline') and stamp(src['deadline'])!=cut:continue
    for size,dig,page in [(30,2,pages.get('odds2tf',{}).get('exacta',{})),(120,3,pages.get('odds3t',{}))]:
     book=prices(page,size,dig,slot,cut,at)
     if not book:continue
     if slot==15 and not row.get('new'):
      if row.get('od'+str(dig))!=book:missing['old_mismatch'+str(dig)]+=1;continue
     row[str(dig)+'_'+str(slot)]=book
     matched[str(dig)+'_'+str(slot)]+=1
 for e in raw:
  for dig in ['2','3']:
   if not e.get('new'):e[dig+'_15']=e['od'+dig]
   e[dig+'_late']=e.get(dig+'_8') or e.get(dig+'_9') or {}
   if e.get(dig+'_15') and e[dig+'_late']:matched[dig+'_both']+=1
 emit('quality',[len(raw),matched,missing,subprocess.check_output(['git','-C','book-snapshot','log','-1','--format=%H/%cI'],text=True).strip(),sum(bool(e.get('new')) for e in raw)])
 Path('books.json.gz').write_bytes(gzip.compress(json.dumps(raw,separators=(',',':'),sort_keys=True).encode(),mtime=0))
 emit('done',True)
if __name__=='__main__':main()
