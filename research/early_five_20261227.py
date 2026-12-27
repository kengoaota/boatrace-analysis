"""Timing study with pinned snapshots, same-day frozen predictions and settled results."""
from axis_timing_checks_20261227 import *
from independent_five_exacta_20261226 import *
from timing_deep_20261227 import read,score,summary,emit,get,marks,load
from functools import lru_cache
windows=(2,5,7,8,10)
def forecast(root,key,cut,global_counts,venue_counts,at):
    rev=cut.strftime("%H%M")
    def asof(p):
        return read(p) if 0<live_ts.get(str(p.relative_to('live-snapshot')),0)<=at.timestamp() else {}
    recs=[asof(p) for p in sorted((root/"timed"/key).glob(rev+"-*.json"))]
    pages=[r.get("pages",{}) for r in recs if ts(r.get("deadline"))==cut]
    entry=[asof(root/f/(key+".json")) for f in ("morning_entries","recovery_entries")]+[p.get("racelist",{}) for p in pages]
    exhibit=[asof(p).get("pages",{}).get("beforeinfo",{}) for p in (root/"exhibition_live"/key).glob("*.json")]+[p.get("beforeinfo",{}) for p in pages]
    def latest(ps,parser):
        for x in sorted((x for x in ps if valid(x,cut,at)),key=lambda x:ts(x["fetched_at"]),reverse=True):
            d=parser(x)
            if d:return d
        return None
    e=latest(entry,entry_features);x=latest(exhibit,ex_features)
    out={}
    rec=asof(root/"timed"/key/(rev+"-15.json"))
    q=rec.get("pages",{}).get("odds2tf",{}).get("exacta",{})
    if valid(q,cut,at):
        try:
            f=ts(q["fetched_at"]);pub=ts(q["publisher_at"])
            book={tuple(map(int,k.split("-"))):float(v) for k,v in q["odds"].items()}
            if set(book)==set(PAIRS) and all(math.isfinite(v) and v>=1 for v in book.values()) and 840<=(cut-f).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and pub<=f:
                out["market15"]=select_top({k:1/v for k,v in book.items()})
        except (ValueError,TypeError,KeyError): pass
    if x:
        mean=sum(t for t,c in x.values())/6
        out["exhibition"]=select_top(pl({i:LANE[c]+7*(mean-t) for i,(t,c) in x.items()}))
    if e:
        grade_bonus={"A1":.32,"A2":.16,"B1":0,"B2":-.16}
        out["racer_ability"]=select_top(pl({i:LANE[i]+.35*(v[0]-5)+.018*(v[1]-35)+grade_bonus[v[2]] for i,v in e.items()}))
        out["motor"]=select_top(pl({i:LANE[i]+.035*(v[3]-35)+.012*(v[4]-50) for i,v in e.items()}))
    if sum(global_counts.values())>=100:
        prior={k:(global_counts[k]+1)/(sum(global_counts.values())+30) for k in PAIRS}
        out["venue_history"]=select_top({k:venue_counts[k]+60*prior[k] for k in PAIRS})
    return out

def source(e,folder,fn):
 path=e['day']+'/'+folder+'/'+e['k']+'/'+e['cut'].strftime('%H%M')+'/'+fn+'.json'
 x,yes=get(path,e['cut'],e['k'])
 return (x,max(committed[path],stamp(x['calculated_at']).timestamp(),*[stamp(x[k]).timestamp() for k in ['entry_fetched_at','exhibition_fetched_at','g_calculated_at'] if x.get(k)])) if yes else (None,float('inf'))
def snapshot(e):
 cut=e['cut'];k=e['k'];day=e['day'];rev=cut.strftime('%H%M')
 x,xt=source(e,'x20_predictions','X20_60d_venue_frozen')
 g,gt=source(e,'predictions','G_independent_positions')
 a,at=source(e,'axis_predictions','axis')
 ax=axes(a);xa=axes(dict(x,exclusion=x.get('exclusion24'))) if x else None
 methods={}
 if e['pairs']:methods['X20']=(xt,e['pairs'])
 for folder in ['exacta_reference','exacta_exclusion5']:
  path=f'live/{day}/{folder}/{k}/{rev}.json'
  ct=live_ts.get(path)
  if not ct:continue
  src=read(Path('live-snapshot')/path)
  if src.get('key')!=k or stamp(src.get('cutoff'))!=cut or src.get('retrospective') or not stamp(src.get('calculated_at')):continue
  if folder=='exacta_exclusion5' and src.get('status')!='saved':continue
  for name,val in src.get('methods',{'exclusion5':src}).items():
   if not isinstance(val,dict) or val.get('retrospective'):continue
   times=[stamp(row[j]) for row in [src,val] for j in ['calculated_at','odds_at','publisher_at','exhibition_at','entry_at','fetched_at'] if row.get(j)]
   if not all(times):continue
   picks=[v['combination'].replace('-','') for v in (val.get('ranked') or []) if isinstance(v,dict) and v.get('combination')][:5]
   if len(set(picks))==5 and all(re.fullmatch('[1-6]{2}',p) and p[0]!=p[1] for p in picks):methods[name]=(max(ct,*[t.timestamp() for t in times]),picks)
 result=live_ts.get(f'live/{day}/results/{k}.json',float('inf'))
 return dict(e,available=max(e['at'].timestamp(),result),axs=[(at,ax),(xt,xa)],gt=gt,methods=methods)
def measure(e,pairs,n,start):
 combos=[p+t for p in pairs[start:] for t in e['t'][:n] if t not in p]
 return score(e,combos) if combos else None
def detail(v):
 a=summary(v)
 return a+[round(100*(a[4]-sum(sorted([x['g'] for x in v],reverse=True)[:3]))/a[3],2) if a[3] else None]
def data(events):
 counts=Counter();vcounts=defaultdict(Counter);previous=[];daily=defaultdict(list)
 for e in events:daily[e['day']].append(e)
 for day,group in sorted(daily.items()):
  for e in sorted(group,key=lambda e:e['cut']):
   now=e['cut']-timedelta(minutes=7)
   if e['t']:
    while previous and previous[-1][0]<=now.timestamp():
     _,v,p=previous.pop()
     counts[p]+=1;vcounts[v][p]+=1
    for name,pairs in forecast(L/day,e['k'],e['cut'],counts,vcounts[e['v']],now).items():
     e['methods'][name]=(now.timestamp(),[''.join(map(str,p)) for p in pairs])
  previous.extend((x['available'],x['v'],tuple(map(int,x['w'][:2]))) for x in group)
  previous.sort(reverse=True)

def run(events,minute,reference=None):
 hist=defaultdict(list);rows=[];c=Counter()
 for orig in sorted(events,key=lambda e:e['cut']):
  now=(orig['cut']-timedelta(minutes=minute)).timestamp()
  method={k:p for k,(at,p) in orig['methods'].items() if at<=now and (minute==7 or k not in MODELS)}
  e=dict(orig,pairs=method.get('X20'),ax=next((ax for at,ax in orig['axs'] if ax and at<=now),None),t=orig['t'] if orig['gt']<=now else None)
  day=e['day'];h=hist[day,e['v']];prior=[z for at,z in h if at<=now]
  h.append((e['available'],marks(e)))
  f=[z['F'] for z in prior if 'F' in z];t=[z['T'] for z in prior if 'T' in z]
  eligible=min(len(f),len(t))>=3
  base=eligible and sum(f)*10>=6*len(f) and sum(t)*2>=len(t)
  tight=eligible and sum(f)*10>=7*len(f) and sum(t)*10>=6*len(t)
  c['X20']+=int(bool(e['pairs']));c['third']+=int(bool(e['t']));c['axis']+=int(bool(e['ax']))
  if not e['t']:continue
  if e['pairs']:c['ready']+=1
  if not eligible:continue
  if e['pairs']:c['eligible']+=1
  rows.append(dict(e=e,id=day+'/'+e['k'],base=base,tight=tight,method=method))
 def metric(group,name,n,start):
  return [s for row in group if name in row['method'] and (s:=measure(row['e'],row['method'][name],n,start))]
 out=dict(counts=dict(c))
 index={}
 for gate in ['base','tight']:
  sel=[r for r in rows if r[gate] and 'X20' in r['method']]
  index[gate]={r['id'] for r in sel}
  d={}
  for n in [1,2]:
   for start in [0,2]:
    u=metric(sel,'X20',n,start);tag=str(n)+('full' if not start else '345')
    d[tag]=detail(u)
    if n==1:
     d[tag+'early']=detail([x for x in u if x['day']<='2026-12-20'])
     d[tag+'late']=detail([x for x in u if x['day']>'2026-12-20'])
     d[tag+'saved']=detail(metric([x for x in sel if x['e']['kind']=='saved'],'X20',n,start))
     d[tag+'days']={day:summary([x for x in u if x['day']==day])[:7] for day in sorted(set(x['day'] for x in u))}
  if reference:
   d['overlap_new_lost']=[len(index[gate]&reference[gate]),len(index[gate]-reference[gate]),len(reference[gate]-index[gate])]
  out[gate]=d
 if minute==7:
  for gate in ['eligible','base','tight']:
   group=[r for r in rows if gate=='eligible' or r[gate]]
   names=sorted(set(k for r in rows for k in r['method']))
   all5=[r for r in group if all(k in r['method'] for k in MODELS)]
   out[gate+'_methods']={name:[detail(metric(group,name,1,start)) for start in [0,2]] for name in names}
   out[gate+'_matched']={name:[detail(metric(all5,name,1,start)) for start in [0,2]] for name in MODELS}
   out[gate+'_xpair']=detail([score(r['e'],r['method']['X20']) for r in group if 'X20' in r['method']])
   out[gate+'_venue']={v:detail(metric([r for r in group if r['e']['v']==v],'X20',1,2)) for v in sorted(set(r['e']['v'] for r in group))}
  out['actual']={m:sum('X20' in r['method'] and r['e']['kind']=='saved' and (m=='eligible' or r[m]) for r in rows) for m in ['eligible','base','tight']}
 emit('window'+str(minute),out)
 return index
def main():
 events,c=load()
 events=[snapshot(e) for e in events]
 emit('coverage',dict(c));data(events)
 baseline=None
 for m in windows:
  sets=run(events,m,baseline)
  if m==2:baseline=sets
 emit('done',True)
if __name__=='__main__':main()
