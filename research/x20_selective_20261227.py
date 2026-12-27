"""Final verification: selectively replace the six-way fallback. Never change stored files."""
from x20_equal_20261227 import *
def check(g,tri=False,ci=False):
 if tri:
  old=three(g,'old','saved',2)
  proposal=equal(g,'fair','balance')
 else:
  old=metrics(g,'original');proposal=[reserve(e,2,'ability') for e in g]
 new=[p if e['sub']=='fallback' else o for e,o,p in zip(g,old,proposal)]
 assert all(o[:3]==n[:3] for o,n in zip(old,new))
 assert len(old)==len(new)==len(g)
 return [summary(old),summary(new)]+([uncertainty(new,old)] if ci else [])
def main():
 rows=prepare();extra(rows);learn(rows)
 for tri in [False,True]:
  total=[e for e in rows if e['pairs'] and (not tri or e['t'])]
  fb=[e for e in total if e['sub']=='fallback']
  name='3' if tri else '2'
  emit(name+'all',check(total,tri,True));emit(name+'fb',check(fb,tri,True))
  for k,field in [('day','day'),('venue','v')]:
   emit(name+k,{v:check([e for e in fb if e[field]==v],tri) for v in sorted(set(e[field] for e in fb))})
  emit(name+'before',check([e for e in fb if e['day']<'2026-12-27'],tri))
  emit(name+'after',check([e for e in fb if e['day']=='2026-12-27'],tri))
  emit(name+'tight',check([e for e in total if e['tight']],tri))
  emit(name+'base',check([e for e in total if e['base']],tri))
  # Decision times, historical rates and saved method are unchanged.
  if tri:
   alt=[reserve(e,2,'ability') for e in fb]
   assert all(x[2]==500 for x in alt)
 emit('done',True)
if __name__=='__main__':main()
