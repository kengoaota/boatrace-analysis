"""Read-only audit of genuinely pre-deadline exhibition evidence and sample coverage."""
import json,sqlite3,sys
from datetime import datetime,timedelta
from collections import Counter,defaultdict
from math import isfinite
def main():
    db=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
    sql="""SELECT l.day,l.venue,l.race,o.payload FROM live_records l JOIN inputs i ON i.id=l.input JOIN objects o USING(sha) WHERE l.kind='timed'"""
    rejected=Counter(); races={}; slots=defaultdict(set); seen=set()
    for d,v,r,raw in db.execute(sql):
        doc=json.loads(raw); p=doc.get('pages',{}).get('beforeinfo',{})
        if not isinstance(p,dict) or not p.get('preview'):continue
        key=(d,v,r);seen.add(key)
        try:
            at=datetime.fromisoformat(p['fetched_at']);cut=datetime.fromisoformat(doc['deadline'])
            if at.tzinfo is None or cut.tzinfo is None or not at<cut or cut.date().isoformat()!=d:raise ValueError('time')
            boats=p['preview']['boats']
            if sorted(int(b['boat']) for b in boats)!=list(range(1,7)):raise ValueError('boat')
            if sorted(int(b['exhibition_course']) for b in boats)!=list(range(1,7)):raise ValueError('course')
            if any(not isfinite(float(b['exhibition_time'])) or not 5<float(b['exhibition_time'])<9 for b in boats):raise ValueError('exhibition')
            if any(not b.get('exhibition_st_raw') for b in boats):raise ValueError('ST')
        except (ValueError,TypeError,KeyError) as e:
            rejected[str(e)]+=1;continue
        slots[str(doc.get('slot'))].add(key)
        if at<=cut-timedelta(minutes=10):
            old=races.get(key)
            if old is None or at>old[0]:races[key]=(at,cut)
    paired=set(tuple(x) for x in db.execute("SELECT day,venue,race FROM payouts WHERE market IN ('３連単','3連単') GROUP BY day,venue,race HAVING COUNT(DISTINCT combination)=1"))
    programs=set(tuple(x) for x in db.execute("SELECT day,venue,race FROM entries GROUP BY day,venue,race HAVING COUNT(DISTINCT lane)=6"))
    cohort=set(races)&paired&programs
    monthly=Counter(k[0][:7] for k in cohort)
    dates=sorted(k[0] for k in cohort)
    result=dict(research_only=True,preview_candidates=len(seen),valid_by_slot={k:len(v) for k,v in slots.items()},valid_at_least_10_min_before_deadline=len(races),joined_program_and_single_winner=len(cohort),monthly=dict(sorted(monthly.items())),venues=dict(sorted(Counter(k[1] for k in cohort).items())),date_range=[dates[0],dates[-1]] if dates else None,rejected=dict(rejected),sufficient_for_annual_model=(len(cohort)>=5000 and len(monthly)>=6),limitations=['timestamp checks are based on archived metadata; revised cutoff and conflicting source versions require further review','count is not evidence of profitability','no future result used as feature; no purchase or production changes'])
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
