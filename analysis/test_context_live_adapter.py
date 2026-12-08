"""One-day independent reconstruction of Q/T2/T3/U from the frozen end-state."""
import sys,json,gzip,hashlib,sqlite3
from datetime import date
from pathlib import Path
from collections import defaultdict
import numpy as np,joblib
from context_live_adapter import history,fields,Q,t2_field,mixtures
from conditional_live_adapter import infer
from historical_exhibition_import import fetch,normalize
db,chain,t1state,main,base,o4,qfile,tfile,ufile,coverage,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(main.resolve()))
from scripts.research_shadow import field,probabilities
def verified(folder,name):
    m=json.loads((folder/'manifest.json').read_text());p=folder/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['files'][name],name
    return p
h=history(json.loads(gzip.decompress(verified(chain,'course_history.json.gz').read_bytes())))
k=json.loads(verified(chain,'K.json').read_text());n=joblib.load(verified(chain,'N.joblib'));o=json.loads(verified(chain,'O4.json').read_text())
qp=json.loads(verified(chain,'Q.json').read_text());mix=json.loads(verified(chain,'mixtures.json').read_text())
m1=joblib.load(verified(t1state,'T1.joblib'));m2=joblib.load(verified(chain,'T2.joblib'))
with np.load(base,allow_pickle=False) as frozen:
    final_day=str(max(frozen['keys'][:,0]))
    expected_count=int((frozen['keys'][:,0]==final_day).sum())
    assert expected_count>0
day=date.fromisoformat(final_day);t=day.toordinal()
print(json.dumps(dict(source_day=str(day),expected_count=expected_count)),flush=True)
_,doc,url,sha,err=fetch(day);assert not err and doc
cv=json.loads(coverage.read_text())['days'][str(day)];assert cv['sha256']==sha
cards=defaultdict(dict);bad=set()
with sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True) as db:
    for v,r,l,reg,g,nat,loc,m,b in db.execute('SELECT DISTINCT venue,race,lane,registration,grade,national,local,motor_rate,boat_rate FROM entries WHERE day=?',(str(day),)):
        row=(int(reg),g,nat,loc,m,b);key=(v,r)
        if l in cards[key] and cards[key][l]!=row:bad.add(key)
        cards[key][l]=row
th={str(reg):[list(x) for x in rows if x[0]<t] for reg,rows in h['H'].items()}
diffs={x:0. for x in ('O4','Q','T3','U')};changed={x:0 for x in diffs};count=0
with np.load(base,allow_pickle=False) as z,np.load(o4,allow_pickle=False) as oz,np.load(qfile,allow_pickle=False) as qz,np.load(tfile,allow_pickle=False) as tz,np.load(ufile,allow_pickle=False) as uz:
    for f in (oz,qz,tz,uz):assert np.array_equal(z['keys'],f['keys'])
    for i,key in enumerate(z['keys']):
        d,v,r=str(key[0]),int(key[1]),int(key[2])
        if d!=str(day):continue
        boats=cards[v,r];assert (v,r) not in bad and set(boats)==set(range(1,7))
        race=doc['programs']['stadiums'][str(v)]['races'][str(r)];ex=normalize(d,v,r,race)
        assert all(boats[l][0]==reg for l,reg,*_ in ex)
        times=[row[2] for row in ex];S,D=fields(boats,v,times,h,t)
        inputs={name:z['t_'+name][i:i+1] for name in k['components']}
        op=infer(inputs,k,n,o,[v],[r])['O4_venue'][0]
        q=Q(op,S,D,qp);preview={'boats':[{'boat':l,'exhibition_time':times[l-1]} for l in range(1,7)]}
        tf=field(boats,v,preview,th,t);p1=probabilities(m1,tf);p2=probabilities(m2,t2_field(tf,S,D))
        t3,u=mixtures(q,p1,p2,mix)
        for name,p,ref in [('O4',op,oz['q3t'][i]),('Q',q,qz['q3t'][i]),('T3',t3,tz['q3t'][i]),('U',u,uz['q3t'][i])]:
            diffs[name]=max(diffs[name],float(np.max(np.abs(p-ref))));changed[name]+=int(p.argmax()!=ref.argmax())
        count+=1
assert count==expected_count and count>0,(count,expected_count)
result=dict(version='context-live-parity-v1',n=count,source_day=str(day),max_abs=diffs,changed_modes=changed,verified=[name for name in diffs if diffs[name]<2e-6 and changed[name]==0])
result['status']='exact_replay' if len(result['verified'])==len(diffs) else 'partial_replay'
out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
assert result['status']=='exact_replay'
