"""Frozen Q/T2/T3/U context adapter. Prior-day actual course, never current results."""
import numpy as np
from collections import defaultdict
from scipy.special import logsumexp
from conditional_live_adapter import ORD,margin,normal
def history(raw):
    return {k:defaultdict(list,{tuple(key) if isinstance(key,list) else key:[tuple(x) for x in rows] for key,rows in v}) for k,v in raw.items()}
def append(h,t,v,rows):
    if len(rows)!=6 or sorted(x[0] for x in rows)!=list(range(1,7)) or sorted(x[2] for x in rows)!=list(range(1,7)) or sorted(x[3] for x in rows)!=list(range(1,7)):raise ValueError('invalid actual course')
    actual={c:(reg,f,st) for l,reg,f,c,st in rows}
    wc=next(c for c,x in actual.items() if x[1]==1)
    for c,(reg,f,st) in actual.items():
        outer=actual.get(c+1);gap=outer[2]-st if outer and outer[2] is not None and st is not None else None
        event=(t,float(wc>c),float(wc==1),gap)
        for name,key in [('G',(reg,c)),('GV',(v,c)),('GN',c)]:h[name][key].append(event)
    for l,reg,f,c,st in rows:
        event=(t,l,f,c,st)
        h['H'][reg].append(event);h['L'][reg,v].append(event)
def fields(boats,v,times,h,t):
    S=np.zeros((6,12));E=np.zeros((6,8));M=np.zeros((6,8));R=np.zeros((6,8));D=np.zeros((6,49));G=np.zeros((6,8));hs=[]
    def trim(rows):return [x for x in rows if t-90<=x[0]<t]
    def avg(rows,fn):return sum(fn(x) for x in rows)/(len(rows)+12)
    for l in range(1,7):
        reg,g,n,loc,m,b=boats[l];a=trim(h['H'][reg]);hs.append(a);al=[x for x in a if x[1]==l];st=[x for x in a if x[4] is not None];sl=[x for x in al if x[4] is not None];short=[x for x in st if x[0]>=t-14]
        S[l-1,:6]=[avg(st,lambda x:(.17-x[4])*10),avg(sl,lambda x:(.17-x[4])*10),avg(short,lambda x:(.17-x[4])*10),avg(st,lambda x:abs(.17-x[4])*10),np.log1p(len(st))/5,np.log1p(len(sl))/5]
        R[l-1,0]=avg(al,lambda x:float(x[2]==1)-(.55 if l==1 else .12))
        M[l-1,:4]=[(n-5)/2,(loc-5)/2,(m-35)/20,(b-35)/20]
        a=trim(h['G'][reg,l]);lv=trim(h['GV'][v,l]);nv=trim(h['GN'][l])
        natp=(sum(x[1] for x in nv)+10*(6-l)/6)/(len(nv)+10);locp=(sum(x[1] for x in lv)+40*natp)/(len(lv)+40)
        gap=(sum(x[1] for x in a)+16*locp)/(len(a)+16)-locp
        l1=(sum(x[2] for x in lv)+20*.55)/(len(lv)+20);l1gap=(sum(x[2] for x in a)+16*l1)/(len(a)+16)-l1
        known=[x for x in a if x[3] is not None];ahead=[x for x in known if x[3]>=0];behind=[x for x in known if x[3]<0]
        ap=(sum(x[1] for x in ahead)+12*locp)/(len(ahead)+12)-locp;bp=(sum(x[1] for x in behind)+12*locp)/(len(behind)+12)-locp
        G[l-1]=[gap,l1gap,avg(known,lambda x:x[3]*10),ap,bp,np.log1p(len(a))/5,np.log1p(len(known))/5,locp]
    for l in range(6):
        s=S[l,0];s0=S[0,0];S[l,6:]=[s-s0,s-S[l-1,0] if l else 0,s-S[l+1,0] if l<5 else 0,s-S[:,0].mean(),(s-s0)*R[0,0],(s-s0)*float(l>0)]
    et=np.array(times,float);speed=(et.mean()-et)/.1
    for l in range(6):
        E[l]=[speed[l],speed[l]-speed[0],speed[l]-speed[l-1] if l else 0,speed[l]-speed[l+1] if l<5 else 0,(et>et[l]).sum()/5,speed[l]*S[l,0],speed[l]*M[l,2],1]
    for l in range(6):
        g=G;s=S[:,0];e=E[:,0]
        inside=g[:l].mean(axis=0) if l else np.zeros(8);outside=g[l+1:].mean(axis=0) if l<5 else np.zeros(8)
        prev=g[l-1] if l else np.zeros(8);nxt=g[l+1] if l<5 else np.zeros(8)
        pressure=np.array([(s[l]-s[j])*g[j,0] for j in range(6) if j!=l]);g2=g[1];g3=g[2]
        D[l]=np.r_[g[l],inside,outside,prev,nxt,float(l>1)*g2[0],float(l>2)*g3[0],(s[l]-s[1])*g2[0],(s[l]-s[2])*g3[0],(e[l]-e[1])*g2[0],(e[l]-e[2])*g3[0],pressure.mean(),float(l>1)*g2[3],float(l>2)*g3[3]]
    return S,D
def Q(q,S,D,params):
    q=normal(np.asarray(q,dtype=np.float32));a=ORD[:,0];p=margin(q[None,:])[0]
    if params['selected']!='Q_first' or params['selected_first']!='start_context_0.05':raise ValueError('Q spec mismatch')
    F=np.concatenate([S,D],axis=1);w=params['first'];X=np.clip((F-F.mean(axis=0))/np.asarray(w['scale']),-8,8)
    z=np.log(p.clip(1e-15))+X@np.asarray(w['weights']);p1=np.exp(z-logsumexp(z))
    return q*p1[a]/p[a]
def t2_field(t1,S,D):
    if t1.shape!=(6,183):raise ValueError('T1 feature mismatch')
    # T1 base: 39 static + four blocks of 36 (raw, centered, relative-to-lane1)
    W={w:t1[:,39+i*36:51+i*36] for i,w in enumerate((14,30,60,90))}
    blocks=[t1]
    for a,b in [(14,30),(14,90),(30,60),(60,90)]:
        diff=W[a]-W[b];blocks.extend([diff,diff-diff.mean(axis=0,keepdims=True)])
    blocks.extend([S[:,[0,1,2,3,6,7,8]],D[:,[0,1,2,3,4,8,16,24,32,40,41,42,43]]])
    return np.concatenate(blocks,axis=1).astype(np.float32)
def mixtures(q,t1,t2,m):
    q=normal(np.asarray(q,dtype=np.float32))
    t3=m['T3'][0]*q+m['T3'][1]*t1
    if m['U_selected']!='condition_10':raise ValueError('U spec mismatch')
    p=float(q[ORD[:,0]==0].sum());condition=int(np.digitize(p,[.4,.6]))*2+int(q.argmax()!=t1.argmax())
    w=m['U_weights'].get(str(condition),{'weights':m['U_weights']['global']})['weights']
    u=np.asarray(w)@np.stack([q,t1,t2])
    return t3,u
