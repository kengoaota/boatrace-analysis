"""Frozen rider_14d feature contract from annual_exhibition_windows_audit.py."""
import itertools
import numpy as np
VERSION='exhibition14-dual-v1'
ORD=np.array(list(itertools.permutations(range(6),3)))
def base_features(boats,venue):
    feats=[]
    for l in range(1,7):
        reg,g,n,local,m,b=boats[l]
        lane=np.eye(6)[l-1];grade=[g==a for a in ('A1','A2','B1')]
        rate=[(n-5)/2,((local or n)-n)/2,(m-35)/20 if m else 0,(b-35)/20 if b else 0]
        feats.append(np.r_[lane,grade,rate,np.outer(np.eye(24)[venue-1],lane).ravel(),(l-3.5)*rate[0],(l-3.5)*rate[2]])
    return np.asarray(feats,float)
def shape_and_raw(times):
    times=np.asarray(times,float)
    raw=(times.mean(axis=1,keepdims=True)-times)/.1
    t=-np.clip((times-times.mean(axis=1,keepdims=True))/np.maximum(times.std(axis=1,keepdims=True),.04),-2.5,2.5)
    rank=.5-((times[:,:,None]>times[:,None,:]).sum(axis=2)+.5*((times[:,:,None]==times[:,None,:]).sum(axis=2)-1))/5
    return np.stack([t,raw,rank,t*np.abs(t)],axis=2),raw
def past_row(raw,a,n,b,m):
    a=a/(n+12);b=b/(m+12)
    return [a,b,raw-a,raw-b,np.log1p(n)/5]
def extra(times,past):
    shape,_=shape_and_raw(times)
    return np.concatenate([shape,past,past-past.mean(axis=1,keepdims=True)],axis=2)
def probabilities(x,w):
    z=np.exp(np.clip(np.stack([x@a for a in w],axis=1),-30,30))
    i,j,k=ORD.T
    q=z[:,0,i]/z[:,0].sum(axis=1)[:,None]
    q*=z[:,1,j]/(z[:,1].sum(axis=1)[:,None]-z[:,1,i])
    q*=z[:,2,k]/(z[:,2].sum(axis=1)[:,None]-z[:,2,i]-z[:,2,j])
    if not np.allclose(q.sum(axis=1),1):raise ValueError('probability normalization')
    return q
