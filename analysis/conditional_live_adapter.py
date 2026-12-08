"""Frozen K, N, O4 forward inference; no results, odds, or retraining."""
import numpy as np
from itertools import permutations
from scipy.special import logsumexp
ORD=np.array(list(permutations(range(6),3)));a,b,c=ORD.T
GROUPS=np.stack([np.flatnonzero(a==l) for l in range(6)])
def soft(x):
    return np.exp(x-logsumexp(x,axis=-1,keepdims=True))
def normal(x):
    x=np.asarray(x,float).clip(1e-15)
    return x/x.sum(axis=-1,keepdims=True)
def margin(q):
    return np.column_stack([q[:,a==l].sum(axis=1) for l in range(6)])
def calibrated(qs,k):
    # Historical artifact quantization is part of the downstream feature contract.
    return {n:soft(np.log(np.asarray(qs[n],dtype=np.float32).astype(float).clip(1e-15))/k['temperatures'][n]) for n in k['components']}
def K(qs,k):
    q0=calibrated(qs,k);base=q0['A_current14'];n=len(base)
    if k['selected']=='A_current14':return base
    if k['selected']!='pressure_0.01_all':raise ValueError('unsupported K frozen specification')
    features=[]
    for name in k['components']:
        q=q0[name]
        features.extend([margin(q),np.column_stack([q[:,(ORD==l).any(axis=1)].sum(axis=1) for l in range(6)])])
    st=np.clip((np.stack(features,axis=2)-np.asarray(k['strength_mean']))/np.asarray(k['strength_std']),-5,5)
    joint=np.zeros((n,6,6,6));joint[:,a,b,c]=base
    p12=joint.sum(axis=3);p1=p12.sum(axis=2)
    p2=np.divide(p12,p1[:,:,None],out=np.zeros_like(p12),where=p1[:,:,None]>0)
    p3=np.divide(joint,p12[:,:,:,None],out=np.zeros_like(joint),where=p12[:,:,:,None]>0)
    lane=np.arange(6);di=st-np.concatenate([st[:,:1],st[:,:-1]],axis=1);do=st-np.concatenate([st[:,1:],st[:,-1:]],axis=1);di[:,0]=0;do[:,-1]=0
    def infer(prior,prev,par):
        if par is None:return prior
        blocks=[st,di,do]
        for l in prev:
            s=st[:,l:l+1,:];g=((lane-l)/5)[None,:,None]
            blocks.extend([st-s,st*s,g*st,g*s])
        F=np.concatenate(blocks,axis=2);valid=prior>0
        F=F-(F*valid[:,:,None]).sum(axis=1,keepdims=True)/valid.sum(axis=1)[:,None,None]
        X=np.clip(F/np.asarray(par['scale']),-8,8)
        return soft(np.where(valid,np.log(prior.clip(1e-15))+X@np.asarray(par['weights']),-np.inf))
    params=k['parameters'];r1=infer(p1,[],params[0]);r2=np.zeros_like(p2);r3=np.zeros_like(p3)
    for i in range(6):
        r2[:,i]=infer(p2[:,i],[i],params[1])
        for j in range(6):
            if i!=j:r3[:,i,j]=infer(p3[:,i,j],[i,j],params[2])
    return r1[:,a]*r2[:,a,b]*r3[:,a,b,c]
def N(qs,k,n,Kq,venue,race):
    cond=normal(np.asarray(Kq,dtype=np.float32));pcond=margin(cond);cal=calibrated(qs,k);F=[pcond]
    for name in n['components']:
        q=cal[name];p=margin(q);t=np.column_stack([q[:,(ORD==l).any(axis=1)].sum(axis=1) for l in range(6)])
        F.extend([p,t,p[:,0,None]-p[:,1:],np.sort(p[:,1:],axis=1)])
    X=np.column_stack([*F,np.eye(24)[np.asarray(venue,int)-1],np.asarray(race,float)/12])
    X=np.clip((X-n['mean'])/n['scale'],-8,8)
    p=pcond[:,0] if n['selected_binary']=='frozen' else n['binary'].predict_proba(X)[:,1]
    o=normal(pcond[:,1:]) if n['selected_outside']=='frozen' else n['outside'].predict_proba(X)
    first=np.column_stack([p,(1-p[:,None])*o])
    return cond*first[:,a]/pcond[:,a]
def O4(Nq,params,venue):
    prior=normal(np.asarray(Nq,dtype=np.float32));sel=params['selected']
    if sel=='N_two_head':return prior
    family,kind=sel.rsplit('_',1);w=params['parameters'][family];v=np.asarray(venue,int)-1
    p=prior[:,GROUPS].sum(axis=2);h=prior[:,GROUPS]/p[:,:,None]
    fp=np.asarray(w['first']);cp=np.asarray(w['conditional'])
    local=fp[7:].reshape(24,6)[v] if len(fp)>7 else 0
    f=soft((1+fp[0])*np.log(p.clip(1e-15))+fp[1:7]+local)
    if kind=='joint':
        sc=np.exp(cp[0]+cp[1:7][None,:]+(cp[7:][v,None] if len(cp)>7 else 0))
        h=soft(np.log(h.clip(1e-15))*sc[:,:,None])
    q=np.empty_like(prior);q[:,GROUPS]=f[:,:,None]*h
    return q
def infer(qs,k,n,o,v,r):
    kq=K(qs,k);nq=N(qs,k,n,kq,v,r);oq=O4(nq,o,v)
    out={'K_conditional':kq,'N_two_head':nq,'O4_venue':oq}
    for q in out.values():
        if not np.isfinite(q).all() or not np.allclose(q.sum(axis=1),1):raise ValueError('chain distribution invalid')
    return out
