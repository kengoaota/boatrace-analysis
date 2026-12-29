"""No odds or selections used. Daily expanding-window estimates use only prior-day settlements."""
import math

def features(entry,risk):
    if risk['status']=='unknown':return None
    values=[entry[str(i)] for i in range(1,7)]
    grade={'A1':1.,'A2':0.5,'B1':0.,'B2':-0.5}
    xs=[(win,top2/20,grade[r],motor/15) for win,top2,r,motor,_ in values]
    x=[]
    for col in zip(*xs):
        a=col[0]; rivals=col[1:]
        x.extend((a,a-max(rivals),a-sum(rivals)/5,max(col)-min(col)))
    x.extend((max(xs[j][0] for j in (1,2))-max(xs[j][0] for j in (3,4,5)),
              sum(win>=6 for win,*_ in xs)))
    w=risk['wind'];h=risk['wave']
    return [*x,w,h,int(w>=5 or h>=5),(w/5)*(xs[0][0]-5.5)]

def probability(model,x):
    if not x:return None
    logit=model['intercept']+sum(t*b for t,b in zip(x,model['beta']))
    return 1/(1+math.exp(-max(-35,min(35,logit))))

def assign(risk,card,model):
    p=probability(model,features(card,risk))
    if p is None:return dict(risk,prob=None)
    return dict(risk,prob=round(p,6),status='skip' if p>=0.55 else 'normal')

def fit(samples,weather):
    import numpy as np
    X=np.array([e['features'] for e in samples],float)
    if not weather:X=X[:,:-4]
    y=np.array([e['pay']>=3000 for e in samples],float)
    mean=X.mean(0);std=X.std(0);std[std<1e-6]=1
    a=np.column_stack((np.ones(len(y)),(X-mean)/std))
    penalty=np.eye(a.shape[1])*30;penalty[0,0]=0
    b=np.zeros(a.shape[1])
    for i in range(25):
        p=1/(1+np.exp(-np.clip(a@b,-35,35)))
        step=np.linalg.solve(a.T@((p*(1-p))[:,None]*a)+penalty,a.T@(p-y)+penalty@b)
        b-=step
        if abs(step).max()<1.e-9:break
    weights=b[1:]/std
    return dict(n=len(y),intercept=float(b[0]-weights@mean),beta=weights.tolist())
