"""Expose the archived wall forecast once without modifying the engine or its tickets."""
from copy import copy
from x20_attack_read import features,predict,summarize

class Preview:
    def __init__(self,model):
        self.model=model

    def forecast(self,v,r):
        self.dist=r['dist']
        self.f,state=self.model.forecast(v,r)
        return self.f,state

def observe(engine,d,k,x):
    view=copy(engine)
    tap=Preview(view.wall)
    view.wall=tap
    card,train=view.predict(d,k,x)
    return card,train,tap.f,tap.dist
