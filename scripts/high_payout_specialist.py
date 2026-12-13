"""Research-only high-odds ranker. No X20 inputs, outcomes, or fitted coefficients."""
import itertools
import math
from collections import defaultdict

TICKETS=[''.join(t) for t in itertools.permutations('123456',3)]
BANDS={'mid':(20,50),'large':(50,100),'long':(100,math.inf)}

def rank(boats,quotes,earlier=None):
    for vector in [quotes]+([] if earlier is None else [earlier]):
        if len(vector)!=120 or any(not math.isfinite(x) or x<=0 for x in vector):
            raise ValueError('incomplete odds')
    # Smooth noisy tail prices using the support for each finish and each ordered pair.
    marginal=defaultdict(float)
    pair=defaultdict(float)
    for t,o in zip(TICKETS,quotes):
        for j,l in enumerate(t):
            marginal[j,l]+=1/o
        pair[t[:2]]+=1/o
    # Sequential strength model, smaller course advantage in the second and third positions.
    strength={}
    for lane in '123456':
        b=boats.get(lane)
        skill=0.
        if b:
            skill=(.11*(b['national3']-5)+.05*(b['local3']-5)+.07*(b['motor3']-5)
                   +.09*(3.5-b['ex_rank'])-.035*b['st_bucket']
                   +{'A1':.15,'A2':.05,'B1':-.05,'B2':-.15}.get(b['grade'],0.))
        course=b['course'] if b else int(lane)
        for j,w in enumerate((1,.48,.25)):
            strength[j,lane]=math.exp(skill+w*(1.1,.35,.18,0,-.25,-.55)[course-1])
    scores=[]
    for i,t in enumerate(TICKETS):
        seq=1.
        for j,l in enumerate(t):
            seq*=strength[j,l]/sum(strength[j,b] for b in '123456' if b not in t[:j])
        support=math.prod(marginal[j,l] for j,l in enumerate(t))
        change=0 if earlier is None else max(-.5,min(.5,math.log(earlier[i]/quotes[i])))
        scores.append(.45*math.log(seq)+.30*math.log(support)+.10*math.log(pair[t[:2]]*marginal[2,t[2]])
                      -.15*math.log(quotes[i])+.20*change)
    return {name:[TICKETS[i] for i in sorted(range(120),key=lambda i:-scores[i]) if lo<=quotes[i]<hi]
            for name,(lo,hi) in BANDS.items()}
