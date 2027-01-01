"""A single overall choice including the escape, alongside the original challenger."""
from x20_turn_model import M,S,Z,E,TYPES

VERSION='scenario-v1'
def scenario(f,attack):
    line=f['line']
    rows=f['rows']
    choices=[(a,m,rows[a]['win']*rows[a]['moves']['player'][m])
             for m in (M,S,Z) for a in line[1:]]
    choices.sort(key=lambda t:-t[2])
    ranked=[[a,m,round(p,7)] for a,m,p in choices[:3]]
    assert ranked[0]==attack['paths'][0]
    # Keep an inside win separate from a decisive escape.
    inside=line[0]
    escape=rows[inside]['win']*TYPES[0][E]
    a,m,p=max([(inside,E,escape),choices[0]],key=lambda r:r[2])
    return dict(version=VERSION,boat=a,move=m,prob=round(p,7),ranked=ranked)

def judge(plan,win,style):
    actual=[win[0],style]
    return (actual==[plan['boat'],plan['move']],
            next((j for j,row in enumerate(plan['ranked'],1) if row[:2]==actual),0))
