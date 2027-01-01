"""Separate outright win probability (all maneuvers) from one specific attack."""
from x20_turn_model import M,S,Z
VERSION='head-cover-v1'

def heads(f,mode='win'):
    line=f['line']
    rows=f['rows']
    p={a:(.5*(rows[a]['win']+rows[a]['tuned']) if mode=='blend' else rows[a][mode]) for a in line}
    order=sorted(line,key=lambda a:-p[a])
    rival=next(a for a in order if a!=line[0])
    moves=rows[rival]['moves']['player']
    return dict(version=VERSION,order=''.join(order),prob=[round(p[a],7) for a in order],
                outside=rival,move=max((M,S,Z),key=lambda m:moves[m]))
