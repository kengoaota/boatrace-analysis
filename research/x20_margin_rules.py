"""2026-12-30 exploratory margin checks. Exclude current-day labels from all rules."""
def alternatives(b,book,p,market):
    out={'mass':b}
    eligible=book=='three' and len(b)>1
    retained=sum(p[t] for t in b[:-1])
    def drop(ok):return b[:-1] if eligible and ok else b
    out['proxy']=drop(True)
    out['guard']=drop(retained>=.79)
    out['half']=drop(retained+.5*p[b[-1]]>=.8)
    out['under']=drop(eligible and p[b[-1]]<market[b[-1]])
    out['small']=drop(p[b[-1]]<=1/30)
    out['secondLast']=b[:-2]+b[-1:] if eligible else b
    out['uniform79']=b[:-1] if retained>=.79 else b
    return out
