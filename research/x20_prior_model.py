"""Pre-December course-conditional rates. Inputs stop at the original decision time."""
from math import exp,log
from x20_turn_model import M,S,Z,O,norm,clip
STYLES=(M,S,Z,O)
def matrix(f,entry,venue,archive,mode='base'):
    def hist(who,i):
        return archive.get(who+str(i),{}) if who else {}
    def prior(i):
        u=hist('*',i)
        return norm({m:u.get(m,0)+1 for m in STYLES})
    national={i:prior(i) for i in range(2,7)}
    rows=f['rows']
    line=f['line']
    def player(a):
        return entry[a][0] if entry else None
    def residual(a,i):
        pid=player(a)
        def part(j):
            pop,ind=hist('*',j),hist(pid,j)
            n=ind.get('n',0)
            return ind.get('rank',0)-n*pop.get('rank',0)/max(pop.get('n',0),1),n
        total,n=map(sum,zip(*(part(j) for j in range(1,7))))
        local,count=part(i)
        return clip((local+30*total/(n+25))/(count+30),1.2)
    st={a:residual(a,i) for i,a in enumerate(line,1)}
    p={}
    for i,a in enumerate(line,1):
        p[a]=rows[a]['win']*exp(-.22*st[a]) if mode=='pace' else rows[a]['win']
    p=norm(p)
    out=[]
    for i,a in enumerate(line[1:],2):
        raw=rows[a]['moves']['player']
        b=line[i-2]
        loc=hist(venue,i)
        per={j:hist(player(a),j) for j in range(2,7)}
        gains={}
        for m in STYLES:
            rate=national[i][m]
            local=(loc.get(m,0)+60*rate)/(loc.get('win',0)+60)
            # Compare style frequency with the same mix of winning courses.
            expected=sum(per[j].get('win',0)*national[j][m] for j in per)
            actual=sum(c.get(m,0) for c in per.values())
            rider=clip(log((actual+5)/(expected+5)),.85)
            course=clip(log((per[i].get(m,0)+3)/(per[i].get('win',0)*rate+3)),.65)
            water=clip(log(local/rate),.7)
            form=clip(log(local/max(raw[m],1e-8)),1.6)
            sign={M:1,S:-1,Z:-.2,O:0}[m]
            pressure=clip(st[b]-st[a],1.)*sign
            gains[m]={'base':0,'form':.35*form,'venue':.5*water,'rider':.6*rider+.25*course,
                      'pace':.20*pressure,'mix':.35*form+.55*rider+.20*course+.14*pressure}[mode]
        moves=norm({m:raw[m]*exp(gains[m]) for m in STYLES})
        out.extend((a,m,p[a]*moves[m]) for m in STYLES[:3])
    return sorted(out,key=lambda t:(-t[2],STYLES.index(t[1]),line.index(t[0])))
