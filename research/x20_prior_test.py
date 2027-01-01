from collections import Counter,defaultdict
from pathlib import Path
import json,gzip,math
from x20_prior_model import matrix
from x20_wall_model import racers
from x20_turn_model import M,S,Z
def slate():
    return json.loads(gzip.decompress(Path('replay-prior/rows.gz').read_bytes()))
def measure():
    raw=slate()
    archive=json.loads(Path('prior-store/predec.json').read_text())
    data=defaultdict(Counter)
    spread=defaultdict(lambda:defaultdict(Counter))
    roster=Counter()
    w=json.loads(Path('published/2027-01-01/wall8.json').read_text())['races']
    for d,k,tickets,q,info,y in raw:
        if not racers(y) or not y.get('style'):continue
        f,x=q['f'],q['x']
        entry=x['entry']
        line=f['line']
        truth=(y['w'][0],y['style'])
        outside=truth[0]!=line[0]
        day=d[5:]
        groups=['jan'] if d[0:4]=='2027' else ['dec','early' if day<'12-19' else 'mid' if day<'12-25' else 'late']
        if groups==['jan'] and isinstance(w[k].get('attackMatch'),bool):groups+=['live']
        if entry:
            roster['slots']+=6
            roster['seen']+=sum(str(v[0])+'3' in archive for v in entry.values())
        for mode in ('base','form','venue','rider','pace','mix'):
            ranked=matrix(f,entry,k[:2],archive,mode)
            unique=[r for j,r in enumerate(ranked) if r[1] not in [s[1] for s in ranked[:j]]]
            if mode=='base':
                assert [[a,m,round(p,7)] for a,m,p in unique]==q['a']['paths']
                old=unique
            hit=lambda t:truth==tuple(t[:2])
            top=hit(ranked[0])
            top3=any(map(hit,ranked[:3]))
            former=any(map(hit,old))
            win=truth[0]==ranked[0][0]
            loss=sum((p-int(hit((a,m))))**2 for a,m,p in ranked)
            stat=Counter(n=1,out=outside,head=win,one=top,common=hit(old[0]) and top,
                         orig=former,tri=top3,added=top3 and not former,lost=former and not top3,
                         bytype=any(map(hit,unique)),brier=loss,
                         trueprob=ranked[0][2],p3=sum(r[2] for r in ranked[:3]))
            for group in groups:
                data[mode,group].update(stat)
            if groups[0]=='dec':
                for key in (d,k[:2]):spread[mode][key].update(stat)
    print('DATA ids',roster)
    for mode in ('base','form','venue','rider','pace','mix'):
        for g in ['dec','early','mid','late','jan','live']:
            c=data[mode,g]
            print('SCORE',mode,g,*(c[i] for i in 'n out head one common orig bytype tri added lost'.split()),round(c['brier']/max(1,c['n']),6),round(c['trueprob'],1),round(c['p3'],1))
        for length in (2,10):
            for label,target in [('one','one'),('orig','tri')]:
                diff=[v[target]-spread['base'][k][label] for k,v in spread[mode].items() if len(k)==length]
                print('PAIR',mode,length,target,len(diff),sum(i>0 for i in diff),sum(i<0 for i in diff),min(diff),max(diff))
    assert data['base','dec']['n']==3654 and data['base','dec']['one']==420
if __name__=='__main__':measure()
