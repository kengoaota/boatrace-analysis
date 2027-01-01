import x20_card_replay as cr
from pathlib import Path
import gzip,json
def predict(e,d,k,x):
    card,train,f,dist=cr.observe(e,d,k,x)
    a,_=cr.rank_attack(f,dist,e.past,k[:2])
    return dict(p=card['p'],a=a,line=card['line'],f=f,x={j:x.get(j) for j in ('entry','ex','st','weather','book')},dist=dist),train
def write():
    cr.forecast=predict
    data=[[d,k,p['p'],q,info,y] for d,k,p,q,info,y in cr.replay()]
    folder=Path('replay-prior')
    folder.mkdir(exist_ok=True)
    (folder/'rows.gz').write_bytes(gzip.compress(cr.encode(data),compresslevel=3,mtime=0))
if __name__=='__main__':write()
