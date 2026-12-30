"""Build a day-locked model before live publishing. Run in the pinned training checkout.
Never uses the current day's race data. The prior training base is immutable.
"""
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import hashlib,json,gzip,subprocess as sp,sys
import numpy as np

BASE='2026-12-30'
BASE_SHA='6a0ee879b83cfb2d2683dc6a06eaf3d7e95e41c9c8eeaaf93095a59af4209e02'
JST=timezone(timedelta(hours=9))

def git(folder,*args,output=None):
    return sp.run(['git','-C',folder,*args],check=True,stdout=output).stdout

def snapshot(repo,since):
    head=git(repo,'rev-parse','HEAD',output=sp.PIPE).decode().strip()
    git(repo,'fetch','--no-tags','--filter=blob:none','--shallow-since='+since+'T00:00:00Z','origin',head)
    return head

def history(repo,fields,path):
    with open(path,'w') as f:
        git(repo,'log','--first-parent','--format=@%ct','--name-only','--no-renames','--',*fields,output=f)
def observations(day):
    pages=['live/'+day+'/'+k+'/' for k in ('results','timed','morning_entries','recovery_entries','exhibition_live')]
    data=[day+'/'+k+'/' for k in ('predictions','axis_predictions','x20_predictions','exacta_x20_predictions')]
    git('live-snapshot','sparse-checkout','set','--no-cone',*['/'+k for k in pages],'/live/'+day+'/schedule.json')
    git('ind-snapshot','sparse-checkout','set','--no-cone',*['/'+k for k in data])
    history('ind-snapshot',data[:3],'changes.txt')
    history('ind-snapshot',data[3:],'side.txt')
    history('live-snapshot',pages,'settlements.txt')
    f=Path('prior-input.gz')
    sp.run([sys.executable,'research/x20_forward_inputs.py',day,str(f)],check=True)
    source=f.read_bytes()
    rows=json.loads(gzip.decompress(source))
    stats=json.loads(Path(str(f)+'.json').read_bytes())
    assert stats['scheduled']>=len(rows)==stats['settled'] and all(r['day']==day for r in rows)
    assert len({r['k'] for r in rows})==len(rows)
    return rows,dict(sha=hashlib.sha256(source).hexdigest(),scheduled=stats['scheduled'],settled=len(rows))

def main(day,folder):
    assert day==datetime.now(JST).date().isoformat() and day>BASE
    root=Path(folder)/'calibration'
    batches=root/'batches';weights=root/'weights'
    for p in (batches,weights):p.mkdir(exist_ok=True,parents=True)
    out=weights/(day+'.json')
    if out.exists():return
    for n in ['changes','settlements','side']:Path(n+'.txt').touch()
    sys.path.insert(0,str(Path('research').absolute()))
    from x20_calibration_fit import block,fit,canonical
    base=Path('research/model_input/x20_through_20261229.npz')
    assert hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA
    with np.load(base,allow_pickle=False) as b:parts=[dict(b)]
    missing=[];head=None
    cursor=date.fromisoformat(BASE)
    while cursor.isoformat()<day:
        d=cursor.isoformat();cursor+=timedelta(days=1)
        f=batches/(d+'.npz');info=batches/(d+'.json')
        if f.is_file():
            assert not missing and hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(info.read_bytes())['block']
            with np.load(f,allow_pickle=False) as existing:part=dict(existing)
        else:
            assert not info.exists()
            if not head:
                since=(date.fromisoformat(d)-timedelta(days=2)).isoformat()
                head=dict(live=snapshot('live-snapshot',since),ind=snapshot('ind-snapshot',since))
            rows,meta=observations(d)
            if not rows:
                # No valid settlements must not silently become negative training examples.
                raise RuntimeError('No graded observations for '+d)
            part=block(parts,rows)
            np.savez_compressed(f,**part)
            meta.update(head,day=d,block=hashlib.sha256(f.read_bytes()).hexdigest())
            info.write_text(canonical(meta)+'\n')
            missing.append(d)
        parts.append(part)
    model=fit(parts,day)
    assert model['train'][0]>=4586 and model['train'][1]>=2875
    tmp=out.with_suffix('.tmp')
    tmp.write_text(canonical(model)+'\n')
    tmp.replace(out)
    print('Daily X20 model',day,'new input days',missing,'fitted rows',model['train'])
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
