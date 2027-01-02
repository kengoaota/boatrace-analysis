"""Pre-Jan 2 prequential replay. Only prior-day labels can update the model."""
from collections import defaultdict
from x20_podium_prior import load,resume,ORIGIN,rows,src,DAY
from x20_podium_model import Study
from x20_podium_grade import report
from x20_wall8_engine import dawn
from x20_wall_model import racers

def fallback(b):
    return dict(tickets=dict.fromkeys(('base','open','joint','full','empty'),b))

def previous(verbose=True):
    history,state=load()
    assert src.digest([history,state])=='4d2733b7530ff7a6827a7ef2a14cd3b958bccd5822ed05b0ef42eadb281a6cb1'
    follow=resume(state)
    trainer=Study(follow.courses)
    batches=defaultdict(list)
    for d,k,base,q,_,y,ip in rows():
        batches[d].append((k,base,q,y))
    pending=[]
    result=defaultdict(list)
    fingerprints=[]
    for d in sorted([*batches,ORIGIN]):
        keep=[]
        for when,at,w,train in pending:
            if at<dawn(d):
                assert when<d
                trainer.train(train,w)
            else:keep.append((when,at,w,train))
        pending=keep
        trainer.finish()
        if d==ORIGIN:break
        batch=batches[d]
        fixed=[]
        for k,b,q,_ in batch:
            code,joint,opened=history[d+'/'+k]
            if q:out,learn=trainer.predict(k,b,q,code,joint,opened)
            else:out,learn=fallback(b),None
            fixed.append((k,out,learn))
        fingerprints.append([d,src.digest([(k,out) for k,out,_ in fixed])])
        for (k,b,q,y),(key,out,learn) in zip(batch,fixed):
            assert key==k and b==out['tickets']['base']
            if not y.get('w'):continue
            if q and racers(y) and y.get('known'):
                pending.append((d,y['known'],y['w'],learn))
            names=(['jan1'] if d==DAY else ['dec','early' if d<'2026-12-19' else 'middle' if d<'2026-12-25' else 'late'])
            if d<DAY and q:
                names.append('weak' if out['ip']<.4 else 'mid' if out['ip']<.6 else 'strong')
            for name in names:result[name].append((d,k,out,y))
    print('DAWN',src.digest(fingerprints),[z.n for z in trainer.fits],flush=True)
    from x20_podium_scope import diagnose
    for name in ('dec','early','middle','late','jan1'):diagnose(name,result[name])
    if verbose:
        for name in ['dec','early','middle','late','weak','mid','strong','jan1']:
            report(name,result[name],name in ('dec','jan1'))
    return trainer,follow

if __name__=='__main__':previous()
