"""Sensitivity only. Replay no later than Dec 28."""
from x20_rescue_lab import collect,lab,emit
from x20_anchor_rescue import plan,metrics
from x20_prefix_followup import capture,START_TS,choices,ARMS
from x20_boundary_shadow import extract,partition
from x20_replay_cash import settle,summary
cuts=(50,70,80,90,100,110,120,150,200)
def pick(obs,kind,pred,e):
    collect(obs,kind,pred,e)
    if not e.get('ref'):return
    book=obs['od3'] or {}
    before=extract(book,pred[2],e['ref'])
    after=dict(before)
    after.update({p:pred[2][p] for p,v in book.items() if v>=30})
    def run(s):
        b=choices(e['K3'],e['ref'],e['extra'],book,s)
        return b,partition(b,book,s)
    b,p=run(after)
    assert (b,p)==run(before)
    z=plan(e['K3'],b['unchanged'],e['bucket']=='early',obs['pairs'],obs['t'][0],book,after)
    assert z==e['ctrl']
    e['limits']={}
    for n in cuts:
        e['limits'][n]=z['agree'] if z['agree']==z['K3'] or book[z['agree'][-1]]>=n else z['wide']
    assert e['limits'][100]==z['protect']
    e['exactCtrl']={'base':e['m10'],'X20':obs['pairs']}
    for key in ('protect','wide'):
        top=e['m10']
        if z[key]!=z['agree'] and z[key][-1][:2] not in top:top=top[:9]+[z[key][-1][:2]]
        e['exactCtrl'][key]=top
        assert len(set(top))==10
def main():
    assert capture({'decision':START_TS-1},{},[]) is None
    assert capture({'decision':START_TS},{},[])=={}
    lab.candidate=pick
    groups=lab.prepare()
    for tag,g in groups.items():
        rows=[(e,{k:e['ctrl'][k] for k in ARMS}) for e in g]
        emit('controls_'+tag,metrics(rows))
        emit('sweep_'+tag,{n:summary([settle(e,e['limits'][n]) for e in g]) for n in cuts})
        emit('exact_'+tag,{k:summary([settle(e,e['exactCtrl'][k]) for e in g]) for k in ('base','X20','protect','wide')})
        if tag in ('all','current'):
            z=[dict(e,control=e['ctrl']['protect']) for e in g]
            emit('ref_'+tag,lab.robust(z,['control'],'ref')['control'])
    diffs=[]
    for e in groups['all']:
        old=e['ctrl']['agree'];new=e['ctrl']['protect']
        if old==new:continue
        a,b=[settle(e,t) for t in (old,new)]
        diffs.append([e['day'],e['k'],e['source'],old[-1],new[-1],b[3]-a[3],b[5]-a[5]])
    assert len(diffs)==42 and sum(r[-2] for r in diffs)==7820
    emit('changes',diffs)
    emit('complete',True)
if __name__=='__main__':main()
