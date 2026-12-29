import x20_prefix_lab as lab
from x20_prefix_lab import emit
from x20_prefix_check import choose
from x20_anchor_rescue import plan,metrics
from x20_prefix_followup import choices
def collect(obs,kind,pred,e):
    choose(obs,kind,pred,e)
    if not e.get('ref'):return
    core=e['K3'];book=obs['od3'] or {}
    b=choices(core,e['ref'],e['extra'],book,pred[2])
    assert b['unchanged']==e['s_unchanged']
    early=e['bucket']=='early'
    e['ctrl']=plan(core,b['unchanged'],early,obs['pairs'],obs['t'][0],book,pred[2])
    for name,ts in e['ctrl'].items():
        e['ctrl'][name]=ts
    e['funnel']=None
    if early and b['prior']!=core:
        pairs=obs['pairs']
        first=[p for p in pairs if p[0]=='1']
        one=[p for p in book if p[:2] in first and book[p]>=30 and p[:2] not in {t[:2] for t in core}]
        e['funnel']=[1,bool(first),any(p[0]=='1' for p in pairs[2:]),any(p[0]=='1' and obs['t'][0] not in p for p in pairs[2:]),bool(one),any(p[2]==obs['t'][0] for p in one),b['prior'][-1][0]=='1',b['unchanged']!=core]
def main():
    lab.candidate=collect
    parts=lab.prepare()
    for k,g in parts.items():
        r=metrics([(e,e['ctrl']) for e in g])
        emit('scores_'+k,r)
        emit('flow_'+k,[sum(x) for x in zip(*(e['funnel'] for e in g if e['funnel']))])
        if k=='all':assert r['agree']['total'][:6]==[2652,340,12.82,350700,485880,135180]
        if k=='current':assert r['agree']['extra'][:6]==[92,1,1.09,9200,29560,20360]
    for name in ('day','v'):
        z=parts['all']
        emit('net_'+name,{v:{k:[x['total'][1],x['total'][5]] for k,x in metrics([(e,e['ctrl']) for e in z if e[name]==v]).items()} for v in sorted({e[name] for e in z})})
    for tag in ['all','current','28','priorFormat']:
        g=parts[tag]
        emit('sensitivity_'+tag,{k:lab.robust([dict(e,**e['ctrl']) for e in g],list(g[0]['ctrl']),k) for k in ['agree','K3']})
    emit('complete',True)
if __name__=='__main__':main()
