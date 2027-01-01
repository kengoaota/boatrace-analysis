"""Evaluate a preselected joint model, never pass outcomes to the predictions."""
import json
from collections import defaultdict,Counter
from x20_attack_eval import load,fit,features,predict,measure,report,summary,settle,label
from x20_attack_read import IN,M,S,Z,O,summarize
from x20_scene_source import digest

def challenger(tickets,dist,f,pr):
    # Trial one ticket for the strongest named outside attack. No expansion.
    line=f['line']
    a,style,prob=summarize(pr)['counter']
    if style==O:return tickets
    behind=line[line.index(a)+1:]
    def plausible(t):
        if t[0]!=a:return False
        if style==S:return t[1]==line[0]
        if style==Z:return line[0] in t[1:]
        return bool(behind and behind[0] in t[1:])
    alt=max((t for t in dist if plausible(t)),key=dist.get,default=None)
    if not alt or alt in tickets or dist[alt]<.75*dist[tickets[-1]]:return tickets
    return tickets[:-1]+[alt]

def compare(rows,tag,models,header):
    groups={'before':Counter(),'after':Counter()}
    extra=defaultdict(Counter)
    daily=defaultdict(Counter)
    book=defaultdict(Counter)
    changed=Counter()
    cash=[[],[]]
    locked=[]
    attack=Counter()
    for d,k,f,x,old,dist,y in rows:
        fr=features(f,x)
        before=predict(f,fr,'current')
        after=predict(f,fr,tag.rstrip('+'),models.get(tag.rstrip('+'),()),models['head'] if tag.endswith('+') else ())
        new=challenger(old,dist,f,after)
        assert len(new)==len(set(new))==8
        locked.append([d,k,summarize(before),summarize(after),old,new])
        if y.get('w'):
            for bag,picks in zip(cash,[old,new]):
                bag.append(settle(dict(y,day=d,v=k[:2]),picks))
            changed['swaps']+=int(new!=old)
        ans=label(f,y)
        if not ans:continue
        for name,pr in [('before',before),('after',after)]:
            g=measure(pr,ans)
            groups[name].update(g)
            b=book[bool(x['book']),name]
            b.update(g)
            best=summarize(pr)['counter']
            attack[name,best[1]]+=1
            winner=max(f['line'],key=lambda a:sum(v for t,v in pr.items() if t[0]==a))
            extra[name]['first']+=winner==ans[0]
            extra[name]['inside']+=(ans[1:]==IN)
            extra[name]['predI']+=round(pr[f['line'][0]+IN],5)
            for name2 in ('two','lead','out','style','bs','cond','n'):
                daily[d][name,name2]+=g[name2]
        if ans[1:]!=IN:
            for n,pr in [('before',before),('after',after)]:
                a=ans[0]
                sty=max((t for t in pr if t[0]==a),key=pr.get)[1:]
                extra[n][ans[1:]]+=int(sty==ans[1:])
    print('FOLD',header,tag,'samples',len(locked),digest(locked),dict(changed))
    report(groups)
    for n in groups:
        print('CHECK',n,dict(extra[n]),'by alternative',[(s,attack[n,s]) for s in (M,S,Z,O)])
    for n,bag in enumerate(cash):
        print('CHECK','tickets',n,summary(bag))
    print('CHECK','daily',[(d,q['after','lead']-q['before','lead'],round(q['after','bs']-q['before','bs'],4)) for d,q in sorted(daily.items())])
    report(book)
