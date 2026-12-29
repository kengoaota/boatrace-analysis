"""Supplementary disjoint trifecta portfolios, evaluated alongside the original methods."""
import hashlib,json
from x20_replay_cash import settle,summary
NAMES=['protect','tri','oneSwap','cap3','last3','stack','ref']
def mix(base,picks,prior):
    def unique(q):return list(dict.fromkeys(q))
    assert len(picks)==len(set(picks))==3 and base and len(set(base))==len(base)
    all_t=unique(base+picks)
    out=dict(protect=base,tri=picks,oneSwap=unique(base[:-1]+picks+base)[:len(base)],
        cap3=all_t[:3],last3=unique(base[-1:]+picks)[:3],stack=all_t,ref=prior)
    assert len(out['oneSwap'])==len(base) and len(out['cap3'])==len(out['last3'])==3
    return out
def metrics(rows):
    y=summary(rows);top=sorted([x[4] for x in rows],reverse=True)
    return y+[sum(p>=3000 for p in top),sum(p>=10000 for p in top),
        round(100*(y[4]-sum(top[:10]))/y[3],2) if y[3] else None]
def stats(items):
    return {k:metrics([settle(e,q[k]) for e,q in items]) for k in NAMES}
def report(days,emit):
    all_=[];full=[]
    for d,g in sorted(days.items()):
        z=[(e,mix(e['protect'],b['picks'],e['ref'])) for e,b in g if b['status']=='alert']
        all_.extend(z)
        pred=sorted([[e['k'],e['minute'],*[q[k] for k in NAMES]] for e,q in z])
        emit('roughMixHash_'+d,hashlib.sha256(json.dumps(pred,separators=(',',':')).encode()).hexdigest())
        emit('roughMix_'+d,stats(z))
        every=[(e,mix(e['protect'],b['picks'],e['ref']) if b['status']=='alert' else
            {k:e['ref'] if k=='ref' else e['protect'] for k in NAMES}) for e,b in g]
        full.extend(every)
        panel=sorted([[e['k'],e['minute'],*[q[k] for k in NAMES]] for e,q in every])
        emit('roughFullHash_'+d,hashlib.sha256(json.dumps(panel,separators=(',',':')).encode()).hexdigest())
        emit('roughFull_'+d,stats(every))
    emit('roughMix_since_20261230',stats(all_))
    emit('roughMix_current_since_20261230',stats([(e,q) for e,q in all_ if e['source']=='third_place_marginal_fallback']))

    emit('roughFull_since_20261230',stats(full))
    emit('roughFull_current_since_20261230',stats([(e,q) for e,q in full if e['source']=='third_place_marginal_fallback']))
    if days:
        import os
        if os.getenv('GITHUB_STEP_SUMMARY'):
            d=max(days)
            with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as out:
                out.write(display(d,days[d],stats(all_)))
def display(d,items,total):
    z=[(e,mix(e['protect'],b['picks'],e['ref'])) for e,b in items if b['status']=='alert']
    rough=sum(e['pay']>=3000 for e,_ in z)
    known=[e for e,b in items if b['status'] in ('alert','below_floor')]
    def rate(n,m):return f'{n}/{m}R（{100*n/m:.2f}%）' if m else '該当なし'
    lines=['','### 荒れ候補と3連単の検証（研究専用）','',
        f"{d}　荒れ警戒の的中率 {rate(rough,len(z))}　捕捉率 {rate(rough,sum(e['pay']>=3000 for e in known))}　判定保留 {len(items)-len(known)}R",
        '', '3連単の100円あたり払戻が3,000円以上なら荒れ。15分前の最低オッズが15倍以上のレースを抽出。締切前入力を翌日に照合した試算。', '',
        '|範囲|方式|的中率|うち荒れ的中|回収率|収支|上位10件ゼロ|','|---|---|---:|---:|---:|---:|---:|']
    def pct(x):return f'{x:.2f}%' if x is not None else '—'
    for label,a in [('当日',stats(z)),('12/30以降',total)]:
        for k,name in [('protect','K3＋100倍保持'),('tri','逆転3点'),('cap3','既存優先の合計3点'),('stack','重複を除いた併用')]:
            v=a[k]
            lines.append(f'|{label}|{name}|{rate(v[1],v[0])}|{v[10]}R|{pct(v[6])}|{v[5]:+,}円|{pct(v[12])}|')
    return '\n'.join(lines)+'\n'
