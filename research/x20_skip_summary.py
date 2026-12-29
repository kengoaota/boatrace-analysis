"""Research-only Japanese summary for the daily Actions report and snapshots."""
from x20_skip_signal import report, STATUS
PLACES='桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村'.split()
def percent(h,n):
    return f'{100*h/n:.2f}%（{h}/{n}R）' if n else '該当なし'
def reason(a):
    missing=[name for key,name in [('noCard','出走表'),('noWater','水面気象')] if a.get(key)]
    if missing:return '・'.join(missing)+'不足'
    return f"①勝率{a['win']:.2f}・モーター2連率{a['motor']:g}%"
def make_summary(day,rows,scheduled=None):
    records=[(e['k'],e['minute'],e['risk'],e['pay'],e['w'] in e['protect'],e['w'][:2] in e['pairs']) for e in rows]
    return render(day,report(rows),records,scheduled)

def render(day,a,rows,scheduled=None):
    def high(key):
        n,h,_=a[key]['rough']
        return percent(h,n)
    def hit(key,m):
        n,h=a[key][m][:2]
        return percent(h,n)
    def rate(key,m):
        r=a[key][m][6]
        return f'{r:.2f}%' if r is not None else '—'
    msg=[f'## {day}　荒れ予測（研究用）','',
         f"**見送り推奨の的中率　{high('skip')}**　｜　警戒条件なしの荒れ率　{high('normal')}",'',
         f"判定できた荒れレースの捕捉率　{percent(a['skip']['rough'][1],a['known']['rough'][1])}",'',
         '**見送り推奨** は荒れを避けたい場合の試験表示。荒れる確率の推定値が55%以上のときに表示する。収支への影響は券種別に確認する。出走表または水面気象が欠けた場合は判定保留。\n\n3連単の100円あたり払戻が3,000円以上なら荒れ。見送り推奨のうち確定したレースを分母とする。','',
         (f'番組{scheduled}R　' if scheduled is not None else '')+f"精算・予測照合済み{len(rows)}R　判定保留{a['unknown']['rough'][0]}R",'',
         '|区分|荒れ率|3連単的中率|回収率|2連単的中率|回収率|',
         '|---|---:|---:|---:|---:|---:|']
    for k,title in [('all','全件'),('skip','見送り推奨'),('normal','警戒条件なし'),('unknown','判定保留'),('retained','推奨分のみ除外')]:
        msg.append(f"|{title}|{high(k)}|{hit(k,'protect')}|{rate(k,'protect')}|{hit(k,'pairs')}|{rate(k,'pairs')}|")
    msg.extend(['',f"推奨分を見送った場合の収支差　3連単 {-a['skip']['protect'][5]:+,}円　／　2連単 {-a['skip']['pairs'][5]:+,}円",'',
        '3連単はK3＋100倍保持案。2連単はX20の5点。見送りによる変化は仮想集計。判定保留は警戒条件なしと区別し、推奨分のみ除外する集計には残す。','',
        '気象欄は事前に保存された風速・波高と観測表示。前のレース時点の場合もある。個々のレースに付く％は推定値。会場名を開くと各レースの判定が見られる。',''])
    for v in sorted({r[0][:2] for r in rows}):
        g=sorted([r for r in rows if r[0][:2]==v],key=lambda r:r[0])
        flagged=[r for r in g if r[2]['status']=='skip']
        name=PLACES[int(v)-1]
        msg.extend([f"<details><summary>{name}　見送り推奨 {len(flagged)}R　的中率 {percent(sum(r[3]>=3000 for r in flagged),len(flagged))}</summary>",'',
            '|R|判定|出走表・不足項目|風速・波高（観測表示）|確定払戻|3単|2単|','|---|---|---|---|---:|---|---|'])
        for k,t,z,price,triple,pair in g:
            water='—' if z.get('noWater') else f"{z['wind']:g}m/s・{z['wave']:g}cm（{z['mark']}）"
            state=STATUS[z['status']]
            if z['status']=='skip':state=f'**{state}**'
            if z.get('prob') is not None:state+=f" {int(1000*z['prob'])/10:.1f}%"
            msg.append(f"|{int(k[-2:])}R・{t}分前|{state}|{reason(z)}|{water}|{price:,}円|{'的中' if triple else '—'}|{'的中' if pair else '—'}|")
        msg.extend(['','</details>',''])
    return '\n'.join(msg)+'\n'
