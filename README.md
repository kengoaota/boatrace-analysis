# boatrace-analysis

BOAT RACE公式配布の全国開催分から、番組表（B）と確定競走成績（K）のLZH原本を収集します。

- 毎日06:00 JSTに前日までの直近3日を確認します。定期収集の開始対象日は2026年12月1日です。
- 日付を指定して再取得する場合は、GitHubのActionsで **BOAT RACE daily collection → Run workflow** を開き、`race_date` に `YYYY-MM-DD` を入力します。
- LZHの展開、開催日、会場ブロック、B/Kの対応を確認した日を、`boatrace-data` ブランチの `raw/YYYY-MM-DD/` に保存します。番組表にだけ載る会場は、その番号を日別の `manifest.json` と実行結果に記録します。
- 日別のmanifestには原本のSHA-256、取得元、会場番号を保存します。保存済みの日は検証のみ行い、原本を上書きしません。
- 取得・検証に失敗した日はActionsの実行結果に表示されます。同じ実行で検証を通過した他の日は保存します。

[BOAT RACE公式ダウンロード](https://www.boatrace.jp/owpc/pc/extra/data/download.html)

## 当日の取得

**BOAT RACE intraday collection** は下記の締切連動方式で起動します。すぐに取得する場合は **Run workflow** を実行します。`venue` は会場コード（1〜24）で、空欄なら全開催場です。

- `boatrace-live` の `live/YYYY-MM-DD/snapshots/` に、旧方式の手動実行時に、当日のレース一覧と締切まで35分以内の出走表・直前情報・2連複オッズを保存します。公開済みデータがある項目だけを収録します。
- 2連複オッズは取得時刻と公式の更新時刻を記録し、締切後に取得した値を除きます。発売前・欠場等の数値がない組み合わせは `null` です。
- 確定した着順・払戻・スタート情報は `live/YYYY-MM-DD/results/` にレース別で保存します。2連複払戻は `payout_2f` でも参照できます。結果ページの取得に失敗したレースは次の当日実行で再試行します。
- Actionsが予定時刻より遅れて起動することや、公式サイトが未発表のことがあります。実際の取得時刻を判断基準にしてください。

## 締切時刻に合わせた収集と3連複予測

06:00 JSTの既存B/K収集と、当日の番組取得・朝の固定予測を別ジョブで実行します。
当日処理は07:27〜23:57 JSTの各時・27分と57分に起動し、起動済みのジョブが
各レースの投票締切20・15・10・8分前を監視します。締切の変更は公式一覧の
再確認で反映し、旧締切の観測は別ファイルとして保存します。公式一覧に
独立した発走時刻がない場合はnullを保存します。

- 全国の予定と観測を `boatrace-live` の `live/YYYY-MM-DD/` 以下に保存します。
- `timed` は取得予定、実取得、公式更新、締切、取得遅延とタイミング別欠測を記録します。
- `predictions_latest.json` は朝の1点、直前の1点または見送り・保留と理由を締切順で表示します。
- `backtest_day.json` は、15・10・8分の観測済み予測を結果確定後に会場別で採点します。
- `closing` は公式が「締切時オッズ」と表示した観測だけを保存します。
- `manifest_timed.json` は予定枠ごとの取得・欠測を集計します。

v0.3の元の係数・会場条件を収録しています。データ不足の会場に購入条件を補いません。
E_soft_comboは見比べるため並行計算します。独立期間での会場別改善を確認するまで
予測の正式採用には固定方式を用います。風向は参考情報としてのみ保存し、正式計算では
方位由来の2特徴量をゼロにします（北風と仮定しません）。風速と波高は従来通り使用します。
既存係数は保持しますが、この入力方針は v0.3-direction-neutral-v1 として区別し、
回収率を別集計します。新方針の長期成績は未検証です。締切後の払戻や締切オッズは入力に使いません。

既存の2連複収集は8分前の保存に含まれ、旧収集も手動の `legacy` で実行できます。
既存のB/K原本・JSONパスは保持しています。無料の標準公開リポジトリランナーを使用し、
Artifactsへのアップロードは行いません。GitHubの起動遅延等による取得漏れはmanifestで確認できます。

### 実行時間の節約（economy）
30分間隔の起動は維持し、公式一覧を確認後、監視枠内に締切20分前以降の観測予定がない場合は早期終了します。5分の締切変更余裕を持ち、締切不明・直近未確定レース・未処理の確定結果・公式一覧取得失敗がある場合は監視を継続します。回収済みのオッズは再取得せず、結果の欠測は既存の翌朝リカバリーで補います。早期終了後に公式締切が大きく前倒しされた場合やActions起動遅延時は観測漏れの可能性があるため、manifestで確認します。学習済みモデルおよび20/15/10/8分前の収集定義は変更しません。

### 予測処理の高速化
締切枠内のページ取得を共有6並列ワーカーで実行し、8分枠を優先します。締切枠を過ぎた要求は新規開始しません。8分枠の計算後は日別採点より予測の公開を優先し、保存済み朝予測の不要な再計算を省略します。収集時点、係数、購入条件は変更しません。公式サイトの応答時間やActions起動遅延のため、秒数は保証できません。

### Five-method trifecta reference (3連単)

The existing 3連複 outputs and thresholds are unchanged. `live/YYYY-MM-DD/trifecta_latest.json` and immutable-per-method `trifecta_reference/<race>/<deadline>.json` expose a parallel **research-only** 3連単 reference from a verified 8-minute capture (3連単 120 quotes). For each method, keep its own pre-cutoff 3連複 candidate and divide its probability across the six distinct orders in proportion to the inverse 3連単 odds. Pick the highest conditional probability; show its original order and observed odds. This is a market-assisted reference, **not** a native, calibrated order model. No 3連複 odds thresholds are reused and no 3連単 buy signal is emitted.

The five sources are independent E, v0.3 fixed, venue-selected v2, quant fixed, and quant weekly. The two quant methods preserve their independently validated 9–12 minute candidate and use 8-minute quotes for order and price; the individual source slot and time are explicit. A missing exact quote, missing quant snapshot, absent weekly selection, or missing same-race source remains unavailable. No future values, after-cutoff backfill, or result data enter a prediction. `trifecta_backtest_day.json` scores timestamped pre-cutoff references on confirmed 3連単 payouts only, with hypothetical ¥100 per candidate and refunds tracked separately. Monthly model records use prior dates only.
