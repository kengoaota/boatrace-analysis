# boatrace-analysis

BOAT RACE公式配布の全国開催分から、番組表（B）と確定競走成績（K）のLZH原本を収集します。

- 毎日06:00 JSTに前日までの直近3日を確認します。定期収集の開始対象日は2026年12月1日です。
- 日付を指定して再取得する場合は、GitHubのActionsで **BOAT RACE daily collection → Run workflow** を開き、`race_date` に `YYYY-MM-DD` を入力します。
- LZHの展開、開催日、会場ブロック、B/Kの対応を確認した日を、`boatrace-data` ブランチの `raw/YYYY-MM-DD/` に保存します。番組表にだけ載る会場は、その番号を日別の `manifest.json` と実行結果に記録します。
- 日別のmanifestには原本のSHA-256、取得元、会場番号を保存します。保存済みの日は検証のみ行い、原本を上書きしません。
- 取得・検証に失敗した日はActionsの実行結果に表示されます。同じ実行で検証を通過した他の日は保存します。

[BOAT RACE公式ダウンロード](https://www.boatrace.jp/owpc/pc/extra/data/download.html)

## 当日の取得

**BOAT RACE intraday collection** は07:07〜23:52 JSTに15分間隔で起動します。すぐに取得する場合は **Run workflow** を実行します。`venue` は会場コード（1〜24）で、空欄なら全開催場です。

- `boatrace-live` の `live/YYYY-MM-DD/snapshots/` に、当日のレース一覧と、締切まで35分以内の出走表・直前情報・2連複オッズを保存します。公開済みデータがある項目だけを収録します。
- 2連複オッズは取得時刻と公式の更新時刻を記録し、締切後に取得した値を除きます。発売前・欠場等の数値がない組み合わせは `null` です。
- 確定した着順・払戻・スタート情報は `live/YYYY-MM-DD/results/` にレース別で保存します。2連複払戻は `payout_2f` でも参照できます。結果ページの取得に失敗したレースは次の当日実行で再試行します。
- Actionsが予定時刻より遅れて起動することや、公式サイトが未発表のことがあります。実際の取得時刻を判断基準にしてください。
