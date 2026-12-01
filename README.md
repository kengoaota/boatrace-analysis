# boatrace-analysis

BOAT RACE公式配布の全国開催分から、番組表（B）と確定競走成績（K）のLZH原本を収集します。

- 毎日06:00 JSTに前日までの直近3日を確認します。定期収集の開始対象日は2026年12月1日です。
- 日付を指定して再取得する場合は、GitHubのActionsで **BOAT RACE daily collection → Run workflow** を開き、`race_date` に `YYYY-MM-DD` を入力します。
- LZHの展開、開催日、会場ブロック、B/Kの対応を確認した日を、`boatrace-data` ブランチの `raw/YYYY-MM-DD/` に保存します。番組表にだけ載る会場は、その番号を日別の `manifest.json` と実行結果に記録します。
- 日別のmanifestには原本のSHA-256、取得元、会場番号を保存します。保存済みの日は検証のみ行い、原本を上書きしません。
- 取得・検証に失敗した日はActionsの実行結果に表示されます。同じ実行で検証を通過した他の日は保存します。

[BOAT RACE公式ダウンロード](https://www.boatrace.jp/owpc/pc/extra/data/download.html)
