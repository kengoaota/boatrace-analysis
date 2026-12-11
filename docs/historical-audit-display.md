# 終了済みレースの固定検証表示 historical-audit-v1.0.0

専用レンダラー: `scripts/historical_audit_display.py`。終了済みの過去日付のみ。入力は既に照合した保存データのJSON。予測・出目選定・成績計算は行わない。必須欄の欠測は「未取得」、追加研究方式は保存済みのみ。日時・レースキー・確定結果・予測保存時刻・出典リビジョンを検査し、最大3レースを締切順に並べる。既存の本番予測・収集・購入・表示定義には変更を加えない。

```
python -m unittest scripts.test_historical_audit_display
python scripts/historical_audit_display.py verified_historical_records.json --out historical_display.md
```

入力: date、races 配列。各 race は date,key,cutoff,result_status (confirmed),result_fetched_at,source_sha,result,limitations,methods,sections。methods は固定方式名をキーとし calculated_at と表示列名を持つ。sections は固定項目名をキーとし calculated_at と value を持つ。数値の単位と実績／確率の区別は照合済み入力で明示する。実績と保存済み出目を混同しない。締切後生成された再現テストはこのレンダラーに投入しない。出典SHAは入力作成側で実際の保存コミットと照合する。ChatGPTからの自動呼び出しや入力生成は未接続。

## 共通表示スキーマ

通常表示と過去検証の項目名・列順・欠測表記の共通参照先は `scripts/display_layout.py`（display-layout-v1.1.0）。表示スキーマのみを共通化する。既存の予測・候補選定・収集処理は変更しない。通常表示の実行時接続はこの変更に含まれない。
